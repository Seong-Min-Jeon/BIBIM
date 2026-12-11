"""여러 임베딩 모델로 같은 밈 실험을 돌린다 (embed.py 의 분석을 모델별 백엔드로 일반화).

백엔드 (각자 다른 가상환경에서 실행 — run_model.sh 가 골라 준다)
  egemma  : google/embeddinggemma-2              (envs/egemma,  sentence-transformers)
  qwen2b  : Qwen/Qwen3-VL-Embedding-2B           (envs/qwen3vl, sentence-transformers, 기본 지시문 "Represent the user's input.")
  qwen8b  : Qwen/Qwen3-VL-Embedding-8B           (envs/qwen3vl)
  mme5    : intfloat/mmE5-mllama-11b-instruct    (envs/mme5,    transformers 4.49 직접 호출, 마지막 토큰 풀링)

입력 방식: text / image / image+text (embed.py 와 동일)
--smoke  : 첫 번째 밈 1개로 세 방식이 돌아가는지만 확인하고 끝낸다 (결과 파일 없음)
"""
import argparse
import itertools
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image

MODEL_IDS = {
    "egemma": "google/embeddinggemma-2",
    "qwen2b": "Qwen/Qwen3-VL-Embedding-2B",
    "qwen8b": "Qwen/Qwen3-VL-Embedding-8B",
    "mme5": "intfloat/mmE5-mllama-11b-instruct",
}
# mmE5 는 지시문(프롬프트)이 필요하다. 모델 카드의 형식을 따르되 대칭 비교용으로 중립적인 문장을 쓴다.
MME5_PROMPTS = {
    "text": "{text}\n",
    "image": "<|image|><|begin_of_text|>Represent the given image.\n",
    "image+text": "<|image|><|begin_of_text|>Represent the given image with the following text: {text}\n",
}


class STBackend:
    """sentence-transformers 로 불러오는 모델 (EmbeddingGemma 2, Qwen3-VL-Embedding)."""

    def __init__(self, model_id, dtype, device="cpu", quant=None):
        from sentence_transformers import SentenceTransformer
        # EmbeddingGemma 2 는 오디오 인코더를 끄고, 이미지 위치를 <|image|> 자리표시자로 지정한다.
        self.gemma = "embeddinggemma" in model_id
        kw = {"config_kwargs": {"audio_config": None}} if self.gemma else {}
        if quant == "8bit":  # 언어 모델만 8비트, 비전 인코더는 bf16 유지 (GPU 메모리가 부족할 때)
            from transformers import BitsAndBytesConfig
            bnb = BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=["visual", "lm_head"])
            kw["model_kwargs"] = {"quantization_config": bnb, "device_map": {"": 0}, "dtype": dtype}
            self.model = SentenceTransformer(model_id, device=device, **kw)
        else:
            self.model = SentenceTransformer(model_id, device=device, **kw).to(dtype)

    def encode(self, mode, texts, images):
        if mode == "text":
            batch = texts
        elif mode == "image":
            batch = [{"image": img} for img in images]
        elif self.gemma:
            batch = [{"text": "<|image|>\n" + t, "image": [img]} for t, img in zip(texts, images)]
        else:
            batch = [{"text": t, "image": img} for t, img in zip(texts, images)]
        return np.asarray(self.model.encode(batch, batch_size=8, normalize_embeddings=True, convert_to_numpy=True),
                          dtype=np.float32)


class MmE5Backend:
    """mmE5: MllamaForConditionalGeneration 의 마지막 층 마지막 토큰을 L2 정규화 (모델 카드 방식)."""

    def __init__(self, model_id, dtype, max_tiles=None, device="cpu", quant=None):
        from transformers import AutoProcessor, MllamaForConditionalGeneration
        self.processor = AutoProcessor.from_pretrained(model_id)
        if max_tiles:  # 기본은 448px 타일 최대 4개(작은 이미지도 4개로 패딩)
            self.processor.image_processor.max_image_tiles = max_tiles
        self.device, self.dtype = device, dtype
        if quant == "8bit":  # 언어 모델만 8비트, 비전 인코더·투영층은 bf16 유지
            from transformers import BitsAndBytesConfig
            bnb = BitsAndBytesConfig(load_in_8bit=True,
                                     llm_int8_skip_modules=["vision_model", "multi_modal_projector", "lm_head"])
            self.model = MllamaForConditionalGeneration.from_pretrained(
                model_id, torch_dtype=dtype, quantization_config=bnb, device_map={"": 0}).eval()
        else:
            self.model = MllamaForConditionalGeneration.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()

    @torch.inference_mode()
    def _one(self, prompt, image):
        inputs = self.processor(text=prompt, images=[image] if image is not None else None, return_tensors="pt")
        inputs = inputs.to(self.device)
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
        out = self.model(**inputs, return_dict=True, output_hidden_states=True)
        last = out.hidden_states[-1][0, int(inputs["attention_mask"][0].sum()) - 1]
        return torch.nn.functional.normalize(last.float(), p=2, dim=-1).cpu().numpy()

    def encode(self, mode, texts, images):
        tpl, out = MME5_PROMPTS[mode], []
        for k, (t, img) in enumerate(zip(texts, images), 1):
            out.append(self._one(tpl.format(text=t), None if mode == "text" else img))
            if k % 50 == 0:
                print(f"    mme5 {mode}: {k}/{len(texts)}", flush=True)
        return np.stack(out).astype(np.float32)


def pair_stats(S, concepts, countries):
    groups = {"same-concept/diff-country": [], "diff-concept/same-country": [], "diff-concept/diff-country": []}
    for i, j in itertools.combinations(range(len(concepts)), 2):
        same_c, same_k = concepts[i] == concepts[j], countries[i] == countries[j]
        if same_c and not same_k:
            groups["same-concept/diff-country"].append(S[i, j])
        elif not same_c and same_k:
            groups["diff-concept/same-country"].append(S[i, j])
        elif not same_c and not same_k:
            groups["diff-concept/diff-country"].append(S[i, j])
    stats = {k: float(np.mean(v)) if v else float("nan") for k, v in groups.items()}
    S2 = S.copy()
    np.fill_diagonal(S2, -np.inf)
    nn = S2.argmax(1)
    stats["nn_same_concept_acc"] = float(np.mean([concepts[i] == concepts[nn[i]] for i in range(len(nn))]))
    stats["nn_same_country_acc"] = float(np.mean([countries[i] == countries[nn[i]] for i in range(len(nn))]))
    return stats, nn


def md(df, fmt="{:.4f}"):
    rows = ["| | " + " | ".join(map(str, df.columns)) + " |", "|---" * (len(df.columns) + 1) + "|"]
    rows += ["| " + str(idx) + " | " + " | ".join("" if pd.isna(v) else fmt.format(v) for v in r) + " |"
             for idx, r in zip(df.index, df.values)]
    return "\n".join(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required=True, choices=list(MODEL_IDS))
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default=None, help="embedgemma_pilot 기준 출력 폴더 (기본 outputs/<backend>)")
    ap.add_argument("--text-field", default="text")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"],
                    help="이 서버 CPU 는 bf16 하드웨어 지원이 없어 float32 가 기본")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    dtype = getattr(torch, args.dtype)
    memes = json.load(open(os.path.join(args.root, "memes.json"), encoding="utf-8"))
    if args.smoke:
        memes = memes[:1]
    ids = [m["id"] for m in memes]
    concepts = [m.get("concept", "-") for m in memes]
    countries = [m["country"] for m in memes]
    labels = [f"{c.split('_')[0]}-{k}" for c, k in zip(concepts, countries)]
    images = [Image.open(os.path.join(args.root, "images", m["id"] + ".jpg")).convert("RGB") for m in memes]
    texts = [m[args.text_field] for m in memes]

    model_id = MODEL_IDS[args.backend]
    t0 = time.time()
    backend = MmE5Backend(model_id, dtype) if args.backend == "mme5" else STBackend(model_id, dtype)
    print(f"[{args.backend}] {model_id} loaded in {time.time()-t0:.1f}s (dtype={args.dtype}, threads={args.threads})")

    emb, timing = {}, {}
    for mode in ["text", "image", "image+text"]:
        t = time.time()
        emb[mode] = backend.encode(mode, texts, images)
        timing[mode] = time.time() - t
        assert np.isfinite(emb[mode]).all(), f"NaN in {mode}"
        print(f"{mode:11s} shape={emb[mode].shape} norm={np.linalg.norm(emb[mode], axis=1).round(3).tolist()} "
              f"{timing[mode]:.1f}s")

    if args.smoke:
        print("SMOKE OK")
        return

    out = os.path.join(args.root, args.out or f"outputs/{args.backend}")
    os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, "embeddings.npz"), ids=np.array(ids), labels=np.array(labels),
             **{k.replace("+", "_"): v for k, v in emb.items()})
    tables, summary, nns = {}, {}, {}
    for mode, e in emb.items():
        S = e @ e.T
        tables[mode] = pd.DataFrame(S, index=labels, columns=labels).round(4)
        tables[mode].to_csv(os.path.join(out, f"sim_{mode.replace('+', '_')}.csv"))
        summary[mode], nns[mode] = pair_stats(S, concepts, countries)
    C = emb["text"] @ emb["image"].T
    cross = pd.DataFrame(C, index=[f"txt {l}" for l in labels], columns=[f"img {l}" for l in labels]).round(4)
    cross.to_csv(os.path.join(out, "sim_text_vs_image.csv"))
    summary["text->image"] = {
        "top1_self_acc": float(np.mean(C.argmax(1) == np.arange(len(ids)))),
        "top1_same_concept_acc": float(np.mean([concepts[i] == concepts[C[i].argmax()] for i in range(len(ids))])),
        "self_sim_mean": float(np.mean(np.diag(C))),
    }
    pd.DataFrame(summary).T.round(4).to_csv(os.path.join(out, "summary.csv"))
    with open(os.path.join(out, "report.md"), "w", encoding="utf-8") as f:
        f.write(f"# {model_id} — 국가별 밈 유사도\n\nbackend `{args.backend}`, CPU, {args.dtype}, text field `{args.text_field}`\n")
        if args.backend == "mme5":
            f.write(f"\nmmE5 프롬프트: `{json.dumps(MME5_PROMPTS, ensure_ascii=False)}`\n")
        f.write(f"\n## 요약\n\n{md(pd.DataFrame(summary).T)}\n")
        for mode, df in tables.items():
            nn_txt = ", ".join(f"{labels[i]}→{labels[j]}" for i, j in enumerate(nns[mode]))
            f.write(f"\n## {mode}\n\n{md(df)}\n\n최근접 이웃: {nn_txt}\n")
        f.write(f"\n## text vs image (행=문구, 열=이미지)\n\n{md(cross)}\n")
        f.write(f"\n시간(초): {json.dumps({k: round(v, 2) for k, v in timing.items()})}\n")
    print("\n== summary ==\n" + pd.DataFrame(summary).T.round(4).to_string())
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
