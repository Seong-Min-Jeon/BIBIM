"""멀티모달 LLM 계열 임베딩 (GPU 용, 모델 카드 권장 방식). 질의 280개와 풀 후보 17,584개.
사용: CUDA_VISIBLE_DEVICES=0 python -I embed_mm.py <모델> [--bs 8]
모델 -> 저장 이름
  gemma       google/embeddinggemma-2       -> gemma_it, gemma_t, gemma_i, gemma_it_512/256/128 (it 를 잘라 다시 정규화)
              이미지+문구·문구는 양쪽 "task: sentence similarity | query: " 접두어, 이미지는 접두어 없음
  qwen3vl_2b  Qwen/Qwen3-VL-Embedding-2B    -> qwen3vl_2b_it, qwen3vl_2b_t   질의 prompt=TASK, 후보 기본 지시문
  qwen3vl_8b  Qwen/Qwen3-VL-Embedding-8B    -> qwen3vl_8b_it                 같은 방식
  gme_2b      Alibaba-NLP/gme-Qwen2-VL-2B-Instruct -> gme_2b_it   카드의 sentence-transformers 방식: 질의 dict(text, image, prompt=TASK), 후보 dict(text, image)
  gme_7b      Alibaba-NLP/gme-Qwen2-VL-7B-Instruct -> gme_7b_it   같은 방식
              GME 의 원격 코드는 transformers 4.x / sentence-transformers 3.x 용이라 별도 환경(envs/gme: transformers 4.51.3,
              sentence-transformers 3.4.1)에서 돌린다. 정밀도는 카드 코드가 고정한 fp16.
  mme5        intfloat/mmE5-mllama-11b-instruct    -> mme5_it     카드 형식, 마지막 토큰, 직접 transformers 호출
              질의 "<|image|><|begin_of_text|>{TASK}\\nMeme text: {문구}\\n"
              후보 "<|image|><|begin_of_text|>Represent the given image with the following text: {문구}\\n"
출력: <B>/emb/<저장 이름>.npz (qids, q, cids, c), L2 정규화
"""
import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_common import B, TASK, load_image, load_pool, norm, text300  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("model", choices=["gemma", "qwen3vl_2b", "qwen3vl_8b", "gme_2b", "gme_7b", "mme5"])
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--q4", action="store_true", help="4비트(NF4) 양자화, 비전 인코더 제외, 저장 이름에 _q4")
args = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
dt = torch.bfloat16
queries, cands, _ = load_pool()
if args.limit:
    queries, cands = queries[: args.limit], cands[: args.limit]
pool = ThreadPoolExecutor(16)
t0 = time.time()
print(f"[{args.model}] device={dev} queries={len(queries)} cands={len(cands)}", flush=True)


def batches(items, step):
    """이미지를 미리 읽어 가며 (items, images) 묶음을 낸다."""
    nxt = pool.map(load_image, [x["path"] for x in items[:step]])
    for s in range(0, len(items), step):
        imgs = list(nxt)
        if s + step < len(items):
            nxt = pool.map(load_image, [x["path"] for x in items[s + step:s + 2 * step]])
        yield s, items[s:s + step], imgs


def run(items, make, encode, chunk=256):
    out = []
    for s, part, imgs in batches(items, chunk):
        out.append(np.asarray(encode([make(x, im) for x, im in zip(part, imgs)]), dtype=np.float32))
        if (s // chunk) % 8 == 0:
            print(f"  {s + len(part)}/{len(items)} {(s + len(part)) / (time.time() - t0):.1f}/s", flush=True)
    return norm(np.concatenate(out))


def q4kw(skip, cdt=dt):
    if not args.q4:
        return {}
    from transformers import BitsAndBytesConfig
    return {"quantization_config": BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=cdt,
                                                      llm_int8_skip_modules=skip), "device_map": {"": 0}}


def save(name, q, c):
    name = name + ("_q4" if args.q4 else "")
    os.makedirs(f"{B}/emb", exist_ok=True)
    if args.limit:
        print(f"  (limit) {name} q={q.shape} c={c.shape}", flush=True)
        return
    np.savez(f"{B}/emb/{name}.npz", qids=np.array([x["id"] for x in queries]), q=q,
             cids=np.array([x["id"] for x in cands]), c=c)
    print(f"  saved {name} q={q.shape} c={c.shape} {time.time() - t0:.0f}s", flush=True)


def st_encode(m, **kw):
    return lambda batch: m.encode(batch, batch_size=args.bs, normalize_embeddings=True, convert_to_numpy=True,
                                  show_progress_bar=False, **kw)


if args.model == "gemma":
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer("google/embeddinggemma-2", device=dev, config_kwargs={"audio_config": None}).to(dt)
    P = "task: sentence similarity | query: "
    it = lambda x, im: {"text": P + "<|image|>\n" + text300(x["text"]), "image": [im]}  # noqa: E731
    q, c = run(queries, it, st_encode(m)), run(cands, it, st_encode(m))
    save("gemma_it", q, c)
    for k in (512, 256, 128):
        save(f"gemma_it_{k}", norm(q[:, :k]), norm(c[:, :k]))
    tx = lambda x, im: P + text300(x["text"])  # noqa: E731
    save("gemma_t", run(queries, tx, st_encode(m)), run(cands, tx, st_encode(m)))
    im_ = lambda x, im: {"image": im}  # noqa: E731
    save("gemma_i", run(queries, im_, st_encode(m)), run(cands, im_, st_encode(m)))

elif args.model.startswith("qwen3vl"):
    from sentence_transformers import SentenceTransformer
    size = args.model.split("_")[1].upper()
    m = SentenceTransformer(f"Qwen/Qwen3-VL-Embedding-{size}", device=dev, model_kwargs={"dtype": dt, **q4kw(["visual"])})
    if not args.q4:
        m = m.to(dt)
    it = lambda x, im: {"text": text300(x["text"]), "image": im}  # noqa: E731
    save(f"{args.model}_it", run(queries, it, st_encode(m, prompt=TASK)), run(cands, it, st_encode(m)))
    if size == "2B" and not args.q4:
        tx = lambda x, im: text300(x["text"])  # noqa: E731
        save(f"{args.model}_t", run(queries, tx, st_encode(m, prompt=TASK)), run(cands, tx, st_encode(m)))

elif args.model.startswith("gme"):
    from sentence_transformers import SentenceTransformer
    size = args.model.split("_")[1].upper()
    # 카드의 custom_st.py 가 fp16 을 고정하므로 dtype 은 넘기지 않는다 (넘기면 인자 중복 오류)
    m = SentenceTransformer(f"Alibaba-NLP/gme-Qwen2-VL-{size}-Instruct", device=dev, trust_remote_code=True,
                            model_kwargs=q4kw(["visual"], torch.float16))
    # 4비트 변환 때 잡아 둔 캐시(7B 에서 약 3.5GB)를 돌려준다. 안 하면 8GB 를 넘어 공유 메모리로 넘쳐 매우 느려진다
    torch.cuda.empty_cache()
    qf = lambda x, im: {"text": text300(x["text"]), "image": im, "prompt": TASK}  # noqa: E731
    cf = lambda x, im: {"text": text300(x["text"]), "image": im}  # noqa: E731
    save(f"{args.model}_it", run(queries, qf, st_encode(m)), run(cands, cf, st_encode(m)))

elif args.model == "mme5":
    from transformers import AutoProcessor, MllamaForConditionalGeneration
    mid = "intfloat/mmE5-mllama-11b-instruct"
    proc = AutoProcessor.from_pretrained(mid)
    kw = q4kw(["vision_model", "multi_modal_projector", "lm_head"])
    m = MllamaForConditionalGeneration.from_pretrained(mid, dtype=dt, **kw).eval()
    if not kw:
        m = m.to(dev)

    @torch.inference_mode()
    def enc(batch):
        out = []
        for prompt, im in batch:
            inp = proc(text=prompt, images=[im], return_tensors="pt").to(dev)
            inp["pixel_values"] = inp["pixel_values"].to(dt)
            h = m(**inp, return_dict=True, output_hidden_states=True).hidden_states[-1]
            out.append(h[0, int(inp["attention_mask"][0].sum()) - 1].float().cpu().numpy())
        return np.stack(out)

    qf = lambda x, im: (f"<|image|><|begin_of_text|>{TASK}\nMeme text: {text300(x['text'])}\n", im)  # noqa: E731
    cf = lambda x, im: (f"<|image|><|begin_of_text|>Represent the given image with the following text: {text300(x['text'])}\n", im)  # noqa: E731
    save("mme5_it", run(queries, qf, enc, chunk=64), run(cands, cf, enc, chunk=64))
