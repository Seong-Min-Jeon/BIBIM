"""기존 임베딩 모델로 질의 280개와 풀 후보 17,584개를 임베딩한다 (모델 카드 권장 방식).
사용: python -I embed_bench.py <시스템 이름> [--threads 24] [--bs 32]
출력: <B>/emb/<시스템>.npz (qids, q, cids, c)  — 저장 전에 L2 정규화
시스템
  bge_m3        BAAI/bge-m3 (dense), 문구, 지시문 없음
  me5_instruct  intfloat/multilingual-e5-large-instruct, 문구. 질의 "Instruct: {TASK}\\nQuery: {문구}", 후보 문구만
  qwen3emb_0.6b / qwen3emb_4b / qwen3emb_8b  Qwen/Qwen3-Embedding-*, 문구. 질의 prompt "Instruct: {TASK}\\nQuery:", 후보 없음
  clip_l14      openai/clip-vit-large-patch14, 이미지
  siglip2       google/siglip2-so400m-patch14-224, 이미지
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

TEXT = {
    "bge_m3": ("BAAI/bge-m3", None),
    "me5_instruct": ("intfloat/multilingual-e5-large-instruct", f"Instruct: {TASK}\nQuery: "),
    "qwen3emb_0.6b": ("Qwen/Qwen3-Embedding-0.6B", f"Instruct: {TASK}\nQuery:"),
    "qwen3emb_4b": ("Qwen/Qwen3-Embedding-4B", f"Instruct: {TASK}\nQuery:"),
    "qwen3emb_8b": ("Qwen/Qwen3-Embedding-8B", f"Instruct: {TASK}\nQuery:"),
}
IMAGE = {"clip_l14": "openai/clip-vit-large-patch14", "siglip2": "google/siglip2-so400m-patch14-224"}

ap = argparse.ArgumentParser()
ap.add_argument("system", choices=list(TEXT) + list(IMAGE))
ap.add_argument("--threads", type=int, default=24)
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--limit", type=int, default=0, help="앞 N개만 (속도 확인용, 저장 안 함)")
ap.add_argument("--q4", action="store_true", help="4비트(NF4) 양자화, 저장 이름에 _q4")
args = ap.parse_args()
torch.set_num_threads(args.threads)
dev = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16
queries, cands, _ = load_pool()
if args.limit:
    queries, cands = queries[: args.limit], cands[: args.limit]
print(f"[{args.system}] device={dev} queries={len(queries)} cands={len(cands)}", flush=True)
t0 = time.time()


def embed_text(model_id, qprompt):
    from sentence_transformers import SentenceTransformer
    mk = {"dtype": dtype}
    if args.q4:
        from transformers import BitsAndBytesConfig
        mk.update(quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                         bnb_4bit_compute_dtype=dtype), device_map={"": 0})
    m = SentenceTransformer(model_id, device=dev, model_kwargs=mk)
    kw = dict(batch_size=args.bs, normalize_embeddings=True, convert_to_numpy=True)
    q = m.encode([text300(x["text"]) for x in queries], prompt=qprompt, **kw) if qprompt else \
        m.encode([text300(x["text"]) for x in queries], **kw)
    c = m.encode([text300(x["text"]) for x in cands], show_progress_bar=False, **kw)
    return q, c


def embed_image(model_id):
    from transformers import AutoModel, AutoProcessor
    proc = AutoProcessor.from_pretrained(model_id)
    m = AutoModel.from_pretrained(model_id, dtype=dtype).to(dev).eval()
    pool = ThreadPoolExecutor(16)

    @torch.inference_mode()
    def feats(imgs):
        inp = proc(images=imgs, return_tensors="pt").to(dev)
        inp["pixel_values"] = inp["pixel_values"].to(dtype)
        out = m.get_image_features(**inp)
        if not isinstance(out, torch.Tensor):  # transformers 버전에 따라 출력 객체로 올 때
            out = getattr(out, "image_embeds", None) if getattr(out, "image_embeds", None) is not None else out.pooler_output
        return out.float().cpu().numpy()

    # 확인: 같은 이미지를 전체 순전파(더미 문구 포함)의 image_embeds 와 비교
    im0 = [load_image(queries[0]["path"])]
    a = norm(feats(im0))
    with torch.inference_mode():
        inp = proc(images=im0, text=["a meme"], return_tensors="pt", padding="max_length").to(dev)
        inp["pixel_values"] = inp["pixel_values"].to(dtype)
        ref = norm(m(**inp).image_embeds.float().cpu().numpy())
    print(f"  check get_image_features vs forward image_embeds cos={float((a * ref).sum()):.4f}", flush=True)
    assert float((a * ref).sum()) > 0.99

    def run(items):
        outs, step = [], args.bs
        nxt = pool.map(load_image, [x["path"] for x in items[:step]])
        for s in range(0, len(items), step):
            imgs = list(nxt)
            if s + step < len(items):
                nxt = pool.map(load_image, [x["path"] for x in items[s + step:s + 2 * step]])
            outs.append(feats(imgs))
            if (s // step) % 50 == 0:
                print(f"  {s + len(imgs)}/{len(items)} {(s + len(imgs)) / (time.time() - t0):.1f}/s", flush=True)
        return np.concatenate(outs)

    return run(queries), run(cands)


if args.system in TEXT:
    q, c = embed_text(*TEXT[args.system])
else:
    q, c = embed_image(IMAGE[args.system])
q, c = norm(q), norm(c)
assert np.isfinite(q).all() and np.isfinite(c).all()
print(f"[{args.system}] done q={q.shape} c={c.shape} {time.time() - t0:.0f}s", flush=True)
if not args.limit:
    os.makedirs(f"{B}/emb", exist_ok=True)
    np.savez(f"{B}/emb/{args.system}" + ("_q4" if args.q4 else "") + ".npz", qids=np.array([x["id"] for x in queries]), q=q,
             cids=np.array([x["id"] for x in cands]), c=c)
