"""MemeMatch Global 기준선 2단계: 문구를 가린 이미지에 BLIP 영어 설명을 만들고, 설명을 all-mpnet-base-v2 로 임베딩한다.
원 논문 코드(TriAnLe171/Meme_Recommendation_Project 의 ImageCaptioning.py, embedding_generator.py, local.py)와 같은 방식이다.
  - Salesforce/blip-image-captioning-base, 조건 문구 없이 generate() 기본값, decode(skip_special_tokens=True)
  - SentenceTransformer("all-mpnet-base-v2").encode(설명), 코사인 유사도
원 코드와 다른 점: 여러 장을 묶어 한 번에 처리한다(--bs). 탐욕 탐색이라 결과는 한 장씩 처리할 때와 같다.
사용: python -I memematch_caption.py [--lang en|target] [--bs 32] [--name memematch_global] [--limit N]
입력: <B>/memematch/<lang>/mask_*.csv, masked/ (memematch_mask.py 의 출력)
출력: <B>/memematch/<lang>/captions.csv (id, kind, boxes, caption), <B>/emb/<name>.npz (qids, q, cids, c)
      --limit 을 주면 captions_limit<N>.csv 에 따로 쓴다
환경: transformers 4.49.0, sentence-transformers 3.4.1 (원 논문 requirements.txt 와 같은 판), torch 는 GPU 에 맞는 판
"""
import argparse
import csv
import glob
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_common import B, load_pool, norm  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--lang", choices=["en", "target"], default="en")
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--name", default="")
ap.add_argument("--limit", type=int, default=0, help="질의와 후보 앞 N개씩만 (확인용, 임베딩 저장 안 함)")
args = ap.parse_args()
name = args.name or ("memematch_global" if args.lang == "en" else "memematch_global_target")
root = f"{B}/memematch/{args.lang}"
dev = "cuda" if torch.cuda.is_available() else "cpu"

queries, cands, _ = load_pool()
if args.limit:
    queries, cands = queries[: args.limit], cands[: args.limit]
mask = {}
for p in glob.glob(f"{root}/mask_*.csv"):
    with open(p, encoding="utf-8", newline="") as f:
        mask.update({r["id"]: r for r in csv.DictReader(f)})
items = [("query", q["id"]) for q in queries] + [("cand", c["id"]) for c in cands]
missing = [i for _, i in items if i not in mask or not mask[i]["out"]]
assert not missing, f"가린 이미지가 없는 항목 {len(missing)}개: {missing[:5]}"
print(f"[caption {args.lang}] device={dev} queries={len(queries)} cands={len(cands)}", flush=True)

cap_path = f"{root}/captions.csv" if not args.limit else f"{root}/captions_limit{args.limit}.csv"
caps = {}
if os.path.exists(cap_path):
    with open(cap_path, encoding="utf-8", newline="") as f:
        caps = {r["id"]: r["caption"] for r in csv.DictReader(f)}
todo = [(k, i) for k, i in items if i not in caps]
t0 = time.time()
if todo:
    from transformers import BlipForConditionalGeneration, BlipProcessor
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base").to(dev).eval()
    new = not os.path.exists(cap_path)
    with open(cap_path, "a", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["id", "kind", "boxes", "caption"])
        for s in range(0, len(todo), args.bs):
            part = todo[s:s + args.bs]
            images = []
            for _, i in part:
                with Image.open(f"{root}/masked/{mask[i]['out']}") as im:
                    images.append(im.convert("RGB"))
            inputs = processor(images, return_tensors="pt").to(dev)
            with torch.no_grad():
                out = model.generate(**inputs)
            for (k, i), ids in zip(part, out):
                caps[i] = processor.decode(ids, skip_special_tokens=True)
                w.writerow([i, k, mask[i]["boxes"], caps[i]])
            f.flush()
            if (s // args.bs) % 50 == 0:
                print(f"  {s + len(part)}/{len(todo)} {(s + len(part)) / (time.time() - t0):.1f}/s", flush=True)
    del model
    torch.cuda.empty_cache()
print(f"[caption {args.lang}] captions {len(caps)} ({time.time() - t0:.0f}s)", flush=True)
for k, i in items[:3] + items[len(queries):len(queries) + 3]:
    print(f"  {k} {i}: {caps[i]}", flush=True)

from sentence_transformers import SentenceTransformer  # noqa: E402

st = SentenceTransformer("all-mpnet-base-v2", device=dev)
q = norm(st.encode([caps[x["id"]] for x in queries], convert_to_numpy=True))
c = norm(st.encode([caps[x["id"]] for x in cands], convert_to_numpy=True))
assert np.isfinite(q).all() and np.isfinite(c).all()
print(f"[caption {args.lang}] done q={q.shape} c={c.shape} {time.time() - t0:.0f}s", flush=True)
if not args.limit:
    os.makedirs(f"{B}/emb", exist_ok=True)
    np.savez(f"{B}/emb/{name}.npz", qids=np.array([x["id"] for x in queries]), q=q,
             cids=np.array([x["id"] for x in cands]), c=c)
    print(f"saved {B}/emb/{name}.npz", flush=True)
