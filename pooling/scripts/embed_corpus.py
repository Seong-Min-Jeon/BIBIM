"""풀링용 코퍼스(후보 6개국 + 영어 질의)를 조각 단위로 읽어 GPU 로 임베딩한다.
이미지는 벤치마크와 같게 긴 변 560px 로 줄이고, 문구는 300자까지. 문구가 없는 밈은 image_text/text 를 만들지 않는다.
출력: <emb>/<backend>/<CC>.npz  (ids, has_text, image, image_text, text — float16, 없는 모드는 생략)
사용: CUDA_VISIBLE_DEVICES=3 python -I embed_corpus.py --backend egemma --modes image,image_text,text --corpus <dir> --emb <dir>
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, "/data/project/smjeon/multimodal/embedgemma_pilot/scripts")
from embed_multi import MODEL_IDS, STBackend  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--backend", required=True, choices=["egemma", "qwen2b"])
ap.add_argument("--modes", default="image,image_text,text")
ap.add_argument("--corpus", required=True)
ap.add_argument("--emb", required=True)
ap.add_argument("--cultures", default="EN,RO,ID,RU,KR,IN,EG")
ap.add_argument("--chunk", type=int, default=128)
args = ap.parse_args()
modes = args.modes.split(",")
out_dir = os.path.join(args.emb, args.backend)
os.makedirs(out_dir, exist_ok=True)
backend = STBackend(MODEL_IDS[args.backend], torch.bfloat16, "cuda")


def load(path):
    try:
        with Image.open(path) as im:
            im.seek(0)
            im = im.convert("RGB")
            im.thumbnail((560, 560))
            return im.copy()
    except Exception:
        return Image.new("RGB", (64, 64), "white")  # 깨진 이미지는 빈 이미지로 (ids 에 표시)


for cc in args.cultures.split(","):
    src = os.path.join(args.corpus, "queries.jsonl" if cc == "EN" else f"corpus_{cc}.jsonl")
    items = [json.loads(l) for l in open(src, encoding="utf-8")]
    dst = os.path.join(out_dir, f"{cc}.npz")
    if os.path.exists(dst):
        print(f"[{cc}] exists, skip")
        continue
    has_text = np.array([bool(i["text"]) for i in items])
    res = {m: [] for m in modes}
    t0 = time.time()
    for s in range(0, len(items), args.chunk):
        part = items[s:s + args.chunk]
        imgs = [load(i["path"]) for i in part]
        texts = [i["text"][:300] for i in part]
        tmask = [bool(t) for t in texts]
        if "image" in modes:
            res["image"].append(backend.encode("image", texts, imgs))
        for m, mode in (("image_text", "image+text"), ("text", "text")):
            if m in modes and any(tmask):
                ti = [k for k, ok in enumerate(tmask) if ok]
                res[m].append(backend.encode(mode, [texts[k] for k in ti], [imgs[k] for k in ti]))
        done = s + len(part)
        if done % (args.chunk * 20) == 0 or done == len(items):
            el = time.time() - t0
            print(f"[{cc}] {done}/{len(items)}  {done/el:.1f} items/s", flush=True)
    save = {"ids": np.array([i["cid"] for i in items]), "has_text": has_text}
    for m in modes:
        if res[m]:
            save[m] = np.concatenate(res[m]).astype(np.float16)
    np.savez(dst, **save)
    print(f"[{cc}] saved {dst} " + " ".join(f"{m}={save[m].shape}" for m in modes if m in save), flush=True)
