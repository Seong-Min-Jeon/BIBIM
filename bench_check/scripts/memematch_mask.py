"""MemeMatch Global 기준선 1단계: 밈의 문구 위치를 찾아 흰 사각형으로 가린다.
원 논문 코드(TriAnLe171/Meme_Recommendation_Project 의 PaddleOCR_global.py, server.py)와 같은 방식이다.
  - PaddleOCR(use_angle_cls=True, lang="en"), ocr.ocr(경로, cls=True)
  - 인식된 줄마다 상자의 첫 꼭짓점과 셋째 꼭짓점을 잇는 사각형을 흰색(255,255,255)으로 채운다
  - 후보(수집 쪽 스크립트)는 x2 > x1, y2 > y1 인 상자만 가리고, 질의(서버 쪽 코드)는 모든 상자를 가린다
사용: python -I memematch_mask.py [--lang en|target] [--shard i/n] [--threads 4] [--limit N]
  --lang en      모든 이미지에 영어 OCR (원 논문 설정, 기본)
  --lang target  후보는 그 문화권 언어의 OCR, 질의는 영어 OCR
출력: <B>/memematch/<lang>/masked/<풀 안 상대 경로>, <B>/memematch/<lang>/mask_<i>of<n>.csv (id, kind, out, boxes, status)
환경: paddleocr 2.10.0, paddlepaddle 3.0.0 (CPU). 원 논문 requirements.txt 와 같은 판이다.
"""
import argparse
import csv
import os
import sys
import time

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_common import B, D, load_pool  # noqa: E402

TARGET = {"KR": "korean", "IN": "hi", "EG": "ar", "ID": "id", "RO": "ro", "RU": "ru"}
OUT_EXT = {".jpg": ".jpg", ".jpeg": ".jpg", ".jfif": ".jpg", ".png": ".png", ".webp": ".png"}  # cv2 가 쓸 수 있는 확장자로

ap = argparse.ArgumentParser()
ap.add_argument("--lang", choices=["en", "target"], default="en")
ap.add_argument("--shard", default="0/1")
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--limit", type=int, default=0, help="질의와 후보 앞 N개씩만 (확인용)")
args = ap.parse_args()
si, sn = map(int, args.shard.split("/"))
root = f"{B}/memematch/{args.lang}"
os.makedirs(root, exist_ok=True)

queries, cands, _ = load_pool()
if args.limit:
    queries, cands = queries[: args.limit], cands[: args.limit]
items = [("query", q["id"], q["path"], "en") for q in queries] + \
        [("cand", c["id"], c["path"], "en" if args.lang == "en" else TARGET[c["culture"]]) for c in cands]
items = items[si::sn]
log_path = f"{root}/mask_{si}of{sn}.csv"
done = set()
if os.path.exists(log_path):
    with open(log_path, encoding="utf-8", newline="") as f:
        done = {r["id"] for r in csv.DictReader(f)}
print(f"[mask {args.lang} {si}/{sn}] items={len(items)} already done={len(done)}", flush=True)

from paddleocr import PaddleOCR  # noqa: E402

_ocr = {}


def reader(lang):
    if lang not in _ocr:
        _ocr[lang] = PaddleOCR(use_angle_cls=True, lang=lang, cpu_threads=args.threads, show_log=False)
    return _ocr[lang]


def read_bgr(path):
    """cv2.imread(path) 와 같다. 경로에 한글이 있으면 Windows 의 cv2.imread 가 읽지 못해 바이트로 읽어 푼다."""
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if img is not None:
        return img, "ok"
    with Image.open(path) as im:
        im.seek(0)
        return cv2.cvtColor(np.array(im.convert("RGB")), cv2.COLOR_RGB2BGR), "pil"


def mask_one(kind, path, lang, out_path):
    image, status = read_bgr(path)
    try:
        results = reader(lang).ocr(path, cls=True)
    except Exception as e:  # 경로로 읽지 못하면 푼 배열을 넘긴다
        results = reader(lang).ocr(image.copy(), cls=True)
        status += f"+array({type(e).__name__})"
    n = 0
    for line in results or []:
        if line:
            for word_info in line:
                bbox = word_info[0]
                x1, y1 = map(int, bbox[0])
                x2, y2 = map(int, bbox[2])
                if kind == "query" or (x2 > x1 and y2 > y1):
                    cv2.rectangle(image, (x1, y1), (x2, y2), (255, 255, 255), thickness=-1)
                    n += 1
    ok, buf = cv2.imencode(os.path.splitext(out_path)[1], image)
    assert ok
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    buf.tofile(out_path)
    return n, status


new = not os.path.exists(log_path)
t0, k = time.time(), 0
with open(log_path, "a", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    if new:
        w.writerow(["id", "kind", "out", "boxes", "status"])
    for kind, id_, path, lang in items:
        if id_ in done:
            continue
        rel = os.path.relpath(path, D).replace("\\", "/")
        stem, ext = os.path.splitext(rel)
        out_rel = stem + OUT_EXT[ext.lower()]
        try:
            n, status = mask_one(kind, path, lang, f"{root}/masked/{out_rel}")
        except Exception as e:
            n, status, out_rel = -1, f"error:{type(e).__name__}:{e}"[:200], ""
        w.writerow([id_, kind, out_rel, n, status])
        f.flush()
        k += 1
        if k % 200 == 0:
            print(f"  {k}/{len(items) - len(done)} {k / (time.time() - t0):.2f}/s", flush=True)
print(f"[mask {args.lang} {si}/{sn}] done {k} in {time.time() - t0:.0f}s", flush=True)
