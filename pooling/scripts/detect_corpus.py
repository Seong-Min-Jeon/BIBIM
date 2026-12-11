"""코퍼스 전체(후보)의 이미지마다 글자 영역을 CRAFT 로 찾는다. detect_text.py 와 같은 방식(첫 프레임, 긴 변 1280px 이하).
문구 칸에 글자가 있는 후보만 검사한다 (문구 칸이 비었거나 글자가 없으면 검사 없이 제외 대상).
이미 pooling_v1 에서 잰 이미지(text_boxes.csv)는 그 값을 다시 쓴다. 출력에 이미 있는 cid 는 건너뛰므로 이어서 돌릴 수 있다.
출력 CSV: cid, culture, n_frames, width, height, n_boxes, area_frac, max_h_frac, error, source
사용: CUDA_VISIBLE_DEVICES=1 python -I detect_corpus.py <cultures> <shard i/n> <출력 csv> [기존 text_boxes.csv] [최대 장수]
"""
import csv
import json
import os
import sys
import time

P = "/data/project/smjeon/multimodal/pooling"
CULTURES = sys.argv[1].split(",")
SH, NSH = map(int, sys.argv[2].split("/"))
DST = sys.argv[3]
REUSE = sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] != "-" else None
LIMIT = int(sys.argv[5]) if len(sys.argv) > 5 else None
SIDE = 1280
COLS = ["cid", "culture", "n_frames", "width", "height", "n_boxes", "area_frac", "max_h_frac", "error", "source"]


def has_letter(t):
    return any(ch.isalpha() for ch in (t or ""))


items = []
for cc in CULTURES:
    for line in open(f"{P}/corpus/corpus_{cc}.jsonl", encoding="utf-8"):
        it = json.loads(line)
        if has_letter(it["text"]):
            items.append(it)
items = [it for k, it in enumerate(items) if k % NSH == SH]
done = set()
if os.path.exists(DST):
    with open(DST, encoding="utf-8", newline="") as f:
        done = {r["cid"] for r in csv.DictReader(f)}
reuse = {}
if REUSE:
    with open(REUSE, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["file"].startswith("candidates/") and not r["error"]:
                reuse[os.path.splitext(os.path.basename(r["file"]))[0]] = r
todo = [it for it in items if it["cid"] not in done][:LIMIT]
print("items", len(items), "done", len(done), "todo", len(todo), "reusable", sum(it["cid"] in reuse for it in todo), flush=True)

import easyocr  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

reader = easyocr.Reader(["en"], gpu=True, recognizer=False, verbose=False,
                        model_storage_directory="/data/project/smjeon/multimodal/cache/easyocr")
new = not os.path.exists(DST)
t0, n_new = time.time(), 0
with open(DST, "a", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    if new:
        w.writerow(COLS)
    for k, it in enumerate(todo, 1):
        try:
            with Image.open(it["path"]) as im:
                nf = getattr(im, "n_frames", 1)
                if it["cid"] in reuse:
                    r = reuse[it["cid"]]
                    w.writerow([it["cid"], it["culture"], nf, r["width"], r["height"], r["n_boxes"], r["area_frac"],
                                r["max_h_frac"], "", "v1"])
                    continue
                im.seek(0)
                im = im.convert("RGB")
                im.thumbnail((SIDE, SIDE))
                im = im.copy()
            hor, free = reader.detect(np.array(im), canvas_size=SIDE, min_size=10)
            boxes = [(b[0], b[1], b[2], b[3]) for b in hor[0]]
            boxes += [(min(p[0] for p in b), max(p[0] for p in b), min(p[1] for p in b), max(p[1] for p in b)) for b in free[0]]
            W, H = im.size
            area = sum(max(0, x2 - x1) * max(0, y2 - y1) for x1, x2, y1, y2 in boxes) / (W * H)
            mh = max((y2 - y1 for _, _, y1, y2 in boxes), default=0) / H
            w.writerow([it["cid"], it["culture"], nf, W, H, len(boxes), round(area, 5), round(mh, 5), "", "new"])
            n_new += 1
        except Exception as e:
            w.writerow([it["cid"], it["culture"], "", "", "", "", "", "", type(e).__name__, "new"])
        if k % 1000 == 0 or k == len(todo):
            f.flush()
            el = time.time() - t0
            print(f"{k}/{len(todo)}  new {n_new}  {n_new / el:.1f} new images/s  elapsed {el / 60:.1f} min", flush=True)
