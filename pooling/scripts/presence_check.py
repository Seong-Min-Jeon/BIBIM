"""언어 기준을 통과했거나 확인 대기인 후보에 대해, 이미지에 글자가 실제로 있는지 본다 (pooling_v1_text 와 같은 방식).
  1차: CRAFT 글자 영역(detect_corpus.py 결과) 면적 2% 이상이면 있음
  2차: 2% 미만은 긴 변을 1280px 로 맞춰(작은 이미지는 확대) 다시 검출, 1% 이상이면 있음
  나머지는 눈으로 확인 (워터마크·로고·장면 속 글자뿐이면 제외)
출력(<v4>/): presence.csv(cid, culture, area1, area2, presence), presence_review.tsv, presence_review_XX.jpg(30장씩)
사용: CUDA_VISIBLE_DEVICES=1 python -I presence_check.py <v4 폴더>
"""
import csv
import glob
import json
import sys

import easyocr
import numpy as np
from PIL import Image, ImageDraw

P = "/data/project/smjeon/multimodal/pooling"
V4 = sys.argv[1]
SIDE, CELL, COLS, ROWS = 1280, 300, 6, 5
with open(f"{V4}/lang_check.csv", encoding="utf-8", newline="") as f:
    target = {r["cid"]: r for r in csv.DictReader(f) if r["lang"] in ("pass", "review")}
box = {}
for path in glob.glob(f"{P}/v3/detect/boxes_*.csv"):
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if not r["error"]:
                box[r["cid"]] = r
items = {}
for cc in ["KR", "IN", "EG", "ID", "RO", "RU"]:
    for line in open(f"{P}/corpus/corpus_{cc}.jsonl", encoding="utf-8"):
        it = json.loads(line)
        if it["cid"] in target:
            items[it["cid"]] = it
missing = [c for c in target if c not in box]
assert not missing, f"no CRAFT result for {len(missing)} items, e.g. {missing[:3]}"
reader = easyocr.Reader(["en"], gpu=True, recognizer=False, verbose=False,
                        model_storage_directory="/data/project/smjeon/multimodal/cache/easyocr")


def area_of(im):
    s = SIDE / max(im.size)
    im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    hor, free = reader.detect(np.array(im), canvas_size=SIDE, min_size=10)
    boxes = [(b[0], b[1], b[2], b[3]) for b in hor[0]]
    boxes += [(min(p[0] for p in b), max(p[0] for p in b), min(p[1] for p in b), max(p[1] for p in b)) for b in free[0]]
    return sum(max(0, x2 - x1) * max(0, y2 - y1) for x1, x2, y1, y2 in boxes) / (im.width * im.height)


out, low = [], []
for cid, t in target.items():
    a1 = float(box[cid]["area_frac"])
    row = {"cid": cid, "culture": t["culture"], "area1": a1, "area2": "", "presence": "yes"}
    if a1 < 0.02:
        with Image.open(items[cid]["path"]) as im:
            im.seek(0)
            im = im.convert("RGB")
            im.load()
        a2 = area_of(im)
        row["area2"] = round(a2, 5)
        if a2 < 0.01:
            row["presence"] = "review"
            small = im.copy()
            small.thumbnail((CELL - 6, CELL - 22))
            low.append((cid, t["culture"], a2, items[cid]["text"], small))
    out.append(row)
with open(f"{V4}/presence.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["cid", "culture", "area1", "area2", "presence"])
    w.writeheader()
    w.writerows(out)
low.sort(key=lambda x: (x[1], x[2]))
with open(f"{V4}/presence_review.tsv", "w", encoding="utf-8") as tf:
    for k, (cid, cc, a, text, _) in enumerate(low):
        tf.write(f"{k}\t{cid}\t{cc}\t{a:.5f}\t{' '.join(text.split())[:100]}\n")
per = COLS * ROWS
for p in range(0, len(low), per):
    sheet = Image.new("RGB", (COLS * CELL, ROWS * CELL), "white")
    d = ImageDraw.Draw(sheet)
    for k, (cid, cc, a, text, im) in enumerate(low[p:p + per]):
        sheet.paste(im, (k % COLS * CELL + 3, k // COLS * CELL + 19))
        d.text((k % COLS * CELL + 3, k // COLS * CELL + 4), f"{p + k} {cc} {a * 100:.2f}%", fill="red")
    sheet.save(f"{V4}/presence_review_{p // per:02d}.jpg", quality=90)
print("targets", len(out), "rechecked", sum(r["area2"] != "" for r in out), "review", len(low))
