"""질의 280개와 범주별 예비 질의의 문구·움직임을 검사한다.
- 기존 150개: pooling_v1_text 의 판정(manual_no_text.csv)을 그대로 쓴다 (4개 제외). 움직이는 이미지인지는 다시 본다.
- 새 130개와 예비 질의(범주마다 다음 순번 4개): 움직이는 이미지인지 보고, 글자 영역을 검출한다(1차 2% 미만은 확대 재검사).
  재검사 뒤 1% 미만은 눈으로 볼 모음 이미지로 만든다.
예비 질의는 extend_queries.py 와 같은 필터·같은 난수·같은 건너뛰기 규칙(열리지 않음, 같은 이미지, 같은 문구)으로 이어서 뽑는다.
출력(<v3>/queries/): check.csv, images/<orig>, review_q.jpg, review_q.tsv
사용: CUDA_VISIBLE_DEVICES=1 python -I v3_queries.py <datasets> <v2 queries_all.jsonl> <v1 manual_no_text.csv> <v3 폴더>
"""
import collections
import csv
import hashlib
import io
import json
import os
import random
import re
import sys
import zipfile

import easyocr
import numpy as np
from PIL import Image, ImageDraw

DS, ALL, MANUAL, V3 = sys.argv[1:5]
N_CAT, N_PER, N_BACK, SIDE = 28, 10, 4, 1280
csv.field_size_limit(10**9)
z = zipfile.ZipFile(os.path.join(DS, "raw", "en", "archive.zip"))
names = set(z.namelist())


def clean(t):
    return re.sub(r"\s+", " ", (t or "")).strip()


def rows_of(name):
    with z.open(f"annotations/annotations/{name}") as f:
        yield from csv.reader(io.TextIOWrapper(f, encoding="utf-8", errors="replace"))


def image_of(fn):
    return z.read(f"images/_filtered_images/{fn}")


def readable(data):
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.seek(0)
            return min(im.convert("RGB").size) > 0
    except Exception:
        return False


def norm_text(t):
    return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()


local = {r[0]: clean(r[1]) for r in rows_of("local_context.csv") if len(r) >= 2}
usage = {r[0]: r[1].split("|") for r in rows_of("usage_result.csv") if len(r) >= 2}
used = {l.split(",")[0] for l in open(os.path.join(DS, "bench_staging", "en", "en_meta.csv"), encoding="utf-8")}
cands = [fn for fn, t in local.items()
         if fn.startswith("meme_submissions_") and fn in usage and fn not in used and 30 <= len(t) <= 200
         and sum(c.isascii() for c in t) / len(t) >= 0.95 and f"images/_filtered_images/{fn}" in names]
by = collections.defaultdict(list)
for fn in sorted(cands):
    by[usage[fn][0]].append(fn)
rng = random.Random(0)
cats = sorted(by, key=lambda k: -len(by[k]))[:N_CAT]
for c in cats:
    rng.shuffle(by[c])

cur = [json.loads(l) for l in open(ALL, encoding="utf-8")]
assert len(cur) == N_CAT * N_PER
cur_by_cat = collections.defaultdict(list)
for q in cur:
    cur_by_cat[q["meta"]["intent"]].append(q)
seen_md5, seen_text = set(), set()
for q in cur:
    seen_md5.add(hashlib.md5(image_of(q["meta"]["orig"])).hexdigest())
    seen_text.add(norm_text(q["text"]))

rows = []
for rank, c in enumerate(cats):
    lst = list(by[c])
    picked = [q["meta"]["orig"] for q in cur_by_cat[c]]
    # 같은 순서로 꺼내며 현재 질의 10개를 다 지나간 다음부터 예비를 고른다
    left = set(picked)
    while left:
        left.discard(lst.pop())
    for q in sorted(cur_by_cat[c], key=lambda q: q["meta"]["round"]):
        rows.append({"cid": q["cid"], "orig": q["meta"]["orig"], "intent": c, "round": q["meta"]["round"], "backup": "",
                     "old": rank < 15, "text": q["text"], "usage": "|".join(q["meta"]["usage_labels(model)"])})
    nb = 0
    while nb < N_BACK and lst:
        fn = lst.pop()
        data = image_of(fn)
        m, t = hashlib.md5(data).hexdigest(), norm_text(local[fn])
        if not readable(data) or m in seen_md5 or t in seen_text:
            continue
        seen_md5.add(m)
        seen_text.add(t)
        nb += 1
        rows.append({"cid": "EN_" + os.path.splitext(fn)[0], "orig": fn, "intent": c, "round": "", "backup": nb,
                     "old": False, "text": local[fn], "usage": "|".join(usage[fn])})

with open(MANUAL, encoding="utf-8", newline="") as f:
    manual = {os.path.splitext(os.path.basename(r["file"]))[0]: r["reason"] for r in csv.DictReader(f)
              if r["file"].startswith("queries/")}
reader = easyocr.Reader(["en"], gpu=True, recognizer=False, verbose=False,
                        model_storage_directory="/data/project/smjeon/multimodal/cache/easyocr")


def area_of(im, upscale):
    if upscale:
        s = SIDE / max(im.size)
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    else:
        im = im.copy()
        im.thumbnail((SIDE, SIDE))
    hor, free = reader.detect(np.array(im), canvas_size=SIDE, min_size=10)
    boxes = [(b[0], b[1], b[2], b[3]) for b in hor[0]]
    boxes += [(min(p[0] for p in b), max(p[0] for p in b), min(p[1] for p in b), max(p[1] for p in b)) for b in free[0]]
    return sum(max(0, x2 - x1) * max(0, y2 - y1) for x1, x2, y1, y2 in boxes) / (im.width * im.height)


os.makedirs(f"{V3}/queries/images", exist_ok=True)
imgs = {}
for r in rows:
    data = image_of(r["orig"])
    with open(f"{V3}/queries/images/{r['orig']}", "wb") as g:
        g.write(data)
    with Image.open(io.BytesIO(data)) as im:
        r["n_frames"] = getattr(im, "n_frames", 1)
        im.seek(0)
        im = im.convert("RGB")
        im.load()
    r["area1"] = round(area_of(im, False), 5)
    r["area2"] = round(area_of(im, True), 5) if r["area1"] < 0.02 else ""
    if r["n_frames"] > 1:
        r["status"] = "animated"
    elif r["old"]:
        r["status"] = f"v1_{manual[r['cid']]}" if r["cid"] in manual else "ok"
    elif r["area1"] < 0.02 and r["area2"] < 0.01:
        r["status"] = "review"
    else:
        r["status"] = "ok"
    imgs[r["cid"]] = im
cols = ["cid", "orig", "intent", "round", "backup", "old", "n_frames", "area1", "area2", "status", "text", "usage"]
with open(f"{V3}/queries/check.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
rev = [r for r in rows if r["status"] == "review"]
CELL, COLS = 280, 6
sheet = Image.new("RGB", (COLS * CELL, max(1, (len(rev) + COLS - 1) // COLS) * CELL), "white")
d = ImageDraw.Draw(sheet)
with open(f"{V3}/queries/review_q.tsv", "w", encoding="utf-8") as tf:
    for k, r in enumerate(rev):
        im = imgs[r["cid"]].copy()
        im.thumbnail((CELL - 6, CELL - 22))
        sheet.paste(im, (k % COLS * CELL + 3, k // COLS * CELL + 19))
        d.text((k % COLS * CELL + 3, k // COLS * CELL + 4), f"{k} {r['area2'] * 100:.2f}%", fill="red")
        tf.write(f"{k}\t{r['cid']}\t{r['intent']}\t{r['round'] or 'backup' + str(r['backup'])}\t{r['text'][:90]}\n")
sheet.save(f"{V3}/queries/review_q.jpg", quality=88)
print("rows", len(rows), dict(collections.Counter((("backup" if r["backup"] else "current"), r["status"]) for r in rows)))
