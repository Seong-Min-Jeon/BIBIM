"""풀링용 코퍼스 목록을 만든다.
- 후보: 6개국 전체 이미지 (KR, IN, EG, ID, RO, RU) → <out>/corpus_<CC>.jsonl
- 질의: MemeMatch Reddit 밈 N개 (사용 의도별 층화) → <out>/queries.jsonl + 이미지 추출(<out>/query_images/)
각 줄: {cid, culture, path, text, meta}
사용: python -I build_corpus.py <datasets 루트> <out> [질의 수]
"""
import collections
import csv
import io
import json
import os
import random
import re
import sys
import zipfile

DS, OUT = sys.argv[1], sys.argv[2]
NQ = int(sys.argv[3]) if len(sys.argv) > 3 else 150
E = os.path.join(DS, "extracted")
csv.field_size_limit(10**9)
os.makedirs(OUT, exist_ok=True)


def clean(t):
    return re.sub(r"\s+", " ", (t or "")).strip()


def write(cc, rows):
    with open(os.path.join(OUT, f"corpus_{cc}.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[{cc}] {len(rows)} candidates, with text {sum(1 for r in rows if r['text'])}")


# KR: KMD (train/val/test 라벨 json 의 이름 → part1/part2 이미지)
idx = {}
for part in ("part1", "part2"):
    for dp, _, fs in os.walk(os.path.join(E, "kr", part)):
        for f in fs:
            idx.setdefault(f, os.path.join(dp, f))
rows, seen = [], set()
for split in ("train", "val", "test"):
    for r in json.load(open(os.path.join(E, "kr", "KMD-main", "data", f"{split}.json"), encoding="utf-8")):
        if r["name"] in idx and r["name"] not in seen:
            seen.add(r["name"])
            rows.append({"cid": "KR_" + os.path.splitext(r["name"])[0], "culture": "KR", "path": idx[r["name"]],
                         "text": clean(r.get("ocr_text")),
                         "meta": {"dataset": "KMD", "split": split, "orig": r["name"], "isNegative": r.get("isNegative"),
                                  "category": r.get("category"), "caption": r.get("caption")}})
write("KR", rows)

# IN: Memotion 3 (train.csv 쉼표, val.csv 탭, test.csv 쉼표)
rows = []
for split, fn, img_dir, delim in (("train", "memotion3/memotion3/train.csv", "trainImages/trainImages", ","),
                                  ("val", "memotion3-val/val.csv", "valImages/valImages", "\t"),
                                  ("test", "memotion3-test/test.csv", "testImages/testImages", ",")):
    with open(os.path.join(E, "in", fn), encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f, delimiter=delim):
            i = (r.get("") or "").strip()
            p = os.path.join(E, "in", img_dir, f"{i}.jpg")
            if i and os.path.exists(p):
                rows.append({"cid": f"IN_{split}_{i}", "culture": "IN", "path": p, "text": clean(r.get("ocr")),
                             "meta": {"dataset": "Memotion3", "split": split, "orig": i,
                                      **{k: r.get(k) for k in ("humour", "sarcastic", "offensive", "motivational", "overall") if r.get(k)}}})
write("IN", rows)

# EG: AHA-Memes 이집트 방언 전체 split
rows = []
d = os.path.join(E, "eg", "AHA_Egyptian")
for r in csv.DictReader(open(os.path.join(d, "metadata.csv"), encoding="utf-8-sig")):
    p = os.path.join(d, r["image_path"])
    if os.path.exists(p):
        rows.append({"cid": "EG_" + os.path.splitext(os.path.basename(r["image_path"]))[0], "culture": "EG", "path": p,
                     "text": clean(r["meta.ocr_text"] or r["text"]),
                     "meta": {"dataset": "AHA-Memes", "split": r["split"], "orig": r["original_filename"], "label": r["label"],
                              "annotation_source": r["annotation_source"], "en_translation(model)": r["meta.ocr_english_translation"]}})
write("EG", rows)

# ID: INDOMEME 전체
rows = []
d = os.path.join(E, "id", "INDOMEME")
for r in csv.DictReader(open(os.path.join(d, "metadata.csv"), encoding="utf-8-sig")):
    p = os.path.join(d, r["image_path"])
    if os.path.exists(p):
        rows.append({"cid": "ID_" + os.path.splitext(os.path.basename(r["image_path"]))[0], "culture": "ID", "path": p,
                     "text": clean(r["ocr"]),
                     "meta": {"dataset": "INDOMEME", "split": r["split"], "orig": r["original_filename"],
                              "hate_final": r["hate_final"], "caption(model)": r["caption"]}})
write("ID", rows)

# RO: RoMemes v2 (text → 없으면 text_complete)
rows = []
d = os.path.join(E, "ro")
imgs = {os.path.splitext(f)[0]: f for f in os.listdir(os.path.join(d, "images"))}
for r in csv.DictReader(open(os.path.join(d, "metadata.tsv"), encoding="utf-8"), delimiter="\t"):
    if r["ID"] not in imgs:
        continue
    text = ""
    for sub in ("text", "text_complete"):
        tp = os.path.join(d, sub, r["ID"] + ".txt")
        if os.path.exists(tp):
            text = clean(open(tp, encoding="utf-8").read())
            break
    rows.append({"cid": "RO_" + r["ID"], "culture": "RO", "path": os.path.join(d, "images", imgs[r["ID"]]), "text": text,
                 "meta": {"dataset": "RoMemes v2", "orig": r["ID"], "Sentiment1": r["Sentiment1"], "Sentiment2": r["Sentiment2"],
                          "Political": r["Political"]}})
write("RO", rows)

# RU: 독성 밈 (문구 없음)
rows = []
for r in csv.DictReader(open(os.path.join(DS, "raw", "ru", "labels.csv"), encoding="utf-8")):
    p = os.path.join(E, "ru", r["image_path"])
    if os.path.exists(p):
        rows.append({"cid": "RU_" + os.path.splitext(os.path.basename(p))[0], "culture": "RU", "path": p, "text": "",
                     "meta": {"dataset": "RUToxicMemes", "orig": r["image_path"], "is_toxic": r["is_toxic"]}})
write("RU", rows)

# 질의: MemeMatch Reddit 밈, 사용 의도(첫 라벨)별 층화, 벤치마크 영어 표본과 겹치지 않게
z = zipfile.ZipFile(os.path.join(DS, "raw", "en", "archive.zip"))
names = set(z.namelist())


def rows_of(name, header=True):
    with z.open(f"annotations/annotations/{name}") as f:
        t = io.TextIOWrapper(f, encoding="utf-8", errors="replace")
        yield from (csv.DictReader(t) if header else csv.reader(t))


local = {r[0]: clean(r[1]) for r in rows_of("local_context.csv", header=False) if len(r) >= 2}
usage = {r[0]: r[1].split("|") for r in rows_of("usage_result.csv", header=False) if len(r) >= 2}
used = {l.split(",")[0] for l in open(os.path.join(DS, "bench_staging", "en", "en_meta.csv"), encoding="utf-8")}
cands = [fn for fn, t in local.items()
         if fn.startswith("meme_submissions_") and fn in usage and fn not in used and 30 <= len(t) <= 200
         and sum(c.isascii() for c in t) / len(t) >= 0.95 and f"images/_filtered_images/{fn}" in names]
by = collections.defaultdict(list)
for fn in sorted(cands):
    by[usage[fn][0]].append(fn)
rng = random.Random(0)
cats = sorted(by, key=lambda k: -len(by[k]))[:15]  # 흔한 사용 의도 15개
for c in cats:
    rng.shuffle(by[c])
pick, k = [], 0
while len(pick) < NQ:
    c = cats[k % len(cats)]
    if by[c]:
        pick.append(by[c].pop())
    k += 1
qdir = os.path.join(OUT, "query_images")
os.makedirs(qdir, exist_ok=True)
with open(os.path.join(OUT, "queries.jsonl"), "w", encoding="utf-8") as f:
    for fn in pick:
        p = os.path.join(qdir, fn)
        with open(p, "wb") as g:
            g.write(z.read(f"images/_filtered_images/{fn}"))
        f.write(json.dumps({"cid": "EN_" + os.path.splitext(fn)[0], "culture": "EN", "path": p, "text": local[fn],
                            "meta": {"dataset": "MemeMatch", "orig": fn, "usage_labels(model)": usage[fn]}},
                           ensure_ascii=False) + "\n")
print(f"[EN queries] {len(pick)} from {len(cands)} candidates; categories:", collections.Counter(usage[fn][0] for fn in pick))
