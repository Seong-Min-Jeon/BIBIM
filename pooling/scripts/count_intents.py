"""MemeMatch 질의 후보를 의도 라벨별로 센다. build_corpus.py 의 질의 필터와 같은 조건이다. 파일은 만들지 않는다.
28개로 넓혀 뽑아도 지금의 질의 150개가 그대로 남는지도 확인한다.
사용: python -I count_intents.py <datasets> <queries.jsonl>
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

DS, QUERIES = sys.argv[1:3]
csv.field_size_limit(10**9)
z = zipfile.ZipFile(os.path.join(DS, "raw", "en", "archive.zip"))
names = set(z.namelist())
print("csv in zip:", [n for n in names if n.endswith(".csv")][:20])


def clean(t):
    return re.sub(r"\s+", " ", (t or "")).strip()


def rows_of(name):
    with z.open(f"annotations/annotations/{name}") as f:
        yield from csv.reader(io.TextIOWrapper(f, encoding="utf-8", errors="replace"))


local = {r[0]: clean(r[1]) for r in rows_of("local_context.csv") if len(r) >= 2}
usage_rows = [r for r in rows_of("usage_result.csv") if len(r) >= 2]
print("usage rows", len(usage_rows), "sample:", [r[:3] for r in usage_rows[:4]])
usage = {r[0]: r[1].split("|") for r in usage_rows}
print("labels per meme:", sorted(collections.Counter(len(v) for v in usage.values()).items())[:12])
used = {l.split(",")[0] for l in open(os.path.join(DS, "bench_staging", "en", "en_meta.csv"), encoding="utf-8")}
cands = [fn for fn, t in local.items()
         if fn.startswith("meme_submissions_") and fn in usage and fn not in used and 30 <= len(t) <= 200
         and sum(c.isascii() for c in t) / len(t) >= 0.95 and f"images/_filtered_images/{fn}" in names]
print("candidates", len(cands))
by = collections.defaultdict(list)
for fn in sorted(cands):
    by[usage[fn][0]].append(fn)
anywhere = collections.Counter(l for fn in cands for l in set(usage[fn]))
print("first-label categories:", len(by), "| any-position labels:", len(anywhere))
order = sorted(by, key=lambda k: -len(by[k]))
for i, c in enumerate(order, 1):
    print(f"{i:>3} {len(by[c]):>7} {100 * len(by[c]) / len(cands):>5.1f}% any={anywhere[c]:>7}  {c}")

now = [json.loads(l) for l in open(QUERIES, encoding="utf-8")]
now_files = [q["meta"]["orig"] for q in now]
rng = random.Random(0)
cats = order[:28]
for c in cats:
    rng.shuffle(by[c])
pick, k = [], 0
n_q = 28 * 10
while len(pick) < n_q:
    c = cats[k % len(cats)]
    if by[c]:
        pick.append(by[c].pop())
    k += 1
print("present 150 kept in 28x10 pick:", len(set(now_files) & set(pick)))
print("picked per category:", sorted(collections.Counter(usage[fn][0] for fn in pick).values()))
print("present 15 == order[:15]:", {q["meta"]["usage_labels(model)"][0] for q in now} == set(order[:15]))
for c in order[15:28]:
    print(f"\n[{c}]")
    for fn in [f for f in pick if usage[f][0] == c][:4]:
        print("  -", local[fn][:110].encode("ascii", "replace").decode())
