"""질의를 사용 의도 28개 × 10개(280개)로 넓힌다. 기존 150개는 그대로 두고 새 130개만 뽑는다.
build_corpus.py 와 같은 필터·같은 난수(Random(0))로 뽑으므로 기존 15개 범주의 앞 10개는 기존 질의와 같다.
새 13개 범주에서는 이미지가 열리지 않거나, 이미 뽑은 질의와 이미지·문구가 같으면 건너뛰고 다음 순번을 쓴다.
round 는 범주 안의 순번(1~10)이다. 앞 n라운드만 쓰면 범주마다 n개가 된다.
출력: <v2>/new/corpus/queries.jsonl, <v2>/new/corpus/query_images/*, <v2>/old_check/corpus/queries.jsonl, <v2>/queries_all.jsonl
사용: python -I extend_queries.py <datasets> <기존 queries.jsonl> <v2 폴더>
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

from PIL import Image

DS, OLD, V2 = sys.argv[1:4]
N_CAT, N_PER = 28, 10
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
assert len(by) == N_CAT
for c in cats:
    rng.shuffle(by[c])

old = [json.loads(l) for l in open(OLD, encoding="utf-8")]
old_by_file = {q["meta"]["orig"]: q for q in old}
assert len(old) == 150 and all(q["text"] == local[f] for f, q in old_by_file.items())

seen_md5, seen_text = {}, {}
for q in old:  # 기존 질의 사이의 중복은 건드리지 않고 알리기만 한다
    data = image_of(q["meta"]["orig"])
    m, t = hashlib.md5(data).hexdigest(), norm_text(q["text"])
    if m in seen_md5 or t in seen_text:
        print("[note] duplicate among present queries:", q["cid"], seen_md5.get(m) or seen_text.get(t))
    seen_md5.setdefault(m, q["cid"])
    seen_text.setdefault(t, q["cid"])

qdir = os.path.join(V2, "new", "corpus", "query_images")
os.makedirs(qdir)
all_q, new_q, skipped = [], [], collections.Counter()
for rank, c in enumerate(cats):
    n = 0
    while n < N_PER:
        fn = by[c].pop()
        if rank < 15:  # 기존 범주: 기존 질의가 그대로 나와야 한다
            assert fn in old_by_file, (c, fn)
            q = dict(old_by_file[fn])
        else:
            data = image_of(fn)
            m, t = hashlib.md5(data).hexdigest(), norm_text(local[fn])
            why = "unreadable" if not readable(data) else "same_image" if m in seen_md5 else "same_text" if t in seen_text else ""
            if why:
                skipped[why] += 1
                continue
            seen_md5[m], seen_text[t] = fn, fn
            p = os.path.join(qdir, fn)
            with open(p, "wb") as g:
                g.write(data)
            q = {"cid": "EN_" + os.path.splitext(fn)[0], "culture": "EN", "path": os.path.abspath(p), "text": local[fn],
                 "meta": {"dataset": "MemeMatch", "orig": fn, "usage_labels(model)": usage[fn]}}
            new_q.append(q)
        n += 1
        q = {**q, "meta": {**q["meta"], "intent": c, "round": n}}
        all_q.append(q)
assert len({q["cid"] for q in all_q}) == N_CAT * N_PER and len(new_q) == 130


def dump(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


dump(os.path.join(V2, "new", "corpus", "queries.jsonl"), new_q)
dump(os.path.join(V2, "old_check", "corpus", "queries.jsonl"), old[:30])  # 임베딩이 기존과 같은지 확인용
dump(os.path.join(V2, "queries_all.jsonl"), all_q)
print("all", len(all_q), "| new", len(new_q), "| skipped", dict(skipped))
print("per intent", sorted(collections.Counter(q["meta"]["intent"] for q in all_q).values()))
print("per round", sorted(collections.Counter(q["meta"]["round"] for q in all_q).items()))
print("old in rounds 1-8:", sum(q["meta"]["orig"] in old_by_file and q["meta"]["round"] <= 8 for q in all_q))
print("ext", dict(collections.Counter(os.path.splitext(q["meta"]["orig"])[1].lower() for q in new_q)))
