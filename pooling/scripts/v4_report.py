"""pooling_v4_lang 문서에 넣을 숫자를 모은다.
사용: python -I v4_report.py <v4 폴더> <pooling_v4_lang>
"""
import collections
import csv
import json
import sys

V4, POOL = sys.argv[1:3]


def read(p):
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


keep = read(f"{V4}/corpus_keep.csv")
c = collections.Counter((r["culture"], r["reason"] or "keep") for r in keep)
print("== corpus by culture and reason")
for cc in ["KR", "IN", "EG", "ID", "RO", "RU"]:
    tot = sum(v for (x, _), v in c.items() if x == cc)
    print(cc, tot, {k: v for (x, k), v in sorted(c.items()) if x == cc})
print("total keep", sum(r["keep"] == "1" for r in keep), "/", len(keep))
lang = read(f"{V4}/lang_check.csv")
lc = collections.Counter((r["culture"], r["lang"]) for r in lang if r["reason"] not in ("empty_text", "no_letters", "kr_gif"))
print("== lang decision", dict(sorted(lc.items())))
lm = read(f"{V4}/lang_manual.csv")
print("== lang manual", dict(collections.Counter((r["cid"].split("_")[0], r["keep"]) for r in lm)))
pr = read(f"{V4}/presence.csv")
print("== presence", dict(collections.Counter((r["culture"], r["presence"]) for r in pr)))
pm = read(f"{V4}/presence_manual.csv")
print("== presence manual", dict(collections.Counter((r["cid"].split("_")[0], r["keep"], r["note"].split(":")[0]) for r in pm)))
st = json.load(open(f"{POOL}/pool_stats.json", encoding="utf-8"))
print("== pool", json.dumps(st, ensure_ascii=False, indent=1))
