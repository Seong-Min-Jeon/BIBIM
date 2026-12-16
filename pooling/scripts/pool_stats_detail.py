"""풀링 결과 문서용 상세 통계: 문화권별 kind 분포, 시스템 수 분포, 시스템별 기여, 이미지 열림 확인."""
import collections
import csv
import os
import sys

from PIL import Image

OUT = sys.argv[1]
pairs = list(csv.DictReader(open(os.path.join(OUT, "pairs.csv"), encoding="utf-8-sig")))
nq = len({p["query_id"] for p in pairs})
by = collections.defaultdict(list)
for p in pairs:
    by[p["culture"]].append(p)
by["ALL"] = pairs


def sys_of(p):
    return {s.split(":")[0] for s in p["systems"].split(";")}


for cc, ps in by.items():
    kind = collections.Counter(p["kind"] for p in ps)
    top = [p for p in ps if p["kind"] == "top"]
    ns = collections.Counter(int(p["n_systems"]) for p in top)
    found, only = collections.Counter(), collections.Counter()
    for p in top:
        ss = sys_of(p)
        found.update(ss)
        if len(ss) == 1:
            only.update(ss)
    print(f"[{cc}] pairs {len(ps)} | per query {len(ps)/nq:.1f} | kind {dict(kind)} | top per query {len(top)/nq:.1f}")
    print("   n_systems", sorted(ns.items()))
    print("   ", " ".join(f"{s}:found{found[s]}/only{only[s]}({only[s]/found[s]:.0%})" for s in sorted(found)))
    q_only = sum(1 for p in top if not (sys_of(p) & {"S1", "S2", "S3"}))
    print(f"    found only by Qwen(S4/S5) {q_only} ({q_only/len(top):.0%} of top)")

bad = []
files = [os.path.join("queries", f) for f in os.listdir(os.path.join(OUT, "queries"))]
for cc in os.listdir(os.path.join(OUT, "candidates")):
    files += [os.path.join("candidates", cc, f) for f in os.listdir(os.path.join(OUT, "candidates", cc))]
for f in files:
    try:
        with Image.open(os.path.join(OUT, f)) as im:
            im.seek(0)
            im.convert("RGB").size
    except Exception as e:
        bad.append((f, type(e).__name__))
print("images checked", len(files), "unreadable", len(bad), bad[:20])
