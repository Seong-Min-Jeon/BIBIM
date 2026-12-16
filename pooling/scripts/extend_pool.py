"""기존 풀에 새 질의의 풀을 더해 새 폴더로 내보낸다. 기존 풀은 고치지 않고, 기존 pair 행과 pair_id 도 그대로 둔다.
- 새 pair 에는 기존 번호 다음 번호를 무작위 순서로 준다 (기존 판정 결과를 그대로 쓸 수 있도록)
- queries.csv 에 intent, round 열을 더하고 라운드 순으로 정렬한다
사용: python -I extend_pool.py <기존 풀> <새 질의 풀> <출력 풀> <queries_all.jsonl>
"""
import csv
import json
import os
import random
import shutil
import sys

SRC, NEW, OUT, QALL = sys.argv[1:5]
csv.field_size_limit(10**9)


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        return r.fieldnames, list(r)


def write(path, cols, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


assert not os.path.exists(OUT)
pcols, old_p = read(f"{SRC}/pairs.csv")
ccols, old_c = read(f"{SRC}/candidates.csv")
qcols, old_q = read(f"{SRC}/queries.csv")
_, new_p = read(f"{NEW}/pairs.csv")
_, new_c = read(f"{NEW}/candidates.csv")
_, new_q = read(f"{NEW}/queries.csv")
assert not {q["query_id"] for q in old_q} & {q["query_id"] for q in new_q}

next_id = max(int(p["pair_id"][1:]) for p in old_p) + 1
order = list(new_p)
random.Random("v2_28x10").shuffle(order)
for k, p in enumerate(order, next_id):
    p["pair_id"] = f"P{k:05d}"
pairs = old_p + new_p
pairs.sort(key=lambda p: (p["query_id"], p["culture"], p["kind"] != "top", int(p["best_rank"] or 999)))

old_by_id = {c["cand_id"]: c for c in old_c}
for c in new_c:
    if c["cand_id"] in old_by_id:
        assert c == old_by_id[c["cand_id"]], c["cand_id"]
cands = old_c + [c for c in new_c if c["cand_id"] not in old_by_id]
cands.sort(key=lambda c: c["cand_id"])

meta = {q["cid"]: q["meta"] for q in map(json.loads, open(QALL, encoding="utf-8"))}
queries = old_q + new_q
assert {q["query_id"] for q in queries} == set(meta)
for q in queries:
    q["intent"], q["round"] = meta[q["query_id"]]["intent"], meta[q["query_id"]]["round"]
rank = {cid: i for i, cid in enumerate(meta)}
queries.sort(key=lambda q: (q["round"], rank[q["query_id"]]))

shutil.copytree(SRC, OUT, ignore=shutil.ignore_patterns("judge"))
n_new_img = 0
for sub in ["queries"] + [f"candidates/{cc}" for cc in os.listdir(f"{NEW}/candidates")]:
    for name in os.listdir(f"{NEW}/{sub}"):
        a, b = f"{NEW}/{sub}/{name}", f"{OUT}/{sub}/{name}"
        if os.path.exists(b):
            assert os.path.getsize(a) == os.path.getsize(b), b
        else:
            shutil.copy2(a, b)
            n_new_img += 1

write(f"{OUT}/pairs.csv", pcols, pairs)
write(f"{OUT}/candidates.csv", ccols, cands)
write(f"{OUT}/queries.csv", qcols + ["intent", "round"], queries)

stats = json.load(open(f"{SRC}/pool_stats.json", encoding="utf-8"))
n_q = len(queries)
for cc in [k for k in stats if k != "total"]:
    n = sum(p["culture"] == cc for p in pairs)
    stats[cc].update(pairs=n, pairs_per_query=round(n / n_q, 1), unique_candidates=sum(c["culture"] == cc for c in cands))
stats["total"].update(queries=n_q, pairs=len(pairs), unique_candidates=len(cands))
json.dump(stats, open(f"{OUT}/pool_stats.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(stats, ensure_ascii=False))
print("new pair ids", f"P{next_id:05d}", "~", f"P{next_id + len(new_p) - 1:05d}", "| new images", n_new_img)
