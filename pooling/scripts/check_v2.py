"""28×10 풀 확인: 기존 행이 그대로인지, 의도·라운드가 고른지, 상위 5개가 빠짐없는지, 판정 파일과 이미지가 맞는지.
사용: python -I check_v2.py <기존 풀> <새 풀>
"""
import collections
import csv
import itertools
import os
import sys

SRC, OUT = sys.argv[1:3]
csv.field_size_limit(10**9)


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


op, np_ = read(f"{SRC}/pairs.csv"), read(f"{OUT}/pairs.csv")
oc, nc = read(f"{SRC}/candidates.csv"), read(f"{OUT}/candidates.csv")
oq, nq = read(f"{SRC}/queries.csv"), read(f"{OUT}/queries.csv")
blind = read(f"{OUT}/judge/pairs_blind.csv")
pilot = open(f"{OUT}/judge/pilot_pair_ids.txt").read().split()

by_id = {p["pair_id"]: p for p in np_}
assert len(by_id) == len(np_) and all(by_id[p["pair_id"]] == p for p in op)
print("present pairs unchanged:", len(op), "| total", len(np_), "| new ids", min(set(by_id) - {p["pair_id"] for p in op}), "~", max(by_id))
cand_id = {c["cand_id"]: c for c in nc}
assert len(cand_id) == len(nc) and all(cand_id[c["cand_id"]] == c for c in oc)
qs = {q["query_id"]: q for q in nq}
assert all(all(qs[q["query_id"]][k] == v for k, v in q.items()) for q in oq)
print("present candidates and queries unchanged:", len(oc), len(oq), "| total", len(nc), len(nq))

assert collections.Counter(collections.Counter(q["intent"] for q in nq).values()) == {10: 28}
assert collections.Counter(collections.Counter(q["round"] for q in nq).values()) == {28: 10}
assert all(q["intent"] == q["usage_labels(model)"].split("|")[0] for q in nq)
print("28 intents x 10, 10 rounds x 28")

cultures = sorted({p["culture"] for p in np_})
blocks = collections.Counter((p["query_id"], p["culture"]) for p in np_)
assert len(blocks) == len(nq) * len(cultures)
print("blocks", len(blocks), "| pairs per block min/mean/max", min(blocks.values()), round(len(np_) / len(blocks), 1), max(blocks.values()))
slots = collections.Counter()
for p in np_:
    if p["kind"] == "top":
        for s in p["systems"].split(";"):
            name, r = s.split(":")
            assert 1 <= int(r) <= 5
            slots[(p["query_id"], p["culture"], name)] += 1
assert set(slots.values()) == {5} and len(slots) == len(blocks) * 5
print("every system has its top 5 in every block:", len(slots))
assert all(collections.Counter(p["kind"] for p in np_ if p["query_id"] == q)["mid"] == 12 for q in itertools.islice(qs, 280))
print("kind", dict(collections.Counter(p["kind"] for p in np_)))

assert len(blind) == len(np_) and {b["pair_id"] for b in blind} == set(by_id)
assert not set(blind[0]) & {"kind", "systems", "n_systems", "best_rank", "intent", "round"}
rounds = [int(qs[b["query_id"]]["round"]) for b in blind]
assert rounds == sorted(rounds)
runs = [k for k, _ in itertools.groupby((b["query_id"], b["culture"]) for b in blind)]
assert len(runs) == len(set(runs)) == len(blocks)
print("blind rows", len(blind), "| ordered by round, blocks contiguous")
for r in (8, 10):
    ids = {q["query_id"] for q in nq if int(q["round"]) <= r}
    print(f"rounds 1-{r}: queries", len(ids), "| pairs", sum(p["query_id"] in ids for p in np_),
          "| per intent", set(collections.Counter(q["intent"] for q in nq if int(q["round"]) <= r).values()))

assert len(pilot) == len(set(pilot)) == 200 and set(pilot) <= set(by_id)
print("pilot", dict(collections.Counter(by_id[i]["culture"] for i in pilot)), dict(collections.Counter(by_id[i]["kind"] for i in pilot)),
      "| new-query pairs", sum(by_id[i]["query_id"] not in {q["query_id"] for q in oq} for i in pilot))

for p in np_:
    assert os.path.exists(f"{OUT}/{p['query_file']}") and os.path.exists(f"{OUT}/{p['cand_file']}")
n_img = sum(len(os.listdir(f"{OUT}/candidates/{d}")) for d in os.listdir(f"{OUT}/candidates"))
assert n_img == len(nc) and len(os.listdir(f"{OUT}/queries")) == len(nq)
print("images: candidates", n_img, "queries", len(nq))
print("ok")
