"""RU 교체 결과 확인: 다른 5개 문화권은 그대로인지, 옛 RU 번호가 재사용되지 않았는지, 파일이 모두 있는지.
사용: python -I check_ru_replace.py <풀 폴더> <보관 폴더>
"""
import collections
import csv
import os
import sys

OUT, ARC = sys.argv[1:3]
csv.field_size_limit(10**9)


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


op, np_ = read(f"{ARC}/pairs.csv"), read(f"{OUT}/pairs.csv")
oc, nc = read(f"{ARC}/candidates.csv"), read(f"{OUT}/candidates.csv")
ob, nb = read(f"{ARC}/judge/pairs_blind.csv"), read(f"{OUT}/judge/pairs_blind.csv")
for name, a, b in (("pairs", op, np_), ("candidates", oc, nc), ("pairs_blind", ob, nb)):
    x, y = [r for r in a if r["culture"] != "RU"], [r for r in b if r["culture"] != "RU"]
    assert x == y, name
    print(name, "non-RU rows identical:", len(x), "| RU", sum(r["culture"] == "RU" for r in a), "->", sum(r["culture"] == "RU" for r in b))

ids = [p["pair_id"] for p in np_]
assert len(ids) == len(set(ids))
ru_old = {p["pair_id"] for p in op if p["culture"] == "RU"}
ru_new = {p["pair_id"] for p in np_ if p["culture"] == "RU"}
assert not ru_old & set(ids)
print("pair ids unique:", len(ids), "| old RU ids reused:", len(ru_old & set(ids)), "| new RU ids", min(ru_new), "~", max(ru_new))

oset = {(p["query_id"], p["cand_id"]) for p in op if p["culture"] == "RU"}
nset = {(p["query_id"], p["cand_id"]) for p in np_ if p["culture"] == "RU"}
print("RU pairs kept", len(oset & nset), "| dropped", len(oset - nset), "| added", len(nset - oset))

opil = open(f"{ARC}/judge/pilot_pair_ids.txt").read().split()
npil = open(f"{OUT}/judge/pilot_pair_ids.txt").read().split()
assert [i for i in opil if i not in ru_old] == [i for i in npil if i not in ru_new]
print("pilot", len(npil), "| non-RU unchanged:", sum(i not in ru_new for i in npil), "| RU:", sum(i in ru_new for i in npil))

for p in np_:
    for k in ("query_file", "cand_file"):
        assert os.path.exists(os.path.join(OUT, p[k])), p[k]
ru_cands = {p["cand_id"] for p in np_ if p["culture"] == "RU"}
disk = os.listdir(f"{OUT}/candidates/RU")
assert len(disk) == len(ru_cands) == sum(c["culture"] == "RU" for c in nc)
print("all image files exist | RU images", len(disk))

blind = [r for r in nb if r["culture"] == "RU"]
print("RU blind rows with text", sum(bool(r["cand_text"]) for r in blind), "/", len(blind),
      "| leaked cols", sorted(set(nb[0]) & {"kind", "systems", "n_systems", "best_rank"}))
print("RU kind", dict(collections.Counter(p["kind"] for p in np_ if p["culture"] == "RU")))
print("ok")
