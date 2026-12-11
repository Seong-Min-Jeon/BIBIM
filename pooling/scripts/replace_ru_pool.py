"""내보낸 풀의 RU 부분만 새 RU 풀로 바꾼다. 다른 5개 문화권의 행과 pair_id 는 그대로 둔다.
- 옛 RU pair_id 는 다시 쓰지 않고, 새 RU pair 에 이어지는 번호를 무작위 순서로 준다 (옛 판정 결과가 다른 pair 에 붙는 일을 막기 위해)
- 바꾸기 전의 pairs.csv, candidates.csv, pool_stats.json, judge/, candidates/RU 는 <보관 폴더>로 옮겨 둔다
사용: python -I replace_ru_pool.py <풀 폴더> <새 RU 풀 폴더> <보관 폴더>
"""
import csv
import json
import os
import random
import shutil
import sys

OUT, NEW, ARC = sys.argv[1:4]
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


pcols, old_p = read(f"{OUT}/pairs.csv")
ccols, old_c = read(f"{OUT}/candidates.csv")
_, new_p = read(f"{NEW}/pairs.csv")
_, new_c = read(f"{NEW}/candidates.csv")
assert {p["culture"] for p in new_p} == {"RU"} and {c["culture"] for c in new_c} == {"RU"}
assert not os.path.exists(ARC)

next_id = max(int(p["pair_id"][1:]) for p in old_p) + 1
order = list(new_p)
random.Random("RU_ocr").shuffle(order)
for k, p in enumerate(order, next_id):
    p["pair_id"] = f"P{k:05d}"

pairs = [p for p in old_p if p["culture"] != "RU"] + new_p
pairs.sort(key=lambda p: (p["query_id"], p["culture"], p["kind"] != "top", int(p["best_rank"] or 999)))
cands = sorted([c for c in old_c if c["culture"] != "RU"] + new_c, key=lambda c: c["cand_id"])

os.makedirs(ARC)
for name in ("pairs.csv", "candidates.csv", "pool_stats.json"):
    shutil.copy2(f"{OUT}/{name}", f"{ARC}/{name}")
shutil.copytree(f"{OUT}/judge", f"{ARC}/judge")
shutil.move(f"{OUT}/candidates/RU", f"{ARC}/candidates_RU")
shutil.copytree(f"{NEW}/candidates/RU", f"{OUT}/candidates/RU")

write(f"{OUT}/pairs.csv", pcols, pairs)
write(f"{OUT}/candidates.csv", ccols, cands)
stats = json.load(open(f"{OUT}/pool_stats.json", encoding="utf-8"))
stats["RU"] = json.load(open(f"{NEW}/pool_stats.json", encoding="utf-8"))["RU"]
stats["total"].update(pairs=len(pairs), unique_candidates=len(cands))
json.dump(stats, open(f"{OUT}/pool_stats.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(stats["RU"], ensure_ascii=False), json.dumps(stats["total"], ensure_ascii=False))
