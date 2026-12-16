"""판정자(LLM·사람)에게 줄 눈가림 입력을 만든다.
- judge/pairs_blind.csv     : kind/systems/순위를 뺀 pair 목록. (queries.csv 에 round 가 있으면 라운드,) 질의·문화권 순, 그 안은 pair_id(무작위 번호) 순
- judge/pilot_pair_ids.txt  : 파일럿 200개 (문화권별 같은 수, 그 안은 단순 무작위, 난수 1)
사용: python -I make_judge_files.py <pooling_v1 폴더>
"""
import collections
import csv
import os
import random
import sys

OUT = sys.argv[1]
N_PILOT = 200


def read(name):
    with open(os.path.join(OUT, name), encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


pairs = read("pairs.csv")
queries = read("queries.csv")
qtext = {r["query_id"]: r["text(OCR+제목)"] for r in queries}
qround = {r["query_id"]: int(r.get("round") or 0) for r in queries}
ctext = {r["cand_id"]: r["text(OCR)"] for r in read("candidates.csv")}
pairs.sort(key=lambda p: (qround[p["query_id"]], p["query_id"], p["culture"], p["pair_id"]))

os.makedirs(os.path.join(OUT, "judge"), exist_ok=True)
with open(os.path.join(OUT, "judge", "pairs_blind.csv"), "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(["pair_id", "query_id", "query_file", "query_text", "culture", "cand_id", "cand_file", "cand_text"])
    for p in pairs:
        w.writerow([p["pair_id"], p["query_id"], p["query_file"], qtext[p["query_id"]], p["culture"],
                    p["cand_id"], p["cand_file"], ctext[p["cand_id"]]])

by = collections.defaultdict(list)
for p in pairs:
    by[p["culture"]].append(p)
cultures = sorted(by)
rng = random.Random(1)
pilot = []
for i, cc in enumerate(cultures):
    n = N_PILOT // len(cultures) + (i < N_PILOT % len(cultures))
    pilot += rng.sample(by[cc], n)
pilot.sort(key=lambda p: (p["query_id"], p["culture"], p["pair_id"]))
with open(os.path.join(OUT, "judge", "pilot_pair_ids.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(p["pair_id"] for p in pilot) + "\n")

print(f"pairs_blind: {len(pairs)}  pilot: {len(pilot)}", dict(collections.Counter(p["culture"] for p in pilot)),
      "pilot kind:", dict(collections.Counter(p["kind"] for p in pilot)))
