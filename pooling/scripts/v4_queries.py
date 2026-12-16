"""v3 질의 280개에 영어 기준을 다시 적용해 v4 질의를 정한다.
- 영어 기준(lang_check.signal "EN")을 통과하면 남긴다.
- 통과하지 못한 질의와, 280개 전체를 눈으로 확인하며 문제가 보인 질의는 눈으로 본 결정(<v4>/query_manual.csv: cid, decision=keep|remove, note)을 따른다.
  통과하지 못했는데 결정이 없으면 멈춘다.
- 빼는 질의는 같은 범주의 예비 질의(check.csv 순서) 중 아직 안 쓴 것, 움직이지 않고 영어 기준을 통과한 첫 번째로 바꾸고, 라운드를 그대로 받는다.
출력: <v4>/qcorpus/queries.jsonl, <v4>/queries_final.csv
사용: python -I v4_queries.py <v3 폴더> <v4 폴더>
"""
import collections
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lang_check import signal  # noqa: E402

V3, V4 = sys.argv[1:3]
chk = list(csv.DictReader(open(f"{V3}/queries/check.csv", encoding="utf-8")))
ocr = {r["cid"]: r["ocr_text"] for r in csv.DictReader(open(f"{V3}/queries/ocr.csv", encoding="utf-8"))}
cur = [json.loads(l) for l in open(f"{V3}/qcorpus/queries.jsonl", encoding="utf-8")]
manual = {r["cid"]: r for r in csv.DictReader(open(f"{V4}/query_manual.csv", encoding="utf-8"))}
used = {q["cid"] for q in cur} | {r["query_id"] for r in csv.DictReader(open(f"{V3}/queries/final.csv", encoding="utf-8"))}
backups = collections.defaultdict(list)
for r in chk:
    if r["backup"]:
        backups[r["intent"]].append(r)

final, log = [], []
for q in cur:
    ok = signal("EN", q["text"])
    dec = manual[q["cid"]]["decision"] if q["cid"] in manual else "keep" if ok else None
    if dec is None:
        sys.exit(f"no manual decision for {q['cid']}")
    if dec == "keep":
        final.append(q)
        log.append({"query_id": q["cid"], "intent": q["meta"]["intent"], "round": q["meta"]["round"],
                    "decision": "kept" if q["cid"] not in manual else "kept:manual", "note": manual.get(q["cid"], {}).get("note", "")})
        continue
    c = q["meta"]["intent"]
    b = next(b for b in backups[c] if b["cid"] not in used and int(b["n_frames"]) == 1 and signal("EN", ocr[b["cid"]]))
    used.add(b["cid"])
    nq = {"cid": b["cid"], "culture": "EN", "path": os.path.abspath(f"{V3}/queries/images/{b['orig']}"), "text": ocr[b["cid"]],
          "meta": {"dataset": "MemeMatch", "orig": b["orig"], "usage_labels(model)": b["usage"].split("|"), "intent": c,
                   "round": q["meta"]["round"], "text_full": b["text"]}}
    final.append(nq)
    log.append({"query_id": q["cid"], "intent": c, "round": q["meta"]["round"], "decision": "removed:manual",
                "note": manual[q["cid"]]["note"]})
    log.append({"query_id": b["cid"], "intent": c, "round": q["meta"]["round"], "decision": f"added:backup{b['backup']}", "note": ""})

os.makedirs(f"{V4}/qcorpus", exist_ok=True)
with open(f"{V4}/qcorpus/queries.jsonl", "w", encoding="utf-8") as f:
    for q in final:
        f.write(json.dumps(q, ensure_ascii=False) + "\n")
with open(f"{V4}/queries_final.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["query_id", "intent", "round", "decision", "note"])
    w.writeheader()
    w.writerows(log)
assert len(final) == 280 and len({q["cid"] for q in final}) == 280
print(dict(collections.Counter(x["decision"].split(":")[0] + (":" + x["decision"].split(":")[1] if ":" in x["decision"] else "") for x in log)))
print("per intent", sorted(collections.Counter(q["meta"]["intent"] for q in final).values()))
print("per round", sorted(collections.Counter(q["meta"]["round"] for q in final).items()))
