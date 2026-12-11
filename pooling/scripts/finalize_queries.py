"""OCR 결과로 최종 질의 280개를 정한다.
- 현재 질의 중 OCR 문구에 글자가 없거나 움직이는 이미지면 빼고, 같은 범주의 예비 질의(순서대로, 같은 조건 통과)로 바꾼다.
  바꾼 질의는 빠진 질의의 라운드를 그대로 받는다.
- 임베딩에는 OCR 문구(text)를 쓴다. 판정자에게 보여 줄 원래 문구(밈 속 글자 + 게시물 제목)는 meta.text_full 에 둔다.
출력: <v3>/qcorpus/queries.jsonl (임베딩 입력), <v3>/queries/final.csv (질의별 결정)
사용: python -I finalize_queries.py <v3 폴더>
"""
import collections
import csv
import json
import os
import sys

V3 = sys.argv[1]
with open(f"{V3}/queries/check.csv", encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))
with open(f"{V3}/queries/ocr.csv", encoding="utf-8", newline="") as f:
    ocr = {r["cid"]: r["ocr_text"] for r in csv.DictReader(f)}


def why_out(r):
    if int(r["n_frames"]) > 1:
        return "animated"
    if not any(ch.isalpha() for ch in ocr[r["cid"]]):
        return "no_ocr_text"
    return ""


final, log = [], []
by = collections.defaultdict(lambda: {"cur": [], "back": []})
order = []
for r in rows:
    if r["intent"] not in order:
        order.append(r["intent"])
    by[r["intent"]]["back" if r["backup"] else "cur"].append(r)
for c in order:
    backs = [b for b in sorted(by[c]["back"], key=lambda b: int(b["backup"])) if not why_out(b)]
    for r in sorted(by[c]["cur"], key=lambda r: int(r["round"])):
        reason = why_out(r)
        if reason:
            assert backs, f"no backup left for {c}"
            b = backs.pop(0)
            final.append((b, int(r["round"])))
            log.append({"intent": c, "round": r["round"], "query_id": r["cid"], "decision": f"removed:{reason}",
                        "replaced_by": b["cid"], "ocr_text": ocr[r["cid"]][:80]})
            log.append({"intent": c, "round": r["round"], "query_id": b["cid"], "decision": f"added:backup{b['backup']}",
                        "replaced_by": "", "ocr_text": ocr[b["cid"]][:80]})
        else:
            final.append((r, int(r["round"])))
            log.append({"intent": c, "round": r["round"], "query_id": r["cid"], "decision": "kept", "replaced_by": "",
                        "ocr_text": ocr[r["cid"]][:80]})

os.makedirs(f"{V3}/qcorpus", exist_ok=True)
with open(f"{V3}/qcorpus/queries.jsonl", "w", encoding="utf-8") as f:
    for r, rd in final:
        q = {"cid": r["cid"], "culture": "EN", "path": os.path.abspath(f"{V3}/queries/images/{r['orig']}"),
             "text": ocr[r["cid"]],
             "meta": {"dataset": "MemeMatch", "orig": r["orig"], "usage_labels(model)": r["usage"].split("|"),
                      "intent": r["intent"], "round": rd, "text_full": r["text"]}}
        f.write(json.dumps(q, ensure_ascii=False) + "\n")
with open(f"{V3}/queries/final.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["intent", "round", "query_id", "decision", "replaced_by", "ocr_text"])
    w.writeheader()
    w.writerows(log)
assert len(final) == 280 and len({r["cid"] for r, _ in final}) == 280
cnt = collections.Counter(x["decision"].split(":")[0] + ":" + x["decision"].split(":")[-1] for x in log)
print("final", len(final), dict(cnt))
print("per intent", sorted(collections.Counter(r["intent"] for r, _ in final).values()))
print("per round", sorted(collections.Counter(rd for _, rd in final).items()))
print("old (v2) queries kept:", sum(1 for x in log if x["decision"] == "kept"))
