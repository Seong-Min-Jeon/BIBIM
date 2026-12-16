"""사람 판정용 영어-한국 밈 100쌍을 pooling_v4_lang 에서 다시 뽑는다.

이전 표본(pooling_v2 에서 뽑은 human_eval_EN_KR_100_pairs)을 최대한 유지한다.
질의 자리(H###)는 그대로 두고, 각 자리에서 새 풀의 그 질의 한국 쌍 중 하나를 균등하게 뽑은 것과 분포가 같도록 고른다.
  - kept       : 이전 쌍이 새 풀에 있고 최대 결합에서 남은 경우. 같은 번호에 그대로 두고 입력된 점수도 옮긴다.
  - same_query : 질의는 새 풀에 있지만 이전 쌍이 빠졌거나 남지 않은 경우. 같은 질의의 한국 쌍 중에서 새로 뽑는다.
  - new_query  : 질의가 새 풀에서 빠진 경우. 새 풀에서 같은 의도·같은 순번 자리를 채운 질의로 바꾸고 그 질의의 한국 쌍 중 하나를 균등하게 뽑는다.
무작위는 Random(f"human_eval_kr100_v4|{sample_id}").

출력 형식은 이전 표본과 같다: H###/영어.<ext>, H###/한국.<ext>, 밈쌍_목록.csv, 영어밈_한글번역.csv/.md, 점수_기준표.md.
새 질의의 번역은 --translations <csv> (열: sample_id, 영어 원문(정리), 한글 번역, 설명) 로 넣는다. 없으면 빈칸으로 둔다.

사용: python -I make_human_eval_kr100.py <작업 폴더> <이전 표본 폴더> <출력 폴더> [--translations <csv>] [--record <csv>]
"""
import csv
import os
import random
import shutil
import sys

B, OLD, OUT = sys.argv[1:4]
TR = sys.argv[sys.argv.index("--translations") + 1] if "--translations" in sys.argv else None
REC = sys.argv[sys.argv.index("--record") + 1] if "--record" in sys.argv else None
V4 = os.path.join(B, "pooling_v4_lang")
V2 = os.path.join(B, "pooling_v2")


def rows(p):
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


old = rows(os.path.join(OLD, "밈쌍_목록.csv"))
old_tr = {r["sample_id"]: r for r in rows(os.path.join(OLD, "영어밈_한글번역.csv"))}
score_col = [c for c in old[0] if c.endswith("_score")][0]
pairs = rows(os.path.join(V4, "pairs.csv"))
pair_by_id = {r["pair_id"]: r for r in pairs}
kr_block = {}
for r in pairs:
    if r["culture"] == "KR":
        kr_block.setdefault(r["query_id"], []).append(r)
for v in kr_block.values():
    v.sort(key=lambda r: r["pair_id"])
q4 = {r["query_id"]: r for r in rows(os.path.join(V4, "queries.csv"))}
q2 = {r["query_id"]: r for r in rows(os.path.join(V2, "queries.csv"))}
c4 = {r["cand_id"]: r for r in rows(os.path.join(V4, "candidates.csv"))}
slot4 = {(r["intent"], r["round"]): qid for qid, r in q4.items()}
qtext_col = [c for c in next(iter(q4.values())) if c.startswith("text(OCR+")][0]

v2_cands = {}
for r in rows(os.path.join(V2, "pairs.csv")):
    if r["culture"] == "KR":
        v2_cands.setdefault(r["query_id"], set()).add(r["cand_id"])
n2 = {q: len(v) for q, v in v2_cands.items()}

# 최대 결합(maximal coupling): 이전 쌍은 pooling_v2 의 그 질의 한국 쌍 n2개 중 균등하게 뽑혔다.
# 새 풀의 같은 질의 한국 쌍 n4개 중 균등하게 뽑은 것과 분포가 정확히 같으면서 이전 쌍을 최대한 남기도록
#   이전 쌍이 새 풀에 있으면 확률 min(1, n2/n4)로 남기고,
#   아니면 잔여 분포 w(x) = max(0, 1/n4 - [x가 이전 풀에도 있음]/n2) 에 비례해 새로 뽑는다.
sel = {}
for r in old:
    s = r["sample_id"]
    rng = random.Random(f"human_eval_kr100_v4|{s}")
    if r["query_id"] in q4:
        qid = r["query_id"]
        block = kr_block[qid]
        n4 = len(block)
        old_cands = v2_cands[qid]
        p_old = pair_by_id.get(r["pair_id"])
        if p_old and p_old["query_id"] == qid and p_old["cand_id"] == r["candidate_id"] and rng.random() < min(1.0, n2[qid] / n4):
            sel[s] = ("kept", p_old)
            continue
        w = [max(0.0, 1 / n4 - (1 / n2[qid] if p["cand_id"] in old_cands else 0.0)) for p in block]
        status = "same_query"
    else:
        q = q2[r["query_id"]]
        qid = slot4[(q["intent"], q["round"])]
        block = kr_block[qid]
        w = [1.0] * len(block)
        status = "new_query"
    sel[s] = (status, rng.choices(block, weights=w)[0])

new_tr = {r["sample_id"]: r for r in rows(TR)} if TR else {}
os.makedirs(OUT, exist_ok=True)
out_pairs, out_tr, rec = [], [], []
for r in old:
    s = r["sample_id"]
    status, p = sel[s]
    q, c = q4[p["query_id"]], c4[p["cand_id"]]
    qext, cext = os.path.splitext(q["file"])[1].lower(), os.path.splitext(c["file"])[1].lower()
    d = os.path.join(OUT, s)
    os.makedirs(d, exist_ok=True)
    for f in os.listdir(d):
        os.remove(os.path.join(d, f))
    shutil.copyfile(os.path.join(V4, q["file"]), os.path.join(d, "영어" + qext))
    shutil.copyfile(os.path.join(V4, c["file"]), os.path.join(d, "한국" + cext))
    out_pairs.append({
        "sample_id": s, "pair_id": p["pair_id"], "query_id": p["query_id"], "candidate_id": p["cand_id"],
        "query_image": f"{s}/영어{qext}", "query_text": q[qtext_col],
        "candidate_image": f"{s}/한국{cext}", "candidate_text": c["text(OCR)"],
        score_col: r[score_col] if status == "kept" else "",
    })
    if p["query_id"] == r["query_id"]:
        out_tr.append(old_tr[s])
    else:
        t = new_tr.get(s, {})
        out_tr.append({"sample_id": s, "영어 원문(정리)": t.get("영어 원문(정리)", ""), "한글 번역": t.get("한글 번역", ""), "설명": t.get("설명", "")})
    rec.append({"sample_id": s, "status": status, "old_pair_id": r["pair_id"], "old_query_id": r["query_id"],
                "old_candidate_id": r["candidate_id"], "pair_id": p["pair_id"], "query_id": p["query_id"],
                "candidate_id": p["cand_id"], "old_" + score_col: r[score_col]})  # 층(kind)은 눈가림 때문에 기록에 넣지 않는다


def write_csv(path, fields, data):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(data)


write_csv(os.path.join(OUT, "밈쌍_목록.csv"), list(out_pairs[0].keys()), out_pairs)
write_csv(os.path.join(OUT, "영어밈_한글번역.csv"), ["sample_id", "영어 원문(정리)", "한글 번역", "설명"], out_tr)
md = ["# 영어 밈 한글 번역 및 설명 (H001–H100)", ""]
img = {r["sample_id"]: r["query_image"] for r in out_pairs}
for t in out_tr:
    s = t["sample_id"]
    md += [f"## {s}", "", f"![영어 밈]({img[s]})", "", f"**원문:** {t['영어 원문(정리)']}", "",
           f"**번역:** {t['한글 번역']}", "", f"**설명:** {t['설명']}", "", "---", ""]
with open(os.path.join(OUT, "영어밈_한글번역.md"), "w", encoding="utf-8", newline="\r\n") as f:
    f.write("\n".join(md) + "\n")
shutil.copyfile(os.path.join(OLD, "점수_기준표.md"), os.path.join(OUT, "점수_기준표.md"))
if REC:
    write_csv(REC, list(rec[0].keys()), rec)

from collections import Counter
print("status", dict(Counter(s for s, _ in sel.values())))
print("kind", dict(Counter(p["kind"] for _, p in sel.values())))
print("distinct queries", len({p["query_id"] for _, p in sel.values()}), "distinct candidates", len({p["cand_id"] for _, p in sel.values()}))
print("empty translations", [t["sample_id"] for t in out_tr if not t["한글 번역"].strip()])
print("scores carried", [(r["sample_id"], r[score_col]) for r in out_pairs if r[score_col]])
