"""영어 질의 × 나라별 후보 풀을 만들고, 판정에 쓸 원본 이미지와 쌍 목록을 내보낸다.

검색 방식(시스템) — 각각 상위 K(=5)개를 뽑아 합집합
  S1 egemma image+text  (문구 없는 후보는 이미지 임베딩으로 비교)
  S2 egemma text        (문구 있는 후보만)
  S3 egemma image
  S4 qwen2b image+text  (문구 있는 후보만)
  S5 qwen2b text        (문구 있는 후보만)
추가 후보: 중간 순위(S1 기준 50~300위) 2개, 무작위 2개 — 판정 기준 보정용
출력(<out>): pairs.csv, queries.csv, candidates.csv, queries/*, candidates/<CC>/*, pool_stats.json
"""
import csv
import json
import os
import random
import shutil
import sys

import numpy as np

P = "/data/project/smjeon/multimodal/pooling"
OUT = sys.argv[1]
K, N_MID, N_RAND = 5, 2, 2  # K=5: 평가 지표(@5)와 같은 깊이 → S1~S5 의 상위 5개는 모두 판정된다
CULTURES = sys.argv[2].split(",") if len(sys.argv) > 2 else ["KR", "IN", "EG", "ID", "RO", "RU"]
Q_DIR = sys.argv[3] if len(sys.argv) > 3 else P  # 질의와 질의 임베딩이 있는 폴더 (corpus/queries.jsonl, emb/*/EN.npz)


def load(path):
    z = np.load(path)
    return {k: z[k] for k in z.files}


def norm(x):
    x = x.astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-6)


queries = [json.loads(l) for l in open(f"{Q_DIR}/corpus/queries.jsonl", encoding="utf-8")]
qE, qQ = load(f"{Q_DIR}/emb/egemma/EN.npz"), load(f"{Q_DIR}/emb/qwen2b/EN.npz")
assert list(qE["ids"]) == [q["cid"] for q in queries]

pairs, chosen, stats = [], {}, {}
for cc in CULTURES:
    items = [json.loads(l) for l in open(f"{P}/corpus/corpus_{cc}.jsonl", encoding="utf-8")]
    cE, cQ = load(f"{P}/emb/egemma/{cc}.npz"), load(f"{P}/emb/qwen2b/{cc}.npz")
    has_t = cE["has_text"]
    t_idx = np.where(has_t)[0]
    # S1: 문구 있는 후보는 image_text, 없는 후보는 image 임베딩
    s1 = norm(cE["image"]).copy()
    if t_idx.size:
        s1[t_idx] = norm(cE["image_text"])
    systems = {"S1": (norm(qE["image_text"]), s1, np.arange(len(items))),
               "S3": (norm(qE["image"]), norm(cE["image"]), np.arange(len(items)))}
    if t_idx.size:
        systems["S2"] = (norm(qE["text"]), norm(cE["text"]), t_idx)
        systems["S4"] = (norm(qQ["image_text"]), norm(cQ["image_text"]), t_idx)
        systems["S5"] = (norm(qQ["text"]), norm(cQ["text"]), t_idx)
    n_pairs = 0
    for qi, q in enumerate(queries):
        rng = random.Random(f"{q['cid']}|{cc}")
        src = {}  # 후보 index -> [(system, rank)]
        s1_order = None
        for name, (Q, C, idx) in systems.items():
            sims = C @ Q[qi]
            order = idx[np.argsort(-sims)]
            if name == "S1":
                s1_order = order
            for r, ci in enumerate(order[:K], 1):
                src.setdefault(int(ci), []).append((name, r))
        top = set(src)
        mid_pool = [int(c) for c in s1_order[50:300] if int(c) not in top]
        for ci in rng.sample(mid_pool, min(N_MID, len(mid_pool))):
            src[ci] = [("MID", int(np.where(s1_order == ci)[0][0]) + 1)]
        rest = [c for c in range(len(items)) if c not in src]
        for ci in rng.sample(rest, min(N_RAND, len(rest))):
            src[ci] = [("RANDOM", 0)]
        for ci, ss in src.items():
            kind = "random" if ss[0][0] == "RANDOM" else ("mid" if ss[0][0] == "MID" else "top")
            it = items[ci]
            chosen[it["cid"]] = it
            pairs.append({"query_id": q["cid"], "culture": cc, "cand_id": it["cid"], "kind": kind,
                          "systems": ";".join(f"{s}:{r}" for s, r in ss),
                          "n_systems": sum(1 for s, _ in ss if s.startswith("S")),
                          "best_rank": min(r for s, r in ss) if kind == "top" else ""})
            n_pairs += 1
    stats[cc] = {"candidates_total": len(items), "pairs": n_pairs, "pairs_per_query": round(n_pairs / len(queries), 1),
                 "unique_candidates": sum(1 for c in chosen if c.startswith(cc + "_"))}
    print(cc, stats[cc], flush=True)

# 판정자에게 시스템 정보를 숨길 수 있도록 pair_id 는 무작위 순서로 부여
rng = random.Random(0)
rng.shuffle(pairs)
for k, p in enumerate(pairs, 1):
    p["pair_id"] = f"P{k:05d}"
pairs.sort(key=lambda p: (p["query_id"], p["culture"], p["kind"] != "top", p["best_rank"] or 999))

os.makedirs(f"{OUT}/queries", exist_ok=True)
for cc in CULTURES:
    os.makedirs(f"{OUT}/candidates/{cc}", exist_ok=True)


def export(it, sub):
    ext = os.path.splitext(it["path"])[1].lower() or ".jpg"
    name = f"{it['cid']}{ext}"
    shutil.copy(it["path"], f"{OUT}/{sub}/{name}")
    return f"{sub}/{name}"


qfile = {q["cid"]: export(q, "queries") for q in queries}
cfile = {cid: export(it, f"candidates/{it['culture']}") for cid, it in chosen.items()}

with open(f"{OUT}/pairs.csv", "w", encoding="utf-8-sig", newline="") as f:
    cols = ["pair_id", "query_id", "query_file", "culture", "cand_id", "cand_file", "kind", "systems", "n_systems", "best_rank"]
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    for p in pairs:
        w.writerow({**p, "query_file": qfile[p["query_id"]], "cand_file": cfile[p["cand_id"]]})
with open(f"{OUT}/queries.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(["query_id", "file", "orig_file", "text(OCR+제목)", "usage_labels(model)"])
    for q in queries:
        w.writerow([q["cid"], qfile[q["cid"]], q["meta"]["orig"], q["text"], "|".join(q["meta"]["usage_labels(model)"])])
with open(f"{OUT}/candidates.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(["cand_id", "culture", "file", "dataset", "split", "orig", "text(OCR)", "dataset_meta(json)"])
    for cid, it in sorted(chosen.items()):
        m = dict(it["meta"])
        w.writerow([cid, it["culture"], cfile[cid], m.pop("dataset", ""), m.pop("split", ""), m.pop("orig", ""), it["text"],
                    json.dumps(m, ensure_ascii=False)])
stats["total"] = {"queries": len(queries), "pairs": len(pairs), "unique_candidates": len(chosen),
                  "K": K, "mid": N_MID, "random": N_RAND}
json.dump(stats, open(f"{OUT}/pool_stats.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(stats["total"], ensure_ascii=False))
