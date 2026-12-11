"""그 문화권 언어의 문구가 이미지에 있는 밈만으로 다시 만든 풀(pooling_v4_lang). 앞 풀(pooling_v3_text, pooling_v2)의 쌍과 pair_id 는 최대한 그대로 쓴다.
(build_pool_v3.py 와 같고, 후보는 v4/corpus_keep.csv, 질의는 v4/qcorpus, 번호는 v3 와 v2 의 쌍 모두에서 이어받는다.)

달라진 점 (build_pools.py 대비)
- 후보: corpus_keep.csv 의 keep=1 만 검색한다 (문구 칸이 비었거나 글자가 없는 밈, KR GIF 제외).
- 질의: v3 최종 280개. 문구 임베딩(image_text, text)은 EasyOCR 로 다시 읽은 이미지 속 글자로 만든 것이다.
- 상위 층: S1~S5 의 상위 5개 합집합 (방식은 같음).
- 중간 층: 기존 중간 표본이 남아 있고(후보 유지) 새 S1 순위가 51~300위 안이면 그대로 쓰고, 모자란 만큼 새로 뽑는다.
- 무작위 층: 기존 무작위 표본이 남아 있으면 그대로 쓰고(무작위 표본은 질의 임베딩과 무관), 모자란 만큼 새로 뽑는다.
- pair_id: (질의, 후보)가 pooling_v2 에 있던 쌍이면 그 번호를 그대로 쓰고, 새 쌍은 기존 최대 번호 다음부터 무작위 순서로 붙인다.
출력(<out>): pairs.csv(+in_v2), queries.csv, candidates.csv, queries/*, candidates/<CC>/*, pool_stats.json,
            extra_judged.csv(pooling_v2 쌍 중 질의·후보는 남았지만 새 풀에는 들지 않은 쌍)
사용: python -I build_pool_v4.py <out> <pooling_v3_text 폴더> <pooling_v2 폴더> <v4 폴더>
"""
import collections
import csv
import json
import os
import random
import shutil
import sys

import numpy as np

P = "/data/project/smjeon/multimodal/pooling"
OUT, OLD, OLDER, V3 = sys.argv[1:5]  # V3 자리는 v4 폴더 (qcorpus, qemb, corpus_keep.csv)
K, N_MID, N_RAND = 5, 2, 2
CULTURES = ["KR", "IN", "EG", "ID", "RO", "RU"]
assert not os.path.exists(OUT)
csv.field_size_limit(10**9)


def load(path):
    z = np.load(path)
    return {k: z[k] for k in z.files}


def norm(x):
    x = x.astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-6)


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


queries = [json.loads(l) for l in open(f"{V3}/qcorpus/queries.jsonl", encoding="utf-8")]
qE, qQ = load(f"{V3}/qemb/egemma/EN.npz"), load(f"{V3}/qemb/qwen2b/EN.npz")
assert list(qE["ids"]) == [q["cid"] for q in queries] == list(qQ["ids"])
keep = {r["cid"]: r["keep"] == "1" for r in read(f"{V3}/corpus_keep.csv")}
old_pairs = read(f"{OLD}/pairs.csv")
older_pairs = read(f"{OLDER}/pairs.csv")
old_id = {(p["query_id"], p["cand_id"]): p["pair_id"] for p in older_pairs}
old_id.update({(p["query_id"], p["cand_id"]): p["pair_id"] for p in old_pairs})
old_by_block = collections.defaultdict(list)
for p in old_pairs:
    old_by_block[(p["query_id"], p["culture"])].append(p)
next_id = max(int(p["pair_id"][1:]) for p in old_pairs + older_pairs) + 1
in_v3 = {(p["query_id"], p["cand_id"]) for p in old_pairs}

pairs, chosen, stats = [], {}, {}
for cc in CULTURES:
    items = [json.loads(l) for l in open(f"{P}/corpus/corpus_{cc}.jsonl", encoding="utf-8")]
    cE, cQ = load(f"{P}/emb/egemma/{cc}.npz"), load(f"{P}/emb/qwen2b/{cc}.npz")
    assert list(cE["ids"]) == [it["cid"] for it in items] == list(cQ["ids"])
    ci_of = {it["cid"]: i for i, it in enumerate(items)}
    kmask = np.array([keep[it["cid"]] for it in items])
    kidx = np.where(kmask)[0]
    t_idx = np.where(cE["has_text"])[0]
    assert cE["has_text"][kidx].all()
    tsel = kmask[t_idx]
    s1 = norm(cE["image"]).copy()
    s1[t_idx] = norm(cE["image_text"])
    systems = {"S1": (norm(qE["image_text"]), s1[kidx], kidx),
               "S2": (norm(qE["text"]), norm(cE["text"])[tsel], t_idx[tsel]),
               "S3": (norm(qE["image"]), norm(cE["image"])[kidx], kidx),
               "S4": (norm(qQ["image_text"]), norm(cQ["image_text"])[tsel], t_idx[tsel]),
               "S5": (norm(qQ["text"]), norm(cQ["text"])[tsel], t_idx[tsel])}
    rank = np.full(len(items), -1)
    n_pairs = 0
    for qi, q in enumerate(queries):
        rng = random.Random(f"v4|{q['cid']}|{cc}")
        src, s1_order = {}, None
        for name in ["S1", "S2", "S3", "S4", "S5"]:
            Q, C, idx = systems[name]
            order = idx[np.argsort(-(C @ Q[qi]))]
            if name == "S1":
                s1_order = order
            for r, ci in enumerate(order[:K], 1):
                src.setdefault(int(ci), []).append((name, r))
        top = set(src)
        rank[:] = -1
        rank[s1_order] = np.arange(len(s1_order))
        olds = old_by_block.get((q["cid"], cc), [])
        old_mid = [ci_of[p["cand_id"]] for p in olds if p["kind"] == "mid"]
        old_rand = [ci_of[p["cand_id"]] for p in olds if p["kind"] == "random"]
        # 중간 층
        mid = [ci for ci in old_mid if kmask[ci] and ci not in top and 50 <= rank[ci] < 300][:N_MID]
        band = [int(c) for c in s1_order[50:300] if int(c) not in top and int(c) not in mid]
        mid += rng.sample(band, min(N_MID - len(mid), len(band)))
        for ci in mid:
            src[ci] = [("MID", int(rank[ci]) + 1)]
        # 무작위 층
        rnd = [ci for ci in old_rand if kmask[ci] and ci not in src][:N_RAND]
        if len(rnd) < N_RAND:
            taken = set(src) | set(rnd)
            rest = [int(c) for c in kidx if int(c) not in taken]
            rnd += rng.sample(rest, N_RAND - len(rnd))
        for ci in rnd:
            src[ci] = [("RANDOM", 0)]
        for ci, ss in src.items():
            kind = "random" if ss[0][0] == "RANDOM" else ("mid" if ss[0][0] == "MID" else "top")
            it = items[ci]
            chosen[it["cid"]] = it
            pairs.append({"query_id": q["cid"], "culture": cc, "cand_id": it["cid"], "kind": kind,
                          "systems": ";".join(f"{s}:{r}" for s, r in ss),
                          "n_systems": sum(1 for s, _ in ss if s.startswith("S")),
                          "best_rank": min(r for s, r in ss) if kind == "top" else "",
                          "pair_id": old_id.get((q["cid"], it["cid"]), "")})
            n_pairs += 1
    stats[cc] = {"candidates_total": len(items), "candidates_kept": int(kmask.sum()), "pairs": n_pairs,
                 "pairs_per_query": round(n_pairs / len(queries), 1),
                 "unique_candidates": sum(1 for c in chosen if c.startswith(cc + "_"))}
    print(cc, stats[cc], flush=True)

# 새 쌍 번호: 기존 최대 번호 다음부터, 판정자가 순서를 읽을 수 없도록 무작위 순서로
new = [p for p in pairs if not p["pair_id"]]
random.Random("v4_lang").shuffle(new)
for k, p in enumerate(new, next_id):
    p["pair_id"] = f"P{k:05d}"
for p in pairs:
    p["in_prev"] = int(int(p["pair_id"][1:]) < next_id)
    p["in_v3"] = int((p["query_id"], p["cand_id"]) in in_v3)
assert len({p["pair_id"] for p in pairs}) == len(pairs)
pairs.sort(key=lambda p: (p["query_id"], p["culture"], p["kind"] != "top", p["best_rank"] or 999))

os.makedirs(f"{OUT}/queries")
for cc in CULTURES:
    os.makedirs(f"{OUT}/candidates/{cc}")


def export(it, sub):
    ext = os.path.splitext(it["path"])[1].lower() or ".jpg"
    name = f"{it['cid']}{ext}"
    shutil.copy(it["path"], f"{OUT}/{sub}/{name}")
    return f"{sub}/{name}"


qfile = {q["cid"]: export(q, "queries") for q in queries}
cfile = {cid: export(it, f"candidates/{it['culture']}") for cid, it in chosen.items()}
with open(f"{OUT}/pairs.csv", "w", encoding="utf-8-sig", newline="") as f:
    cols = ["pair_id", "query_id", "query_file", "culture", "cand_id", "cand_file", "kind", "systems", "n_systems",
            "best_rank", "in_prev", "in_v3"]
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    for p in pairs:
        w.writerow({**p, "query_file": qfile[p["query_id"]], "cand_file": cfile[p["cand_id"]]})
with open(f"{OUT}/queries.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(["query_id", "file", "orig_file", "text(OCR+제목)", "text(OCR)", "usage_labels(model)", "intent", "round"])
    for q in sorted(queries, key=lambda q: (q["meta"]["round"], q["cid"])):
        m = q["meta"]
        w.writerow([q["cid"], qfile[q["cid"]], m["orig"], m["text_full"], q["text"], "|".join(m["usage_labels(model)"]),
                    m["intent"], m["round"]])
with open(f"{OUT}/candidates.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(["cand_id", "culture", "file", "dataset", "split", "orig", "text(OCR)", "dataset_meta(json)"])
    for cid, it in sorted(chosen.items()):
        m = dict(it["meta"])
        w.writerow([cid, it["culture"], cfile[cid], m.pop("dataset", ""), m.pop("split", ""), m.pop("orig", ""), it["text"],
                    json.dumps(m, ensure_ascii=False)])

# pooling_v2 에서 판정된(또는 판정될) 쌍 중, 질의와 후보는 남았지만 새 풀에 들지 않은 쌍 → 평가 때 추가 정답으로 쓸 수 있다
qset = {q["cid"] for q in queries}
in_pool = {(p["query_id"], p["cand_id"]) for p in pairs}
seen_extra, extra = set(), []
for p in old_pairs + older_pairs:
    key = (p["query_id"], p["cand_id"])
    if p["query_id"] in qset and keep.get(p["cand_id"], False) and key not in in_pool and key not in seen_extra:
        seen_extra.add(key)
        extra.append(p)
with open(f"{OUT}/extra_judged.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["pair_id", "query_id", "culture", "cand_id", "kind_before"])
    w.writeheader()
    for p in extra:
        w.writerow({"pair_id": p["pair_id"], "query_id": p["query_id"], "culture": p["culture"], "cand_id": p["cand_id"],
                    "kind_before": p["kind"]})

kinds = collections.Counter((p["kind"], p["in_prev"]) for p in pairs)
stats["total"] = {"queries": len(queries), "pairs": len(pairs), "unique_candidates": len(chosen), "K": K, "mid": N_MID,
                  "random": N_RAND, "pairs_from_before": sum(p["in_prev"] for p in pairs),
                  "pairs_in_v3": sum(p["in_v3"] for p in pairs), "pairs_new": sum(1 - p["in_prev"] for p in pairs), "new_pair_ids": f"P{next_id:05d}~P{next_id + len(new) - 1:05d}",
                  "by_kind": {f"{k}|{'before' if v else 'new'}": n for (k, v), n in sorted(kinds.items())},
                  "extra_judged_pairs": len(extra)}
json.dump(stats, open(f"{OUT}/pool_stats.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(stats["total"], ensure_ascii=False))
