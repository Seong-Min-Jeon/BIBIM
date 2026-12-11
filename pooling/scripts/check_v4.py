"""pooling_v4_lang 확인 (check_v3.py 와 같고, 번호는 v3·v2 쌍 모두와 맞춰 보고, 후보·질의의 언어 규칙을 다시 본다).
1. 질의 280개 = 의도 28 x 10, 라운드 1~10 x 28
2. 쌍의 후보가 모두 keep (문구 있음, KR GIF 아님)
3. 블록마다 시스템 5개의 상위 5개 자리가 모두 있고, 중간 2개·무작위 2개
4. 무작위로 고른 블록 40개는 임베딩에서 상위 5개를 따로 다시 계산해 풀과 맞춰 본다
5. pooling_v2 에 있던 (질의, 후보)는 같은 pair_id, 새 쌍은 이어지는 번호
6. 판정 파일: 행 수, 라운드 순, 블록이 연속, 눈가림 열만, 파일럿 200개
7. 이미지가 모두 열림
사용: python -I check_v4.py <pooling_v4_lang> <pooling_v3_text> <pooling_v2> <v4 폴더>
"""
import collections
import csv
import json
import os
import random
import re
import sys

import numpy as np
from PIL import Image

NEW, OLD, OLDER, V3 = sys.argv[1:5]
P = "/data/project/smjeon/multimodal/pooling"
csv.field_size_limit(10**9)


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load(path):
    z = np.load(path)
    return {k: z[k] for k in z.files}


def norm(x):
    x = x.astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-6)


pairs, queries, cands = read(f"{NEW}/pairs.csv"), read(f"{NEW}/queries.csv"), read(f"{NEW}/candidates.csv")
keep = {r["cid"]: r for r in read(f"{V3}/corpus_keep.csv")}
ok = True


def check(cond, msg):
    global ok
    print(("OK   " if cond else "FAIL ") + msg)
    ok &= bool(cond)


check(len(queries) == 280 and len({q["query_id"] for q in queries}) == 280, f"queries {len(queries)}")
check(sorted(collections.Counter(q["intent"] for q in queries).values()) == [10] * 28, "28 intents x 10")
check(sorted(collections.Counter(int(q["round"]) for q in queries).items()) == [(r, 28) for r in range(1, 11)], "rounds 1-10 x 28")
check(all(any(ch.isalpha() for ch in q["text(OCR)"]) for q in queries), "every query has OCR text with letters")
check(all(keep[p["cand_id"]]["keep"] == "1" for p in pairs), "every pair candidate is kept (target-language text in image, not KR GIF)")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lang_check import signal  # noqa: E402
qm = {r["cid"]: r for r in csv.DictReader(open(f"{V3}/query_manual.csv", encoding="utf-8"))}
check(all(signal("EN", q["text(OCR)"]) or qm.get(q["query_id"], {}).get("decision") == "keep" for q in queries),
      "every query has English OCR text or a manual keep")

blocks = collections.defaultdict(list)
for p in pairs:
    blocks[(p["query_id"], p["culture"])].append(p)
check(len(blocks) == 280 * 6, f"blocks {len(blocks)}")
bad = 0
for key, ps in blocks.items():
    slots = collections.Counter()
    for p in ps:
        if p["kind"] == "top":
            for s, r in re.findall(r"(S\d):(\d+)", p["systems"]):
                slots[(s, int(r))] += 1
    full = all(slots[(s, r)] == 1 for s in ["S1", "S2", "S3", "S4", "S5"] for r in range(1, 6)) and len(slots) == 25
    kinds = collections.Counter(p["kind"] for p in ps)
    bad += not (full and kinds["mid"] == 2 and kinds["random"] == 2)
check(bad == 0, f"every block has 25 top-5 slots, 2 mid, 2 random (bad blocks {bad})")

# 4. 독립 재계산
qj = [json.loads(l) for l in open(f"{V3}/qcorpus/queries.jsonl", encoding="utf-8")]
qE, qQ = load(f"{V3}/qemb/egemma/EN.npz"), load(f"{V3}/qemb/qwen2b/EN.npz")
qi_of = {c: i for i, c in enumerate(qE["ids"])}
rng = random.Random(7)
sample = rng.sample(sorted(blocks), 40)
mism = 0
emb = {}
for qid, cc in sample:
    if cc not in emb:
        items = [json.loads(l)["cid"] for l in open(f"{P}/corpus/corpus_{cc}.jsonl", encoding="utf-8")]
        cE, cQ = load(f"{P}/emb/egemma/{cc}.npz"), load(f"{P}/emb/qwen2b/{cc}.npz")
        tpos = {i: k for k, i in enumerate(np.where(cE["has_text"])[0])}
        kept = [i for i, c in enumerate(items) if keep[c]["keep"] == "1"]
        emb[cc] = (items, cE, cQ, tpos, kept)
    items, cE, cQ, tpos, kept = emb[cc]
    qi = qi_of[qid]
    want = {}
    spec = {"S1": (qE["image_text"], cE["image_text"], True), "S2": (qE["text"], cE["text"], True),
            "S3": (qE["image"], cE["image"], False), "S4": (qQ["image_text"], cQ["image_text"], True),
            "S5": (qQ["text"], cQ["text"], True)}
    for s, (Q, C, by_text) in spec.items():
        rows = np.array([tpos[i] for i in kept]) if by_text else np.array(kept)
        sims = norm(C[rows]) @ norm(Q[qi:qi + 1])[0]
        top = [kept[j] for j in np.argsort(-sims)[:5]]
        want[s] = [items[i] for i in top]
    got = collections.defaultdict(dict)
    for p in blocks[(qid, cc)]:
        for s, r in re.findall(r"(S\d):(\d+)", p["systems"]):
            got[s][int(r)] = p["cand_id"]
    for s in spec:
        mism += [got[s].get(r) for r in range(1, 6)] != want[s]
check(mism == 0, f"independent top-5 recomputation on 40 blocks x 5 systems (mismatches {mism})")

# 5. 번호
old = read(f"{OLD}/pairs.csv") + read(f"{OLDER}/pairs.csv")
old_id = {(p["query_id"], p["cand_id"]): p["pair_id"] for p in old}
next_id = max(int(p["pair_id"][1:]) for p in old) + 1
same = all(p["pair_id"] == old_id[(p["query_id"], p["cand_id"])] for p in pairs if (p["query_id"], p["cand_id"]) in old_id)
new_ids = sorted(int(p["pair_id"][1:]) for p in pairs if (p["query_id"], p["cand_id"]) not in old_id)
check(same, "pairs already in pooling_v3_text or pooling_v2 keep their pair_id")
check(new_ids == list(range(next_id, next_id + len(new_ids))), f"new pair ids continuous P{next_id:05d}~ ({len(new_ids)})")
check(len({p["pair_id"] for p in pairs}) == len(pairs), "pair_id unique")
qset = {q["query_id"] for q in queries}
surv = [p for p in {(p["query_id"], p["cand_id"]): p for p in old}.values() if p["query_id"] in qset and keep[p["cand_id"]]["keep"] == "1"]
inpool = {(p["query_id"], p["cand_id"]) for p in pairs}
print("     earlier pairs (v2+v3) with surviving query and candidate:", len(surv), "| in new pool:",
      sum((p["query_id"], p["cand_id"]) in inpool for p in surv), dict(collections.Counter(
          (p["kind"], (p["query_id"], p["cand_id"]) in inpool) for p in surv)))
print("     new pool pairs by (kind, in_prev):", dict(sorted(collections.Counter((p["kind"], p["in_prev"]) for p in pairs).items())))

# 6. 판정 파일
blind = read(f"{NEW}/judge/pairs_blind.csv")
qround = {q["query_id"]: int(q["round"]) for q in queries}
check(len(blind) == len(pairs) and {b["pair_id"] for b in blind} == {p["pair_id"] for p in pairs}, f"pairs_blind rows {len(blind)}")
check([qround[b["query_id"]] for b in blind] == sorted(qround[b["query_id"]] for b in blind), "pairs_blind sorted by round")
seen, prev, contiguous = set(), None, True
for b in blind:
    key = (b["query_id"], b["culture"])
    if key != prev:
        contiguous &= key not in seen
        seen.add(key)
        prev = key
check(contiguous, "blocks are contiguous in pairs_blind")
check(list(blind[0].keys()) == ["pair_id", "query_id", "query_file", "query_text", "culture", "cand_id", "cand_file", "cand_text"],
      "pairs_blind has only blind columns")
qfull = {q["query_id"]: q["text(OCR+제목)"] for q in queries}
check(all(b["query_text"] == qfull[b["query_id"]] for b in blind), "judges see the original query text (OCR + post title)")
pilot = [l.strip() for l in open(f"{NEW}/judge/pilot_pair_ids.txt", encoding="utf-8") if l.strip()]
check(len(pilot) == 200 and set(pilot) <= {p["pair_id"] for p in pairs}, "pilot 200")
r8 = sum(1 for b in blind if qround[b["query_id"]] <= 8)
print(f"     rows in rounds 1-8 (28x8): {r8}")

# 7. 이미지
files = sorted({p["query_file"] for p in pairs} | {p["cand_file"] for p in pairs})
unread = 0
anim = 0
for f in files:
    try:
        with Image.open(os.path.join(NEW, f)) as im:
            im.load()
            anim += f.startswith("candidates/KR/") and im.format == "GIF"
    except Exception:
        unread += 1
check(unread == 0 and anim == 0, f"images {len(files)}: unreadable {unread}, KR GIF {anim}")
print("ALL OK" if ok else "SOME CHECKS FAILED")
