"""벤치마크 점검 공통 부분: 풀 데이터 읽기, 이미지 전처리, 풀 안 재순위 nDCG@5.
서버 server_140 의 /data/project/smjeon/meme_bench 에서 쓴다 (data/pooling_v4_lang, data/labels.csv).
"""
import collections
import csv
import hashlib
import os

import numpy as np
from PIL import Image

B = os.environ.get("BENCH_ROOT", "/data/project/smjeon/meme_bench")
D = os.environ.get("POOL_DIR", f"{B}/data/pooling_v4_lang")
# 평가할 문화권. 환경 변수 BENCH_CULTURES(쉼표 목록)로 일부만 고를 수 있다. 예: BENCH_CULTURES=KR,IN,EG,ID,RO (러시아 제외)
CULT = os.environ.get("BENCH_CULTURES", "KR,IN,EG,ID,RO,RU").split(",")
TASK = "Given a meme, retrieve memes that convey the same message and intent."
DISC = 1 / np.log2(np.arange(2, 7))
csv.field_size_limit(10**9)


def rd(p):
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_pool():
    """질의·후보 목록과 블록(질의, 문화권) -> {후보: (gpt, opus)}."""
    lab = {r["pair_id"]: (int(r["gpt"]), int(r["opus"])) for r in rd(f"{B}/data/labels.csv")}
    pairs = [r for r in rd(f"{D}/pairs.csv") if r["culture"] in CULT]
    queries = [{"id": r["query_id"], "path": f"{D}/{r['file']}", "text": r["text(OCR)"]}
               for r in rd(f"{D}/queries.csv")]
    cands = [{"id": r["cand_id"], "culture": r["culture"], "path": f"{D}/{r['file']}", "text": r["text(OCR)"]}
             for r in rd(f"{D}/candidates.csv") if r["culture"] in CULT]
    block = collections.defaultdict(dict)
    for p in pairs:
        block[(p["query_id"], p["culture"])][p["cand_id"]] = lab[p["pair_id"]]
    qids = sorted({q["id"] for q in queries})
    queries = sorted(queries, key=lambda q: q["id"])
    assert [q["id"] for q in queries] == qids and len(qids) == 280
    assert len(block) == 280 * len(CULT)
    return queries, cands, block


def load_image(path):
    """기존 임베딩과 같은 전처리: 첫 프레임, RGB, 긴 변 560px 이하. 열리지 않으면 흰색 64x64."""
    try:
        with Image.open(path) as im:
            im.seek(0)
            im = im.convert("RGB")
            im.thumbnail((560, 560))
            return im.copy()
    except Exception:
        return Image.new("RGB", (64, 64), "white")


def text300(t):
    return (t or "")[:300]


def ndcg5(order, blk, j):
    ideal = sorted((v[j] for v in blk.values()), reverse=True)[:5]
    idcg = float((np.array(ideal + [0] * (5 - len(ideal))) * DISC).sum())
    rel = np.array([blk[c][j] for c in order[:5]] + [0] * (5 - len(order[:5])))
    return float(rel @ DISC / idcg) if idcg > 0 else 0.0


def _seed(qid, cc):
    return int(hashlib.md5(f"{qid}|{cc}".encode()).hexdigest()[:8], 16)


def pool_eval(score_fn, queries, block):
    """score_fn(qi, query_id, cand_ids) -> 점수 배열. 반환: {'gpt': (280, 문화권 수), 'opus': (280, 문화권 수)} 블록별 nDCG@5."""
    out = {jn: np.zeros((len(queries), len(CULT))) for jn in ("gpt", "opus")}
    for qi, q in enumerate(queries):
        for ci, cc in enumerate(CULT):
            blk = block[(q["id"], cc)]
            # pairs.csv 는 원래 시스템 순위대로 정렬돼 있으므로, 동점(예: BM25 0점)이 그 순서를 따라가지 않게 블록마다 고정된 무작위 순서로 섞는다
            pc = sorted(blk)
            np.random.default_rng(_seed(q["id"], cc)).shuffle(pc)
            sc = np.asarray(score_fn(qi, q["id"], pc), dtype=np.float64)
            order = [pc[k] for k in np.argsort(-sc, kind="stable")]
            for j, jn in enumerate(("gpt", "opus")):
                out[jn][qi, ci] = ndcg5(order, blk, j)
    return out


def norm(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-12)
