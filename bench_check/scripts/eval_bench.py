"""임베딩된 시스템과 BM25, 무작위를 풀 안 재순위 nDCG@5 로 평가한다.
사용: python -I eval_bench.py [시스템 ...]   (없으면 emb/ 에 있는 것 전부 + bm25 + random)
출력: <B>/results/perquery/<시스템>.npz (gpt, opus: 질의 280 x 문화권 6), 표준 출력에 평균
"""
import collections
import math
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_common import B, CULT, load_pool, pool_eval, text300  # noqa: E402

queries, cands, block = load_pool()
ctext = {c["id"]: text300(c["text"]) for c in cands}
TOK = re.compile(r"\w+", re.UNICODE)


def toks(t):
    return TOK.findall(t.lower())


def bm25_fn(k1=1.2, b=0.75):
    qt = [toks(text300(q["text"])) for q in queries]

    def fn(qi, qid, pc):
        docs = [toks(ctext[c]) for c in pc]
        n = len(docs)
        avg = sum(map(len, docs)) / n or 1.0
        df = collections.Counter(w for d in docs for w in set(d))
        out = []
        for d in docs:
            tf = collections.Counter(d)
            s = 0.0
            for w in qt[qi]:
                if tf[w]:
                    idf = math.log((n - df[w] + 0.5) / (df[w] + 0.5) + 1)
                    s += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(d) / avg))
            out.append(s)
        return out
    return fn


def emb_fn(name):
    z = np.load(f"{B}/emb/{name}.npz")
    assert list(z["qids"]) == [q["id"] for q in queries]
    col = {c: i for i, c in enumerate(z["cids"])}
    Q, C = z["q"].astype(np.float32), z["c"].astype(np.float32)
    return lambda qi, qid, pc: C[[col[c] for c in pc]] @ Q[qi]


def random_fn(qi, qid, pc):
    return np.zeros(len(pc))  # 모두 동점 -> 블록마다 고정된 무작위 순서 그대로


names = sys.argv[1:] or (["random", "bm25"] + sorted(f[:-4] for f in os.listdir(f"{B}/emb") if f.endswith(".npz")))
os.makedirs(f"{B}/results/perquery", exist_ok=True)
for name in names:
    fn = random_fn if name == "random" else bm25_fn() if name == "bm25" else emb_fn(name)
    r = pool_eval(fn, queries, block)
    np.savez(f"{B}/results/perquery/{name}.npz", **r)
    print(f"{name:20s} Opus {r['opus'].mean():.3f}  GPT {r['gpt'].mean():.3f}  | Opus by culture "
          + " ".join(f"{cc} {r['opus'][:, i].mean():.3f}" for i, cc in enumerate(CULT)), flush=True)
