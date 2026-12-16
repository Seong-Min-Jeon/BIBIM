"""Write the benchmark's baseline runs (the results table of the paper) in TREC run format.

Scores are computed exactly as bench_check/scripts/eval_bench.py computes them: cosine similarity of the stored
embeddings (<BENCH_ROOT>/emb/<system>.npz, which includes the caption embeddings of MemeMatch Global written by
bench_check/scripts/memematch_caption.py), BM25 over the in-image texts (IDF from the block), and an all-zero
"random" run whose order is the fixed per-block shuffle. eval/evaluate.py applies the same tie-breaking, so
evaluating these runs reproduces bench_check/results_rerun/report.json.

Usage (all six cultures; <BENCH_ROOT>/emb holds the merged embeddings written by release_tools/merge_emb.py):
  BENCH_ROOT=<meme_bench/six> POOL_DIR=<pooling_v4_lang> python -I release_tools/export_runs.py <out_dir> [system ...]
"""
import collections
import gzip
import math
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bench_check", "scripts"))
from bench_common import B, CULT, _seed, load_pool, text300  # noqa: E402

TOK = re.compile(r"\w+", re.UNICODE)


def toks(t):
    return TOK.findall(t.lower())


def bm25_fn(queries, ctext, k1=1.2, b=0.75):
    """Same as eval_bench.bm25_fn."""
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


def emb_fn(name, queries):
    """Same as eval_bench.emb_fn."""
    z = np.load(f"{B}/emb/{name}.npz")
    assert list(z["qids"]) == [q["id"] for q in queries]
    col = {c: i for i, c in enumerate(z["cids"])}
    Q, C = z["q"].astype(np.float32), z["c"].astype(np.float32)
    return lambda qi, qid, pc: C[[col[c] for c in pc]] @ Q[qi]


def random_fn(qi, qid, pc):
    return np.zeros(len(pc))


def main():
    out = sys.argv[1]
    queries, cands, block = load_pool()
    ctext = {c["id"]: text300(c["text"]) for c in cands}
    names = sys.argv[2:] or (["random", "bm25"] + sorted(f[:-4] for f in os.listdir(f"{B}/emb") if f.endswith(".npz")))
    os.makedirs(out, exist_ok=True)
    for name in names:
        fn = random_fn if name == "random" else bm25_fn(queries, ctext) if name == "bm25" else emb_fn(name, queries)
        lines = []
        for qi, q in enumerate(queries):
            for cc in CULT:
                # the same call order as bench_common.pool_eval: judged candidates, sorted, then a fixed per-block shuffle
                pc = sorted(block[(q["id"], cc)])
                np.random.default_rng(_seed(q["id"], cc)).shuffle(pc)
                sc = np.asarray(fn(qi, q["id"], pc), dtype=np.float64)
                for rank, k in enumerate(np.argsort(-sc, kind="stable"), 1):
                    lines.append(f"{q['id']}:{cc} Q0 {pc[k]} {rank} {float(sc[k])!r} {name}\n")
        # mtime=0 and no file name in the gzip header keep the files byte-identical across exports
        with open(f"{out}/{name}.run.gz", "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
            gz.write("".join(lines).encode("utf-8"))
        print(f"{name}: {len(lines):,} lines", flush=True)


if __name__ == "__main__":
    main()
