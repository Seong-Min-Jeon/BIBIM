"""Merge the two embedding passes behind the released runs into one embedding set per system.

The baseline runs were embedded in two passes with the same scripts, settings and software versions:
  1. the five cultures other than Russia (run_local.sh with BENCH_CULTURES=KR,IN,EG,ID,RO);
  2. the Russian candidates alone (the same steps with BENCH_CULTURES=RU and a separate BENCH_ROOT).
Both passes embed all 280 queries. This script checks that the two passes produced the same query vectors, keeps
those of the first pass, and appends the Russian candidate vectors after the other candidates. Russian candidates
come last in the pool's candidates.csv, so the merged candidate order is the order of a single six-culture pass.

Usage:
  python -I release_tools/merge_emb.py <first pass emb dir> <Russian pass emb dir> <out emb dir> <POOL_DIR> [system ...]
"""
import csv
import os
import sys

import numpy as np

SYSTEMS = ["bge_m3", "me5_instruct", "qwen3emb_0.6b", "qwen3emb_0.6b_q4", "qwen3emb_4b_q4", "qwen3emb_8b_q4", "clip_l14",
           "siglip2", "gemma_it", "gemma_it_512", "gemma_it_256", "gemma_it_128", "gemma_t", "gemma_i", "qwen3vl_2b_it",
           "qwen3vl_2b_it_q4", "qwen3vl_2b_t", "qwen3vl_8b_it_q4", "gme_2b_it", "gme_2b_it_q4", "gme_7b_it_q4"]


def main():
    first, second, out, pool = sys.argv[1:5]
    names = sys.argv[5:] or SYSTEMS
    csv.field_size_limit(10**9)
    with open(os.path.join(pool, "candidates.csv"), encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    all_ids = [r["cand_id"] for r in rows]
    other = [r["cand_id"] for r in rows if r["culture"] != "RU"]
    ru = [r["cand_id"] for r in rows if r["culture"] == "RU"]
    assert all_ids == other + ru, "Russian candidates are expected to come last in candidates.csv"
    os.makedirs(out, exist_ok=True)
    print(f"{'system':18s} {'dim':>5s} {'min cos(q)':>11s} {'max |dq|':>9s} identical q")
    for n in names:
        a, b = np.load(os.path.join(first, f"{n}.npz")), np.load(os.path.join(second, f"{n}.npz"))
        assert list(a["qids"]) == list(b["qids"]) and len(a["qids"]) == 280, n
        assert list(a["cids"]) == other and list(b["cids"]) == ru, n
        assert a["q"].dtype == b["q"].dtype == a["c"].dtype == b["c"].dtype, n
        qa, qb = a["q"].astype(np.float64), b["q"].astype(np.float64)
        cos = (qa * qb).sum(1) / np.linalg.norm(qa, axis=1) / np.linalg.norm(qb, axis=1)
        print(f"{n:18s} {qa.shape[1]:5d} {cos.min():11.6f} {np.abs(qa - qb).max():9.2e} {np.array_equal(a['q'], b['q'])}")
        assert cos.min() > 0.99, f"{n}: the two passes disagree on the query vectors"
        c = np.concatenate([a["c"], b["c"]])
        assert np.isfinite(c).all()
        np.savez(os.path.join(out, f"{n}.npz"), qids=a["qids"], q=a["q"], cids=np.array(all_ids), c=c)


if __name__ == "__main__":
    main()
