#!/usr/bin/env python3
"""Evaluate retrieval runs on the collection by re-ranking the judged pools (condensed lists).

For every (query, culture) block, the judged candidates are put in a fixed pseudo-random order seeded by
the block and then sorted by the run's score with a stable sort. Ties, and judged candidates that are
missing from the run (placed last), are therefore broken the same way for every run. Unjudged candidates
in a run are ignored. nDCG@k uses linear gains equal to the labels (0-3) and the ideal ranking of all
judged candidates of the block; a block without any positive label scores 0 (or is skipped with
--skip-empty). Scores are averaged over blocks; 95% confidence intervals come from 2,000 bootstrap
resamples of the queries, and --compare runs paired t-tests on per-query means over the cultures.
With the defaults this is the protocol of the paper (nDCG@5, primary judge "opus").

Run format: TREC, one line per scored candidate:
    <query_id>:<culture> Q0 <cand_id> <rank> <score> <tag>
The topic may also be just <query_id>; the culture is then taken from the candidate. Files may be gzipped.

Examples:
    python eval/evaluate.py runs/qwen3vl_8b_it_q4.run.gz
    python eval/evaluate.py my.run --compare runs/qwen3vl_8b_it_q4.run.gz
    python eval/evaluate.py runs/*.run.gz --judge opus
    python eval/evaluate.py my.run --min-label 2 --skip-empty      # only labels >= 2 count
    python eval/evaluate.py my.run --per-query my_perquery.csv --json my_summary.json
    python eval/evaluate.py runs/llm/*.run.gz --queries runs/llm/queries.txt   # a subset of the queries

Requires numpy; scipy is used for the t-test if available (otherwise a normal approximation).
"""
import argparse
import collections
import csv
import gzip
import hashlib
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CULTURES = ["KR", "IN", "EG", "ID", "RO", "RU"]
JUDGES = ["opus", "gpt"]  # opus is the primary judge
N_BOOT = 2000


def opener(path):
    return gzip.open(path, "rt", encoding="utf-8") if path.endswith(".gz") else open(path, encoding="utf-8")


def read_qrels(path):
    """-> {(query_id, culture): {cand_id: label}}"""
    blocks = collections.defaultdict(dict)
    with opener(path) as f:
        for line in f:
            if line.strip():
                topic, _, cand, label = line.split()
                qid, cc = topic.rsplit(":", 1)
                blocks[(qid, cc)][cand] = int(label)
    return dict(blocks)


def read_run(path, cand_culture):
    """-> ({(query_id, culture): {cand_id: score}}, counts of skipped lines)"""
    scores = collections.defaultdict(dict)
    skipped = collections.Counter()
    with opener(path) as f:
        for n, line in enumerate(f, 1):
            parts = line.split()
            if not parts or parts[0].startswith("#"):
                continue
            if len(parts) != 6:
                sys.exit(f"{path}:{n}: expected 6 columns: <query_id>:<culture> Q0 <cand_id> <rank> <score> <tag>")
            topic, _, cand, _, score, _ = parts
            if ":" in topic:
                qid, cc = topic.rsplit(":", 1)
            else:
                qid, cc = topic, cand_culture.get(cand, cand.split("_", 1)[0])
            block = scores[(qid, cc)]
            if cand in block:
                sys.exit(f"{path}:{n}: candidate {cand} appears twice for topic {qid}:{cc}")
            block[cand] = float(score)
    return dict(scores), skipped


def block_seed(qid, cc):
    return int(hashlib.md5(f"{qid}|{cc}".encode()).hexdigest()[:8], 16)


def ranked_judged(qid, cc, judged, run_block):
    """Judged candidates of a block in the order induced by the run (see the module docstring)."""
    pc = sorted(judged)
    np.random.default_rng(block_seed(qid, cc)).shuffle(pc)
    sc = np.asarray([run_block.get(c, -np.inf) for c in pc], dtype=np.float64)
    return [pc[i] for i in np.argsort(-sc, kind="stable")]


def ndcg(order, labels, disc, min_label):
    k = len(disc)
    gain = {c: (v if v >= min_label else 0) for c, v in labels.items()}
    ideal = sorted(gain.values(), reverse=True)[:k]
    idcg = float((np.array(ideal + [0] * (k - len(ideal))) * disc).sum())
    if idcg <= 0:
        return None
    rel = np.array([gain[c] for c in order[:k]] + [0] * (k - len(order[:k])))
    return float(rel @ disc / idcg)


def ttest_rel(a, b):
    """Two-sided paired t-test p-value."""
    try:
        from scipy import stats
        return float(stats.ttest_rel(a, b).pvalue), "t-test"
    except ImportError:
        d = np.asarray(a) - np.asarray(b)
        t = d.mean() / (d.std(ddof=1) / math.sqrt(len(d)))
        return math.erfc(abs(t) / math.sqrt(2)), "normal approx."


def run_name(path):
    base = os.path.basename(path)
    for ext in (".gz", ".run", ".txt", ".trec"):
        if base.endswith(ext):
            base = base[: -len(ext)]
    return base


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run files (TREC format, plain or .gz)")
    ap.add_argument("--judge", choices=JUDGES + ["both"], default="both")
    ap.add_argument("--qrels-dir", default=os.path.join(ROOT, "data", "qrels"))
    ap.add_argument("--cultures", default=",".join(CULTURES), help="comma-separated subset of " + ",".join(CULTURES))
    ap.add_argument("--queries", help="file with one query id per line: evaluate only these queries "
                                      "(runs/llm/queries.txt for the LLM re-ranker runs)")
    ap.add_argument("--k", type=int, default=5, help="cutoff for nDCG (default 5, the pool depth)")
    ap.add_argument("--min-label", type=int, default=1, help="labels below this count as 0 (default 1: graded labels)")
    ap.add_argument("--skip-empty", action="store_true", help="average only over blocks with at least one label >= --min-label")
    ap.add_argument("--compare", help="baseline run: paired t-test of every run against it")
    ap.add_argument("--per-query", help="write per-block nDCG to this CSV")
    ap.add_argument("--json", help="write the summary to this JSON file")
    a = ap.parse_args()

    cultures = a.cultures.split(",")
    assert set(cultures) <= set(CULTURES), f"unknown culture in {cultures}"
    judges = JUDGES if a.judge == "both" else [a.judge]
    disc = 1 / np.log2(np.arange(2, a.k + 2))
    qrels = {j: read_qrels(os.path.join(a.qrels_dir, f"{j}.qrels")) for j in judges}
    blocks = sorted(next(iter(qrels.values())))
    qids = sorted({q for q, _ in blocks})
    if a.queries:
        with open(a.queries, encoding="utf-8") as f:
            keep = {line.split()[0] for line in f if line.strip() and not line.startswith("#")}
        unknown = sorted(keep - set(qids))
        if unknown:
            sys.exit(f"{a.queries}: {len(unknown)} query ids are not in the collection, e.g. {unknown[0]}")
        qids = [q for q in qids if q in keep]
    cand_culture = {c: cc for (_, cc), lab in next(iter(qrels.values())).items() for c in lab}
    rng = np.random.default_rng(0)
    boots = [rng.integers(len(qids), size=len(qids)) for _ in range(N_BOOT)]

    paths = list(a.runs) + ([a.compare] if a.compare and a.compare not in a.runs else [])
    per_block = {}  # (run, judge) -> array (queries x cultures), NaN for skipped blocks
    notes = {}
    for path in paths:
        name = run_name(path)
        run, _ = read_run(path, cand_culture)
        extra_topics = sum(1 for t in run if t not in qrels[judges[0]])
        missing = ignored = 0
        miss_c, judged_c = collections.Counter(), collections.Counter()
        for j in judges:
            X = np.full((len(qids), len(cultures)), np.nan)
            for qi, q in enumerate(qids):
                for ci, cc in enumerate(cultures):
                    lab = qrels[j][(q, cc)]
                    rb = run.get((q, cc), {})
                    if j == judges[0]:
                        m = sum(c not in rb for c in lab)
                        missing += m
                        miss_c[cc] += m
                        judged_c[cc] += len(lab)
                        ignored += sum(c not in lab for c in rb)
                    v = ndcg(ranked_judged(q, cc, lab, rb), lab, disc, a.min_label)
                    X[qi, ci] = v if v is not None else (np.nan if a.skip_empty else 0.0)
            per_block[(path, j)] = X
        uncovered = [cc for cc in cultures if judged_c[cc] and miss_c[cc] == judged_c[cc]]
        notes[path] = (name, missing, ignored, extra_topics, uncovered)

    summary = {}
    for j in judges:
        n_blocks = int(np.isfinite(per_block[(paths[0], j)]).sum())
        title = f"judge: {j}{' (primary)' if j == 'opus' else ''} | nDCG@{a.k}" + \
                (f", labels >= {a.min_label}" if a.min_label > 1 else "") + f" | {n_blocks:,} blocks"
        print(f"\n{title}")
        print(f"{'run':24s} {'mean':>7s} {'95% CI':>17s} " + " ".join(f"{c:>6s}" for c in cultures)
              + (f" {'diff':>8s} {'p':>8s}" if a.compare else ""))
        for path in a.runs:
            name = notes[path][0]
            X = per_block[(path, j)]
            mean = float(np.nanmean(X))
            if a.skip_empty:
                bs = [np.nanmean(X[b]) for b in boots]
            else:
                qm = X.mean(1)
                bs = [qm[b].mean() for b in boots]
            ci = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
            cult = {c: float(np.nanmean(X[:, i])) for i, c in enumerate(cultures)}
            row = f"{name:24s} {mean:7.4f} [{ci[0]:.4f}, {ci[1]:.4f}] " + " ".join(f"{cult[c]:6.4f}" for c in cultures)
            entry = {"mean": mean, "ci": ci, "culture": cult, "blocks": n_blocks}
            if a.compare and path != a.compare:
                Y = per_block[(a.compare, j)]
                ok = np.isfinite(np.nanmean(X, 1)) & np.isfinite(np.nanmean(Y, 1))
                xq, yq = np.nanmean(X[ok], 1), np.nanmean(Y[ok], 1)
                p, test = ttest_rel(xq, yq)
                row += f" {float((xq - yq).mean()):+8.4f} {p:8.2g}"
                entry["vs_" + run_name(a.compare)] = {"diff": float((xq - yq).mean()), "p": p, "test": test}
            print(row)
            summary.setdefault(name, {})[j] = entry
    if a.compare:
        print(f"\ndiff, p: paired test against {run_name(a.compare)} on per-query means over the cultures (no correction for multiple runs)")
    for path in a.runs:
        name, missing, ignored, extra, uncovered = notes[path]
        if missing or ignored or extra:
            print(f"note: {name}: {missing:,} judged candidates missing from the run (ranked last), "
                  f"{ignored:,} unjudged candidates ignored, {extra:,} topics not in the collection")
        if uncovered:
            print(f"note: {name} has no scores for {', '.join(uncovered)}; those blocks fall back to the fixed shuffle. "
                  f"Leave them out with --cultures.")

    if a.per_query:
        with open(a.per_query, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["run", "judge", "query_id", "culture", f"ndcg@{a.k}"])
            for path in a.runs:
                for j in judges:
                    X = per_block[(path, j)]
                    for qi, q in enumerate(qids):
                        for ci, cc in enumerate(cultures):
                            w.writerow([notes[path][0], j, q, cc, "" if np.isnan(X[qi, ci]) else repr(float(X[qi, ci]))])
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=1)


if __name__ == "__main__":
    main()
