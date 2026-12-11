#!/usr/bin/env python3
"""Score the LLM re-ranker runs next to the embedding baselines and evaluate the pre-specified expectations.

Release version of the script that wrote results/summary.md. The original read the labels from the run folders;
this one reads the TREC runs in runs/llm/ (label as score, -1 for a pair the model refused). It reproduces every
number of results/summary.md. The lines of that file that come from the run logs (the model field of the records
and how many images each session opened) cannot be reproduced from the runs.

The protocol is that of eval/evaluate.py (fixed per-block tie order, linear gains, nDCG@5), on the 56 queries
listed in runs/llm/queries.txt. Expectations and decision rules: llm_rerank/expectations.md (Korean original),
docs/llm_expectations_en.md (English translation).

Usage:
    python llm_rerank/score_llm.py            # print the tables
    python llm_rerank/score_llm.py --check    # also compare with results/summary.json
Requires numpy and scipy.
"""
import argparse
import glob
import importlib.util
import json
import os

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
spec = importlib.util.spec_from_file_location("evaluate", os.path.join(ROOT, "eval", "evaluate.py"))
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

CULTURES = ev.CULTURES
K = 5
N_BOOT = 2000
MAIN_RUNS = ["qwen3vl_8b_it_q4", "gme_7b_it_q4", "gme_2b_it", "gemma_it", "qwen3vl_2b_it", "siglip2",
             "qwen3emb_8b_q4", "me5_instruct", "gemma_t", "clip_l14", "bge_m3", "gemma_i", "qwen3vl_2b_t",
             "qwen3emb_4b_q4", "qwen3emb_0.6b", "bm25", "random"]

# Written down in expectations.md before the runs: Artificial Analysis Intelligence Index v5.
INDEX_CONFIG = {"gpt6lunalow": 10, "gpt6lunamed": 18, "haiku55low": 19, "gpt6lunahigh": 21, "haiku55med": 25,
                "haiku55high": 30, "sonnet55med": 30, "gpt61terramed": 38}          # per model and effort
INDEX_MODEL = {"haiku45med": 7, "gpt56lunamed": 24, "gpt6lunamed": 28, "gpt56terramed": 32, "haiku55med": 37,
               "gpt61terramed": 51, "sonnet55med": 55}                               # best setting of the model
EXPECT = [  # (family, expected better, expected worse)
    ("E1 effort", "haiku55high", "haiku55med"), ("E1 effort", "haiku55med", "haiku55low"),
    ("E1 effort", "haiku55high", "haiku55low"), ("E1 effort", "gpt6lunahigh", "gpt6lunamed"),
    ("E1 effort", "gpt6lunamed", "gpt6lunalow"), ("E1 effort", "gpt6lunahigh", "gpt6lunalow"),
    ("E2 tier", "sonnet55med", "haiku55med"), ("E2 tier", "gpt61terramed", "gpt6lunamed"),
    ("E5 generation", "haiku55med", "haiku45med"), ("E5 generation", "sonnet55med", "sonnet46med"),
    ("E5 generation", "gpt6lunamed", "gpt56lunamed"), ("E5 generation", "gpt61terramed", "gpt56terramed"),
]


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def kappa_w(a, b):
    """Quadratic-weighted kappa for labels 0-3."""
    o = np.zeros((4, 4))
    for x, y in zip(a, b):
        o[x, y] += 1
    w = np.array([[(i - j) ** 2 for j in range(4)] for i in range(4)]) / 9.0
    e = np.outer(o.sum(1), o.sum(0)) / o.sum()
    return float(1 - (w * o).sum() / (w * e).sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="compare the scores with results/summary.json")
    a = ap.parse_args()

    qrels = {j: ev.read_qrels(os.path.join(ROOT, "data", "qrels", f"{j}.qrels")) for j in ("opus", "gpt")}
    cand_culture = {c: cc for (_, cc), lab in qrels["opus"].items() for c in lab}
    with open(os.path.join(ROOT, "runs", "llm", "queries.txt"), encoding="utf-8") as f:
        queries = sorted(line.strip() for line in f if line.strip())
    blocks = [(q, cc) for q in queries for cc in CULTURES]

    systems, llm = {}, []
    for path in sorted(glob.glob(os.path.join(ROOT, "runs", "llm", "*.run.gz"))):
        name = ev.run_name(path)
        systems[name] = ev.read_run(path, cand_culture)[0]
        llm.append(name)
    for name in MAIN_RUNS:
        systems[name] = ev.read_run(os.path.join(ROOT, "runs", name + ".run.gz"), cand_culture)[0]
    # the other judge used as a ranker: a reference point for how far two frontier LLM judges agree
    refs = {"opus": ("[GPT judge labels as ranker]", {b: dict(qrels["gpt"][b]) for b in blocks}),
            "gpt": ("[Opus judge labels as ranker]", {b: dict(qrels["opus"][b]) for b in blocks})}

    print(f"# LLM re-rankers vs embedding baselines\n\nnDCG@{K} of re-ranking the judged pools on {len(blocks)} blocks "
          f"({len(queries)} queries x 6 cultures). 95% CI: {N_BOOT} bootstrap resamples of the queries.\n")
    disc = 1 / np.log2(np.arange(2, K + 2))
    rng = np.random.default_rng(0)
    boots = [rng.integers(len(queries), size=len(queries)) for _ in range(N_BOOT)]
    out, qmeans = {}, {"opus": {}, "gpt": {}}
    for j in ("opus", "gpt"):
        cur = dict(systems)
        cur[refs[j][0]] = refs[j][1]
        rows = []
        for name, run in cur.items():
            X = np.zeros((len(queries), len(CULTURES)))
            for qi, q in enumerate(queries):
                for ci, cc in enumerate(CULTURES):
                    lab = qrels[j][(q, cc)]
                    v = ev.ndcg(ev.ranked_judged(q, cc, lab, run.get((q, cc), {})), lab, disc, 1)
                    X[qi, ci] = v if v is not None else 0.0
            qm = X.mean(1)
            qmeans[j][name] = qm
            bs = [qm[b].mean() for b in boots]
            rows.append((name, float(X.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)),
                         [float(X[:, i].mean()) for i in range(len(CULTURES))]))
            out.setdefault(name, {})[j] = {"mean": rows[-1][1], "ci": [rows[-1][2], rows[-1][3]],
                                           "culture": dict(zip(CULTURES, rows[-1][4]))}
        rows.sort(key=lambda r: -r[1])
        print(f"## Judge: {j}{' (primary)' if j == 'opus' else ''}\n")
        print("| System | nDCG@5 | 95% CI | " + " | ".join(CULTURES) + " |\n|---|---:|---|" + "---:|" * len(CULTURES))
        for name, m, lo, hi, cult in rows:
            print(f"| {name}{' (LLM)' if name in llm else ''} | {m:.3f} | [{lo:.3f}, {hi:.3f}] | "
                  + " | ".join(f"{c:.3f}" for c in cult) + " |")
        print()
    print("LLM rows use the model's 0-3 labels as scores; ties are broken by the evaluator's fixed per-block order.\n"
          "Rows in brackets rank by the other judge's labels and are reference points, not systems.\n")

    print("## Agreement of the LLM labels with the judges\n")
    print("| Run | Refused pairs | Mean label | Exact (Opus) | Weighted kappa (Opus) | Exact (GPT) | Weighted kappa (GPT) |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for name in llm:
        cells, labels = [], []
        for j in ("opus", "gpt"):
            x, y = [], []
            for b in blocks:
                for cand, s in systems[name][b].items():
                    if s >= 0:
                        x.append(int(s))
                        y.append(qrels[j][b][cand])
            labels = x
            cells += [f"{np.mean(np.array(x) == np.array(y)):.3f}", f"{kappa_w(x, y):.3f}"]
        refused = sum(s < 0 for b in blocks for s in systems[name][b].values())
        print(f"| {name} | {refused} | {np.mean(labels):.3f} | " + " | ".join(cells) + " |")

    print(f"\n## Expectations fixed in advance\n\nPaired t-tests on per-query means ({len(queries)} queries), "
          "Holm correction within each family, alpha 0.05.\n")
    for j in ("opus", "gpt"):
        qm = qmeans[j]
        print(f"### Judge: {j}{' (primary)' if j == 'opus' else ''}\n")
        print("| Family | Expected better | Expected worse | Difference | Holm p | Outcome |\n|---|---|---|---:|---:|---|")
        for fam in dict.fromkeys(e[0] for e in EXPECT):
            cmp_ = [(a_, b_) for f_, a_, b_ in EXPECT if f_ == fam]
            ps = [ev.ttest_rel(qm[a_], qm[b_])[0] for a_, b_ in cmp_]
            for (a_, b_), padj in zip(cmp_, holm(ps)):
                diff = float(qm[a_].mean() - qm[b_].mean())
                res = "not distinguished" if padj >= 0.05 else ("as expected" if diff > 0 else "reversed")
                print(f"| {fam} | {a_} | {b_} | {diff:+.3f} | {padj:.3f} | {res} |")
        print()
        for label, index in (("E3 index per model and effort (Sonnet 5.5 medium = 30)", INDEX_CONFIG),
                             ("E3 index per model and effort (Sonnet 5.5 medium = 31)", dict(INDEX_CONFIG, sonnet55med=31)),
                             ("E3b index of each model's best setting, medium-effort runs", INDEX_MODEL)):
            x, y = list(index.values()), [float(qm[n].mean()) for n in index]
            print(f"- {label}: Spearman {stats.spearmanr(x, y).statistic:+.3f}, "
                  f"Kendall tau {stats.kendalltau(x, y).statistic:+.3f} over {len(index)} systems")
        ref = refs[j][0]
        below = [n for n in llm if qm[n].mean() < qm[ref].mean()]
        msg = f"- E4 reference {ref} = {qm[ref].mean():.3f}; LLM systems below it: {len(below)} of {len(llm)}"
        if len(below) < len(llm):
            msg += " (not below: " + ", ".join(n for n in llm if n not in below) + ")"
        print(msg + "\n")

    if a.check:
        with open(os.path.join(HERE, "results", "summary.json"), encoding="utf-8") as f:
            ref_sys = json.load(f)["systems"]
        worst = 0.0
        for name, by_judge in ref_sys.items():
            for j, e in by_judge.items():
                mine = out[name][j]
                worst = max([worst, abs(mine["mean"] - e["mean"]), abs(mine["ci"][0] - e["ci"][0]),
                             abs(mine["ci"][1] - e["ci"][1])] + [abs(mine["culture"][c] - e["culture"][c]) for c in CULTURES])
        print(f"check: {len(ref_sys)} systems of results/summary.json compared, largest absolute difference {worst:.2e}")


if __name__ == "__main__":
    main()
