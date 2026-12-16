"""Write the LLM re-ranker runs (runs/llm/) in TREC run format.

Each LLM re-ranker labeled every pair of a block with the judging kit (judge/tools/jt.py), so its output is one
record per pair with a 0-3 label. The label is the ranking score. A pair the model refused to label gets -1 and is
therefore ranked below every labeled pair. Ranks follow the tie-breaking of eval/evaluate.py.

Input: the folder of the experiment, with one sub-folder per run:
    <llm_root>/<run>/pooling_v4_lang/judge/pairs_blind.csv
    <llm_root>/<run>/pooling_v4_lang/labels/<run>/parts/*.jsonl      (the last record of a pair wins)

Usage:
    python -I release_tools/export_llm_runs.py <llm_root> runs/llm
Writes <out>/<run>.run.gz for every finished run and <out>/queries.txt (the queries all runs cover).
"""
import collections
import csv
import glob
import gzip
import importlib.util
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("evaluate", os.path.join(ROOT, "eval", "evaluate.py"))
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


def load_labels(base, run):
    """pair_id -> label, or None if the model refused the pair."""
    recs = {}
    for path in sorted(glob.glob(os.path.join(base, run, "pooling_v4_lang", "labels", run, "parts", "*.jsonl"))):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                recs[d["pair_id"]] = d.get("score") if d.get("status") == "ok" else None
    return recs


def main():
    base, out = sys.argv[1], sys.argv[2]
    runs = sorted(d for d in os.listdir(base)
                  if os.path.isdir(os.path.join(base, d, "pooling_v4_lang", "labels", d)))
    with open(os.path.join(base, runs[0], "pooling_v4_lang", "judge", "pairs_blind.csv"),
              encoding="utf-8-sig", newline="") as f:
        pairs = list(csv.DictReader(f))
    block_pairs = collections.OrderedDict()
    for r in pairs:
        block_pairs.setdefault((r["query_id"], r["culture"]), []).append(r)
    qrels = ev.read_qrels(os.path.join(ROOT, "data", "qrels", "opus.qrels"))

    labels = {run: load_labels(base, run) for run in runs}
    finished = {run: {b for b, rows in block_pairs.items() if all(r["pair_id"] in labels[run] for r in rows)}
                for run in runs}
    common = set.intersection(*finished.values())
    queries = sorted(q for q in {q for q, _ in common} if all((q, cc) in common for cc in ev.CULTURES))
    blocks = [(q, cc) for q in queries for cc in ev.CULTURES]
    os.makedirs(out, exist_ok=True)
    for run in runs:
        lines, refused = [], 0
        for q, cc in blocks:
            rows = block_pairs[(q, cc)]
            assert {r["cand_id"] for r in rows} == set(qrels[(q, cc)]), (run, q, cc)
            score = {}
            for r in rows:
                v = labels[run][r["pair_id"]]
                refused += v is None
                score[r["cand_id"]] = -1 if v is None else int(v)
            for rank, cand in enumerate(ev.ranked_judged(q, cc, qrels[(q, cc)], score), 1):
                lines.append(f"{q}:{cc} Q0 {cand} {rank} {score[cand]} {run}\n")
        # mtime=0 and no file name in the gzip header keep the files byte-identical across exports
        with open(os.path.join(out, run + ".run.gz"), "wb") as raw, \
                gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
            gz.write("".join(lines).encode("utf-8"))
        print(f"{run}: {len(blocks)} blocks, {len(lines):,} lines, {refused} refused", flush=True)
    with open(os.path.join(out, "queries.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write("".join(q + "\n" for q in queries))
    print(f"queries.txt: {len(queries)} queries")


if __name__ == "__main__":
    main()
