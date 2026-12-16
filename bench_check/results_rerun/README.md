# Re-run behind the released runs

Aggregate results of the benchmark re-run from which [`runs/`](../../runs/) was exported, in the same format as
the original run in [`../results/`](../results/), the one reported in the paper (`report.md` and
`culture_tables.md` are in Korean, like the other internal notes).

- Same scripts ([`../scripts/`](../scripts/)), settings and main package versions as the original run, on the
  same machine (one 8 GB GPU). It was done in two passes with identical environments
  ([`../requirements-bench.txt`](../requirements-bench.txt), [`../requirements-gme.txt`](../requirements-gme.txt)):
  the five cultures other than Russia (December 5–6, 2026) and the Russian candidates (December 7–8). Every system
  produced identical query vectors in both passes, and
  [`release_tools/merge_emb.py`](../../release_tools/merge_emb.py) merged the candidate vectors.
- Compared with the original run: at most 0.0007 difference in the overall means and 0.0023 in the per-culture
  means; the 16 controlled comparisons (H1–H4) get the same verdicts under both judges, and so do H5a and H5b.
  Kendall's τ between the judges' system rankings is 0.867 (original: 0.850), and the H5a correlation under Opus
  is −0.21 (original: −0.07) because mE5 and Qwen3-Embedding-8B, both at 0.467, swap places.
- `python eval/evaluate.py runs/*.run.gz` reproduces `report.json` exactly. The MemeMatch Global run, added to
  `runs/` later, is not part of this report.
