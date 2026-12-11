# Changelog

Each release of the collection gets a version number and an entry here. Earlier versions remain available.
Changes to labels, pools or the evaluation protocol change the scores of a system, so cite the version you used.

## v1.0 (December 2026)

First release.

- Collection: 280 queries, corpora of six cultures (87,555 memes kept of 93,116), 43,030 judged pairs in 1,680
  blocks, labels and rationales from two LLM judges, human labels for 100 English–Korean pairs, and all filtering
  decisions.
- Evaluation script (`eval/evaluate.py`): nDCG@5 on re-ranked pools, with options to evaluate a subset of queries
  and a strict variant in which only labels ≥ 2 count.
- Runs: 21 embedding configurations, BM25 and random (from the verification re-run of the benchmark), the
  MemeMatch Global baseline, and 12 LLM re-ranker runs on a 56-query subset.
- Agreement analysis (`agreement/agreement.py`): agreement between the judges and with the annotators, including
  the Alternative Annotator Test; it runs on the released files.
- Documents: judging guideline and harness, expectations written before the benchmark (H1–H5) and before the LLM
  re-ranker runs, datasheet, licenses.
