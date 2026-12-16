# BIBIM: a test collection for cross-cultural meme retrieval by message and intent

Given an English meme and a target culture, find memes from that culture that a local user could post in the
same situation to say the same thing. BIBIM (*Bridging Intent Between Internet Memes*) pairs 280 English query
memes with meme corpora from six cultures (Korea, India, Egypt, Indonesia, Romania and Russia) and provides 43,030
graded relevance labels, written rationales, human labels for validation, baseline runs and an evaluation script.

> **Content warning.** Several source datasets were collected to study hateful or toxic memes. The corpus, and
> the rationales that describe it, contain offensive content. The collection is intended for research.

**Images and meme texts are not redistributed.** Two files are exceptions: our automatic OCR of the Russian memes,
whose dataset has no text, and the transcribed text of five query memes in a file of Korean translations prepared
with the human-validation sample (see [`DATA_LICENSE.md`](DATA_LICENSE.md)). The collection lists source-dataset
identifiers; obtain the images from the original distributors under their licenses (see
[Getting the images](#getting-the-images-and-texts)).

## At a glance

- **Queries:** 280 English memes from Reddit (the Reddit part of MemeMatch), ten for each of 28 usage intents.
- **Corpora:** 87,555 memes (93,116 before filtering), screened for in-image text in the culture's language.
- **Judged pool:** 1,680 query–culture blocks with 11–29 candidates each (mean 25.6), 43,030 pairs:
  36,310 from the top-5 of five pooling runs, 3,360 from ranks 51–300 (mid), 3,360 random.
- **Labels:** 0–3 for message-and-intent equivalence, by two LLM judges that viewed both images and wrote a rationale:
  Claude Opus 5.5 (primary) and GPT-6.1 Sol (secondary). Rationales are in Korean.
- **Human validation:** 100 English–Korean pairs, rated independently by two of the authors, both native Korean
  speakers.
- **Benchmark:** 21 configurations of 12 embedding models, BM25 and a random baseline, evaluated against expectations
  written down before any system was run. Added afterwards: the MemeMatch Global baseline, and twelve LLM re-ranker
  runs on a 56-query subset.

| Culture | Source dataset | Corpus (kept / total) | Pairs | Unique candidates | Pairs labeled ≥ 2 (Opus) | Blocks with a pair ≥ 2 |
|---|---|---:|---:|---:|---:|---:|
| KR | KMD | 5,143 / 10,115 | 7,293 | 2,666 | 87 | 52 |
| IN | Memotion 3 | 9,756 / 10,000 | 6,745 | 3,255 | 157 | 100 |
| EG | AHA-Memes (Egyptian subset) | 60,484 / 60,488 | 7,487 | 5,065 | 142 | 71 |
| ID | INDOMEME | 4,874 / 5,023 | 7,139 | 2,667 | 101 | 76 |
| RO | RoMemes v2 | 940 / 983 | 7,020 | 888 | 64 | 46 |
| RU | Toxic Memes Detection Dataset (RUToxicMemes) | 6,358 / 6,507 | 7,346 | 3,043 | 137 | 93 |
| All | | 87,555 / 93,116 | 43,030 | 17,584 | 688 | 438 |

## Quick start

Only Python 3 and numpy are needed (scipy is used for t-tests when installed):

```bash
python eval/evaluate.py runs/qwen3vl_8b_it_q4.run.gz
```

```
judge: opus (primary) | nDCG@5 | 1,680 blocks
run                         mean            95% CI     KR     IN     EG     ID     RO     RU
qwen3vl_8b_it_q4          0.5785 [0.5586, 0.5980] 0.4870 0.6675 0.6017 0.5956 0.4911 0.6283

judge: gpt | nDCG@5 | 1,680 blocks
run                         mean            95% CI     KR     IN     EG     ID     RO     RU
qwen3vl_8b_it_q4          0.7619 [0.7472, 0.7756] 0.7118 0.7998 0.8153 0.7697 0.6968 0.7782
```

The embedding run files come from a re-run of the benchmark, so their scores differ from the original run reported
in the paper by at most 0.0023 (see [Baselines](#baselines)).

To evaluate your own system, score every judged candidate of every block and write a TREC run:

```python
import csv, collections

blocks = collections.defaultdict(list)
for p in csv.DictReader(open("data/pairs.csv", encoding="utf-8")):
    blocks[(p["query_id"], p["culture"])].append(p["cand_id"])

with open("my.run", "w", encoding="utf-8") as f:
    for (query_id, culture), cands in blocks.items():
        scores = my_similarity(query_id, cands)          # your model: one score per candidate
        ranked = sorted(zip(cands, scores), key=lambda x: -x[1])
        for rank, (cand_id, score) in enumerate(ranked, 1):
            f.write(f"{query_id}:{culture} Q0 {cand_id} {rank} {score} my_system\n")
```

```bash
python eval/evaluate.py my.run
```

`python eval/evaluate.py --help` lists the options: one judge only, a subset of cultures or of queries
(`--queries`), other cutoffs, per-query output, paired comparison with a baseline run (`--compare`), and a strict
variant in which only labels ≥ 2 count (`--min-label 2 --skip-empty`).

## Task and relevance scale

A candidate is relevant to the degree that it conveys the same **message** (what the meme says about a situation)
and **intent** (why it is posted: self-mockery, ridicule, celebration, complaint, …, and at whom) as the query.
The operational question is a substitution test: *in a situation where one would post the English meme, would a
user of the target culture who posts this candidate instead say the same thing?*

| Label | Meaning |
|---:|---|
| 3 | Same message and intent; substitutable even if image, template and language differ. |
| 2 | Similar core meaning, but the situation or target partly differs. |
| 1 | Only the topic or surface is shared (same template, character, object or words); the message differs. |
| 0 | Unrelated. |

The full guideline given to the judges is in [`docs/guideline_agent_en.md`](docs/guideline_agent_en.md)
(English translation of [`judge/AGENT.md`](judge/AGENT.md)).

## Evaluation protocol

The pools are shallow, and relevant memes almost certainly remain unjudged in the corpora, so systems are
evaluated by **re-ranking the judged pool of each block** (evaluation on condensed lists).

- For each block, the judged candidates are put in a fixed pseudo-random order seeded by the block and then sorted
  by the system's score with a stable sort. Ties, and judged candidates a run does not score (placed last), are
  thus broken identically for every run. Unjudged candidates in a run are ignored.
- **nDCG@5** with linear gains equal to the labels; the ideal ranking uses all judged candidates of the block.
  Blocks without any positive label (30 under Opus) score 0.
- Scores are averaged over the 1,680 blocks. 95% confidence intervals come from 2,000 bootstrap resamples of the
  280 queries. Systems are compared with paired t-tests on per-query means over the six cultures.
- **Opus is the primary judge**; report GPT as a second judge.
- **Report both the graded and the strict metric.** Under Opus, 1.6% of pairs are labeled ≥ 2, and the highest label
  is 1 in 1,212 of the 1,680 blocks. In these blocks, topical or surface matches alone can earn a perfect graded
  nDCG@5. The strict variant (`--min-label 2 --skip-empty`) maps labels 0–3 to gains (0, 0, 2, 3) and averages only
  over blocks with a label of 2 or 3 (438 under Opus, 797 under GPT).

## Baselines

nDCG@5 on re-ranked pools from the original benchmark run reported in the paper
([`bench_check/results/report.json`](bench_check/results/report.json)); I: image, T: text. MemeMatch Global was
added after the pre-specified tests (H1–H5) and is not part of them.

| Run | System | Input | Opus nDCG@5 [95% CI] | KR | IN | EG | ID | RO | RU | GPT nDCG@5 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `qwen3vl_8b_it_q4` | Qwen3-VL-Embedding-8B (4-bit) | I+T | 0.578 [0.558, 0.598] | 0.487 | 0.668 | 0.602 | 0.596 | 0.491 | 0.626 | 0.762 |
| `gme_7b_it_q4` | GME-Qwen2-VL-7B (4-bit) | I+T | 0.532 [0.511, 0.552] | 0.426 | 0.637 | 0.565 | 0.543 | 0.455 | 0.565 | 0.724 |
| `gme_2b_it` | GME-Qwen2-VL-2B | I+T | 0.523 [0.503, 0.543] | 0.435 | 0.623 | 0.559 | 0.522 | 0.421 | 0.580 | 0.718 |
| `gme_2b_it_q4` | GME-Qwen2-VL-2B (4-bit) | I+T | 0.522 [0.501, 0.543] | 0.436 | 0.623 | 0.560 | 0.527 | 0.411 | 0.575 | 0.716 |
| `gemma_it` | EmbeddingGemma 2 (768 dims) | I+T | 0.506 [0.487, 0.522] | 0.429 | 0.647 | 0.524 | 0.499 | 0.413 | 0.523 | 0.688 |
| `gemma_it_512` | EmbeddingGemma 2 (512 dims) | I+T | 0.504 [0.486, 0.520] | 0.421 | 0.635 | 0.522 | 0.496 | 0.422 | 0.528 | 0.687 |
| `gemma_it_256` | EmbeddingGemma 2 (256 dims) | I+T | 0.490 [0.472, 0.506] | 0.417 | 0.616 | 0.523 | 0.477 | 0.401 | 0.506 | 0.676 |
| `qwen3vl_2b_it` | Qwen3-VL-Embedding-2B | I+T | 0.487 [0.465, 0.509] | 0.393 | 0.584 | 0.510 | 0.517 | 0.398 | 0.523 | 0.699 |
| `qwen3vl_2b_it_q4` | Qwen3-VL-Embedding-2B (4-bit) | I+T | 0.485 [0.463, 0.507] | 0.397 | 0.591 | 0.505 | 0.497 | 0.396 | 0.523 | 0.689 |
| `siglip2` | SigLIP 2 so400m | I | 0.471 [0.451, 0.490] | 0.334 | 0.559 | 0.522 | 0.498 | 0.361 | 0.550 | 0.649 |
| `qwen3emb_8b_q4` | Qwen3-Embedding-8B (4-bit) | T | 0.467 [0.443, 0.491] | 0.416 | 0.581 | 0.507 | 0.431 | 0.381 | 0.485 | 0.653 |
| `me5_instruct` | multilingual-E5-large-instruct | T | 0.467 [0.445, 0.488] | 0.400 | 0.566 | 0.500 | 0.441 | 0.394 | 0.499 | 0.656 |
| `gemma_t` | EmbeddingGemma 2 | T | 0.450 [0.427, 0.474] | 0.393 | 0.538 | 0.522 | 0.410 | 0.340 | 0.498 | 0.638 |
| `gemma_it_128` | EmbeddingGemma 2 (128 dims) | I+T | 0.449 [0.432, 0.466] | 0.378 | 0.574 | 0.461 | 0.436 | 0.380 | 0.468 | 0.635 |
| `clip_l14` | CLIP ViT-L/14 | I | 0.433 [0.415, 0.452] | 0.337 | 0.559 | 0.523 | 0.455 | 0.297 | 0.429 | 0.602 |
| `bge_m3` | BGE-M3 (dense) | T | 0.430 [0.406, 0.451] | 0.373 | 0.489 | 0.479 | 0.435 | 0.341 | 0.462 | 0.626 |
| `gemma_i` | EmbeddingGemma 2 | I | 0.417 [0.393, 0.440] | 0.305 | 0.507 | 0.437 | 0.455 | 0.347 | 0.448 | 0.603 |
| `qwen3vl_2b_t` | Qwen3-VL-Embedding-2B | T | 0.403 [0.379, 0.426] | 0.371 | 0.511 | 0.411 | 0.388 | 0.313 | 0.426 | 0.606 |
| `qwen3emb_4b_q4` | Qwen3-Embedding-4B (4-bit) | T | 0.400 [0.378, 0.422] | 0.306 | 0.535 | 0.475 | 0.359 | 0.293 | 0.432 | 0.581 |
| `qwen3emb_0.6b_q4` | Qwen3-Embedding-0.6B (4-bit) | T | 0.398 [0.376, 0.421] | 0.343 | 0.536 | 0.450 | 0.365 | 0.281 | 0.414 | 0.593 |
| `qwen3emb_0.6b` | Qwen3-Embedding-0.6B | T | 0.395 [0.372, 0.416] | 0.334 | 0.534 | 0.459 | 0.350 | 0.285 | 0.406 | 0.588 |
| `memematch_global` | MemeMatch Global (added later) | I | 0.373 [0.353, 0.394] | 0.278 | 0.459 | 0.418 | 0.384 | 0.291 | 0.411 | 0.566 |
| `bm25` | BM25 | T | 0.305 [0.290, 0.319] | 0.227 | 0.476 | 0.312 | 0.328 | 0.216 | 0.271 | 0.488 |
| `random` | Random (fixed shuffle) | – | 0.285 [0.271, 0.298] | 0.240 | 0.354 | 0.306 | 0.295 | 0.221 | 0.293 | 0.465 |

EmbeddingGemma 2 and Qwen3-VL-Embedding-2B also produced the pooling runs (with other input formats), so they are
not independent of the pool; Qwen3-VL-Embedding-8B, the best embedding model, did not contribute to it.

Under Opus, BM25 scores below random in KR, RO and RU. Only in IN, where English text is common, does it outperform
random significantly (0.476 vs. 0.354; post hoc paired t-tests with Holm correction over the six cultures). Over the
other five cultures both means are 0.271 (p = 0.96, unadjusted).

The per-candidate scores of the original run were not kept. The embedding, BM25 and random run files in
[`runs/`](runs/) come from a later re-run on the same machine with the same scripts, settings and main package
versions ([`bench_check/results_rerun/`](bench_check/results_rerun/)), and `eval/evaluate.py` reproduces that
re-run exactly. The re-run differs from the original run by at most 0.0007 in the overall means and 0.0023 in the
per-culture means, and the 16 controlled comparisons (H1–H4 in
[`docs/prespecification_en.md`](docs/prespecification_en.md)) get the same verdicts under both judges. Statistics
over near-ties move slightly: Kendall's τ between the judges' rankings is 0.87 instead of 0.85, and the H5a
correlation under Opus is −0.21 instead of −0.07, because mE5 and Qwen3-Embedding-8B (both 0.467) swap places.

**Strict relevance (post hoc, not part of the pre-specified tests).** Strict nDCG@5 maps labels 0–3 to gains
(0, 0, 2, 3) and averages only over blocks with a label of 2 or 3 (438 blocks under Opus, 797 under GPT). The
released runs score as follows:

| Run | Input | Opus strict nDCG@5 [95% CI] | GPT strict nDCG@5 |
|---|---|---|---:|
| `qwen3vl_8b_it_q4` | I+T | 0.383 [0.343, 0.423] | 0.356 |
| `me5_instruct` | T | 0.378 [0.342, 0.415] | 0.352 |
| `qwen3emb_8b_q4` | T | 0.375 [0.336, 0.412] | 0.359 |
| `bge_m3` | T | 0.354 [0.318, 0.387] | 0.319 |
| `gemma_t` | T | 0.347 [0.309, 0.382] | 0.315 |
| `gme_7b_it_q4` | I+T | 0.325 [0.289, 0.361] | 0.295 |
| `gme_2b_it_q4` | I+T | 0.310 [0.273, 0.347] | 0.260 |
| `gme_2b_it` | I+T | 0.307 [0.273, 0.343] | 0.263 |
| `gemma_it_512` | I+T | 0.304 [0.271, 0.339] | 0.272 |
| `gemma_it` | I+T | 0.304 [0.270, 0.339] | 0.274 |
| `gemma_it_256` | I+T | 0.297 [0.262, 0.332] | 0.265 |
| `qwen3vl_2b_it` | I+T | 0.286 [0.251, 0.322] | 0.257 |
| `qwen3emb_4b_q4` | T | 0.285 [0.252, 0.320] | 0.268 |
| `qwen3vl_2b_it_q4` | I+T | 0.272 [0.238, 0.309] | 0.249 |
| `qwen3vl_2b_t` | T | 0.268 [0.234, 0.301] | 0.283 |
| `qwen3emb_0.6b` | T | 0.267 [0.232, 0.302] | 0.253 |
| `qwen3emb_0.6b_q4` | T | 0.263 [0.229, 0.296] | 0.258 |
| `gemma_it_128` | I+T | 0.243 [0.211, 0.276] | 0.234 |
| `siglip2` | I | 0.215 [0.181, 0.250] | 0.191 |
| `clip_l14` | I | 0.200 [0.170, 0.233] | 0.186 |
| `bm25` | T | 0.183 [0.157, 0.210] | 0.174 |
| `gemma_i` | I | 0.157 [0.124, 0.192] | 0.137 |
| `memematch_global` | I | 0.152 [0.122, 0.182] | 0.153 |
| `random` | – | 0.152 [0.129, 0.177] | 0.150 |

```bash
python eval/evaluate.py runs/*.run.gz --min-label 2 --skip-empty
```

The order of systems changes. Over the 16 primary systems (all rows except the three 4-bit control runs
`gme_2b_it_q4`, `qwen3vl_2b_it_q4` and `qwen3emb_0.6b_q4`, the three truncated EmbeddingGemma runs, MemeMatch Global
and random), Kendall's τ between the graded and the strict order is 0.45 under Opus and 0.37 under GPT. Under both
judges, four text-only models score above every image+text system other than Qwen3-VL-Embedding-8B. The two metrics
differ in both gains and block eligibility.

**MemeMatch Global** is the image-based retrieval method of the paper that the queries come from (Le et al.,
ICWSM 2026): the in-image text is masked with PaddleOCR, the masked image is captioned with BLIP, and the captions
are embedded with `all-mpnet-base-v2`. It was run once, on 2026-12-11, and its run file reproduces the row above
exactly. Method, checks against the original authors' captions and differences from their code are in section 12 of
[`bench_check/결과.md`](bench_check/결과.md) (in Korean) and summarized in [`runs/README.md`](runs/README.md).

### LLM re-rankers (56-query subset)

Twelve runs use an LLM as a re-ranker: the model labels every pair of a block from 0 to 3 with the judges'
guideline and harness (no web access), and the label is the ranking score. They cover the first 56 queries of the
judging order, two per intent (336 blocks, 8,641 pairs; [`runs/llm/queries.txt`](runs/llm/queries.txt)). They were
added after the pre-specified tests; their own expectations were written down before the runs
([`llm_rerank/expectations.md`](llm_rerank/expectations.md), translated in
[`docs/llm_expectations_en.md`](docs/llm_expectations_en.md)).

| Run | Model | Effort | Opus nDCG@5 [95% CI] | GPT nDCG@5 |
|---|---|---|---|---:|
| `sonnet55med` | Claude Sonnet 5.5 | medium | 0.825 [0.799, 0.850] | 0.851 |
| `gpt61terramed` | GPT-6.1 Terra | medium | 0.743 [0.714, 0.772] | 0.886 |
| `sonnet46med` | Claude Sonnet 4.6 | medium | 0.719 [0.686, 0.753] | 0.794 |
| `gpt56terramed` | GPT-5.6 Terra | medium | 0.686 [0.652, 0.720] | 0.833 |
| `haiku55low` | Claude Haiku 5.5 | low | 0.646 [0.603, 0.684] | 0.796 |
| `gpt6lunamed` | GPT-6 Luna | medium | 0.645 [0.606, 0.684] | 0.781 |
| `gpt6lunahigh` | GPT-6 Luna | high | 0.642 [0.603, 0.681] | 0.803 |
| `haiku55high` | Claude Haiku 5.5 | high | 0.628 [0.586, 0.668] | 0.789 |
| `haiku55med` | Claude Haiku 5.5 | medium | 0.626 [0.588, 0.662] | 0.792 |
| `gpt56lunamed` | GPT-5.6 Luna | medium | 0.596 [0.554, 0.638] | 0.752 |
| `gpt6lunalow` | GPT-6 Luna | low | 0.574 [0.531, 0.617] | 0.717 |
| `haiku45med` | Claude Haiku 4.5 | medium | 0.566 [0.523, 0.610] | 0.730 |
| `qwen3vl_8b_it_q4` | Qwen3-VL-Embedding-8B (4-bit), same 56 queries | – | 0.588 [0.545, 0.630] | 0.787 |
| `random` | Random, same 56 queries | – | 0.293 [0.264, 0.325] | 0.463 |

```bash
python eval/evaluate.py runs/llm/*.run.gz runs/qwen3vl_8b_it_q4.run.gz --queries runs/llm/queries.txt
python llm_rerank/score_llm.py --check     # all tables and the tests of the expectations (needs scipy)
```

These models belong to the same families as the two judges and received the same guideline, and each judge ranks
the top model of its own family first, which suggests possible self-preference; compare them across families. The best
re-ranker of the other family scores above Qwen3-VL-Embedding-8B under both judges, but not every LLM does: Claude
Haiku 4.5 scores below it under both. Their input also differs
from that of the embedding baselines: like the judges, they read the guideline and see the query's OCR text
together with the title of its post ([`judge/tools/jt.py`](judge/tools/jt.py)), while the baselines get only the
image, the OCR text or both ([`bench_check/scripts/bench_common.py`](bench_check/scripts/bench_common.py)).
Details, the audit of image views and the full results are in [`llm_rerank/`](llm_rerank/README.md).

Under the strict variant (add `--min-label 2 --skip-empty` to the first command; 91 blocks under Opus, 154 under
GPT), the eight medium-effort runs score 0.559–0.890 under Opus and 0.500–0.726 under GPT, against 0.372 and 0.387
for Qwen3-VL-Embedding-8B and 0.183 and 0.160 for random. The best LLM of the other judge's family scores 0.777
under Opus (GPT-6.1 Terra) and 0.711 under GPT (Claude Sonnet 5.5).

## Getting the images and texts

[`data/corpus.csv`](data/corpus.csv) gives, for every meme, the source dataset, split and file identifier as
distributed; [`data/queries.csv`](data/queries.csv) does the same for the queries. Download each dataset from its
distributor and locate the files by these identifiers ([`data/README.md`](data/README.md) explains the identifier
of each dataset). Candidate texts are the OCR texts distributed with each dataset; the Russian dataset has none, so
we ran PaddleOCR on it without manual correction. Those texts are included here as
[`pooling/ru_ocr/russian_memes_ocr.csv`](pooling/ru_ocr/README.md). Query texts used by the text-based baselines are our
EasyOCR reading of the in-image English text ([`pooling/scripts/ocr_queries.py`](pooling/scripts/ocr_queries.py)).
Licenses and links are listed in [`DATA_LICENSE.md`](DATA_LICENSE.md).

## Repository layout

```
data/                 the collection (see data/README.md)
  queries.csv           280 queries with intent and source identifiers
  corpus.csv            93,116 source memes: identifiers, filtering decision and reason, pool membership
  pairs.csv             43,030 judged pairs with pool stratum and pooling runs
  qrels/                opus.qrels, gpt.qrels (TREC qrels; topic = <query_id>:<culture>)
  judgments/            opus.jsonl, gpt.jsonl: labels with rationales, flags, confidence and judging settings
  human/labels.csv      the 100 English-Korean pairs labeled by two annotators
  filtering/            language and text-presence checks, manual decisions, random audit sample
runs/                 baseline runs (TREC format, gzipped)
runs/llm/             LLM re-ranker runs on the 56-query subset, and the list of those queries
eval/evaluate.py      evaluation script
llm_rerank/           LLM re-ranker experiment: expectations written before the runs, runner, scoring, results
docs/                 English translations: judging guideline, sub-agent brief, rubric, pre-specified expectations
release_tools/        how the files in data/ and runs/ were produced from the internal build outputs
pooling/  ocr_clean/  scripts and notes used to build the corpora and pools (server copies; notes in Korean)
pooling/ru_ocr/       automatic OCR texts of the Russian memes (see its README)
judge/                judging guideline (Korean original) and the record-keeping tool used by the judges
human_eval/           selection of the human-validation sample
agreement/            agreement analysis between judges and with the annotators
bench_check/          benchmark scripts, the pre-specified expectations (Korean original) and aggregate results
CHANGELOG.md          versions of the collection
```

The internal build notes are in Korean ([`docs/ko/README_ko.md`](docs/ko/README_ko.md) is the original overview).
English translations of the documents needed to judge and to check the benchmark are in [`docs/`](docs/).

## How the collection was built

1. **Queries.** We used only the Reddit part of MemeMatch (146,991 memes as reported by its authors), without 50
   items of an earlier pilot. 125,207 entries have an image file, an intent label and 30–200 characters of combined
   OCR and post-title text, at least 95% of them ASCII. We drew ten memes from each of 28 strata defined by the first
   of MemeMatch's zero-shot intent labels, which are used only for sampling. Eleven queries with no letters detected
   by EasyOCR, and five more after a visual inspection of all 280, were replaced by the next meme of the same
   category ([`data/filtering/query_decisions.csv`](data/filtering/query_decisions.csv) records the later five).
2. **Corpora.** All splits of each source dataset were merged and screened for in-image text that conveys the message
   in the culture's language; code-mixing is allowed, and both English and Indian languages are accepted for India.
   The decisions combine a script or word-frequency test on the dataset text, our OCR, text-area detection and
   visual checks of borderline cases by Claude Opus 5.5; every decision and its reason is in `data/corpus.csv` and
   `data/filtering/`. A random audit of 50 pooled candidates per culture found 3 errors in 300. The audit and the
   re-check of borderline candidates that followed removed 63 candidates.
3. **Pooling.** For each block, the union of the top 5 of five runs (EmbeddingGemma 2 with image+text, text and
   image input; Qwen3-VL-Embedding-2B with image+text and text input), plus two candidates sampled from ranks
   51–300 of the first run and two random candidates. When the pools were rebuilt, eligible earlier draws were kept
   and vacancies filled with a fixed seed per block.
4. **Judging.** Each block was handed to a fresh sub-agent of the judge model (Opus in Claude Code, GPT in the
   Codex app), which read the guideline, opened the
   images and wrote one record per pair. Judges saw images, texts and the culture name only, and were not allowed
   to score pairs with model APIs, OCR, translation or embedding tools. GPT judged all pairs at medium reasoning
   effort; Opus judged 17,868 pairs at medium effort and its other 25,162 labels were carried over from earlier pool
   versions judged at the xhigh setting (`reasoning_effort` in the judgment files).
5. **Validation.** Agreement between the judges (quadratic-weighted κ = 0.551), stability of system rankings across
   judges, and 100 English–Korean pairs rated by two annotators ([`agreement/`](agreement/)). The annotators agree
   with κ = 0.685. Both judges agree more closely with annotator A (0.696 for Opus, 0.715 for GPT) than with
   annotator B (0.542 and 0.575). In the Alternative Annotator Test with ε = 0.1 and the Benjamini–Yekutieli
   correction over the two tests of each judge, Opus passes both, and GPT passes only with annotator A as the
   reference. The analysis runs on the released files and reproduces
   [`agreement/results.md`](agreement/results.md) (needs numpy, scipy and statsmodels):

   ```bash
   python agreement/agreement.py --pool data --llm gpt=data/judgments/gpt.jsonl --llm opus=data/judgments/opus.jsonl \
       --human data/human/labels.csv --out agreement_out
   ```
6. **Benchmark.** Systems, settings, expectations and decision rules were written down on 2026-11-27, before any
   system was run ([`bench_check/기대순위.md`](bench_check/기대순위.md), translated in
   [`docs/prespecification_en.md`](docs/prespecification_en.md)); results are in
   [`bench_check/results/`](bench_check/results/).
7. **Systems added afterwards.** MemeMatch Global (2026-12-11) and the LLM re-rankers (2026-12-10 to 12-11, with
   their own expectations written before the runs; [`llm_rerank/`](llm_rerank/README.md)). Neither is part of the
   tests in step 6.

## Notes and limitations

- **LLM labels.** The labels are LLM judgments. Human validation covers 100 English–Korean pairs and two annotators,
  fewer than the three that the Alternative Annotator Test recommends; the other five cultures lack human validation.
- **Few high labels.** Opus assigns few labels ≥ 2, which limits the precision of strict estimates. Its reasoning
  effort varied across pool versions.
- **Shallow pool from two model families.** Pooling at depth 5 can miss relevant memes. Re-ranking measures
  performance within the pool and cannot establish full-corpus recall; the mid and random strata support
  sampling-based estimates.
- **Sources.** Queries come from Reddit alone. Query and candidate texts come from different OCR sources, and the
  Russian texts from an automatic OCR pass without manual correction. Script checks and the model-generated dialect
  label that selects the Egyptian corpus can misclassify languages or communities.
- **Filtering.** Claude Opus 5.5 performed both the visual filtering and its audit. The 1% audit error rate predates
  the additional checks and does not estimate the final error rate.

## License

Code: MIT ([`LICENSE`](LICENSE)). Annotations (labels, rationales, human labels, pool and filtering files, runs):
CC BY-NC 4.0 ([`DATA_LICENSE.md`](DATA_LICENSE.md)). The memes themselves remain under the licenses of their
source datasets.

## Citation

See [`CITATION.cff`](CITATION.cff). A reference to the accompanying paper will be added when it is published.

## Versions

- **v1.0** (December 2026): first release. See [`CHANGELOG.md`](CHANGELOG.md). Each release gets a new version
  number and a changelog entry, and earlier versions remain available.
