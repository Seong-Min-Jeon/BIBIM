# Baseline runs

One gzipped file per system in TREC run format:

```
<query_id>:<culture> Q0 <cand_id> <rank> <score> <run>
```

- `runs/*.run.gz`: 24 runs over the whole collection (21 embedding configurations, BM25, random, MemeMatch Global).
- `runs/llm/*.run.gz`: 12 LLM re-ranker runs on a 56-query subset (see [LLM re-rankers](#llm-re-rankers)).

**Coverage.** The runs in this folder score all 43,030 judged pairs of the six cultures. The per-candidate scores
of the original run (the one reported in the paper) were not kept, so the embedding, BM25 and random runs come from
a re-run of the benchmark on the same machine with the same
scripts, settings and main package versions. It was done in two passes with identical environments
([`bench_check/requirements-bench.txt`](../bench_check/requirements-bench.txt) and
[`requirements-gme.txt`](../bench_check/requirements-gme.txt)): the five cultures other than Russia (December 5–6,
2026), then the Russian candidates alone (December 7–8, `BENCH_CULTURES=RU` with a separate output folder). Both
passes embedded all 280 queries, and every system produced identical query vectors in the two passes;
[`release_tools/merge_emb.py`](../release_tools/merge_emb.py) checks this and appends the Russian candidate vectors.
The re-run differs from the original run (`bench_check/results/report.json`) by at most 0.0007 in the overall
means and 0.0023 in the per-culture means, and all verdicts on the pre-specified hypotheses are unchanged.

Ranks follow the tie-breaking of `eval/evaluate.py`, and evaluating the runs reproduces
`bench_check/results_rerun/report.json` exactly (`memematch_global` is not in that report; see below):

```bash
python eval/evaluate.py runs/*.run.gz
```

## Settings shared by all embedding runs

- Every model is used as its model card recommends. Models that accept an instruction get the same query-side
  instruction: `Given a meme, retrieve memes that convey the same message and intent.`
- Images: first frame, converted to RGB, longer side at most 560 pixels.
- Texts: in-image text truncated to 300 characters (queries: our EasyOCR reading; candidates: the OCR text
  distributed with each dataset, or our automatic OCR for the Russian memes in `pooling/ru_ocr/`).
- Embeddings are L2-normalized; the score is the cosine similarity between query and candidate.
- All runs used one 8 GB GPU. Models larger than 2B were quantized to 4-bit NF4 with unquantized vision encoders
  (suffix `_q4`); three smaller models were run at both precisions.

## Runs

| Run | Model | Input | Query side | Candidate side |
|---|---|---|---|---|
| `bge_m3` | `BAAI/bge-m3` (dense) | T | text | text |
| `me5_instruct` | `intfloat/multilingual-e5-large-instruct` | T | `Instruct: {instruction}\nQuery: {text}` | text |
| `qwen3emb_0.6b`, `qwen3emb_0.6b_q4`, `qwen3emb_4b_q4`, `qwen3emb_8b_q4` | `Qwen/Qwen3-Embedding-{0.6B,4B,8B}` | T | prompt `Instruct: {instruction}\nQuery:` | text |
| `clip_l14` | `openai/clip-vit-large-patch14` | I | image | image |
| `siglip2` | `google/siglip2-so400m-patch14-224` | I | image | image |
| `gemma_it`, `gemma_t`, `gemma_i` | `google/embeddinggemma-2` | I+T, T, I | prefix `task: sentence similarity \| query: ` (I+T, T); images without prefix | same as query side |
| `gemma_it_512`, `gemma_it_256`, `gemma_it_128` | `gemma_it` truncated to 512/256/128 dimensions (Matryoshka) and re-normalized | I+T | | |
| `qwen3vl_2b_it`, `qwen3vl_2b_it_q4`, `qwen3vl_2b_t` | `Qwen/Qwen3-VL-Embedding-2B` | I+T, T | prompt = instruction | default instruction |
| `qwen3vl_8b_it_q4` | `Qwen/Qwen3-VL-Embedding-8B` | I+T | prompt = instruction | default instruction |
| `gme_2b_it`, `gme_2b_it_q4`, `gme_7b_it_q4` | `Alibaba-NLP/gme-Qwen2-VL-{2B,7B}-Instruct` | I+T | `{text, image, prompt = instruction}` (sentence-transformers) | `{text, image}` |
| `bm25` | BM25, k1 = 1.2, b = 0.75, IDF from the block, lowercased `\w+` tokens | T | text | text |
| `random` | all scores 0, so the order is the evaluator's fixed per-block shuffle | – | | |
| `memematch_global` | MemeMatch Global: `all-mpnet-base-v2` embeddings of BLIP captions of text-masked images (see below) | I | caption | caption |

GME runs without `_q4` use fp16, the precision fixed by the model card code. mmE5-11B was planned but excluded
because it did not fit in 8 GB.

Embedding code: [`bench_check/scripts/embed_bench.py`](../bench_check/scripts/embed_bench.py) and
[`bench_check/scripts/embed_mm.py`](../bench_check/scripts/embed_mm.py) (instructions to run them are in
`bench_check/결과.md`, in Korean). The runs were exported with
[`release_tools/export_runs.py`](../release_tools/export_runs.py).

## MemeMatch Global

Added on 2026-12-11, after the pre-specified tests, so it is not part of H1–H5 or of `bench_check/results*/`.
It is the image-based ("Global context") retrieval method of MemeMatch (Le et al., ICWSM 2026), the paper the
queries come from, applied to queries and candidates alike with the settings of the authors' code:

1. PaddleOCR (`use_angle_cls=True, lang="en"`) finds text lines, and each box is filled with white
   ([`bench_check/scripts/memematch_mask.py`](../bench_check/scripts/memematch_mask.py)).
2. `Salesforce/blip-image-captioning-base` captions the masked image (no conditioning text, default `generate()`).
3. The captions are embedded with `all-mpnet-base-v2` and ranked by cosine similarity
   ([`bench_check/scripts/memematch_caption.py`](../bench_check/scripts/memematch_caption.py)).

Things to know when comparing with it (details in section 12 of `bench_check/결과.md`, in Korean):

- For 275 of the 280 queries the caption is identical, character for character, to the one the MemeMatch authors
  published; the other five differ because a different area of decorative lettering was masked.
- The English OCR leaves most non-English text unmasked. Share of candidates with no masked line: KR 29.9%,
  EG 3.6%, IN 1.9%, RU 0.6%, ID 0.2%, RO 0.0%.
- Captions repeat: the 17,584 candidates have 14,064 distinct captions, and 28.0% of the candidates share a caption
  with another candidate. Equal captions get equal scores, so the evaluator's fixed per-block order decides.
- The perceptual-hash de-duplication of the original system is not applied, because the evaluation re-ranks a fixed
  judged pool.
- Differences from the authors' code: images are decoded from bytes (non-ASCII paths), all image formats of the pool
  are processed, captions are generated in batches of 32, and torch is 2.14.1 instead of 2.6.0.
- Versions: paddleocr 2.10.0, paddlepaddle 3.0.0 (CPU), opencv-python 4.11.0.86, transformers 4.49.0,
  sentence-transformers 3.4.1.

## LLM re-rankers

`runs/llm/` holds twelve runs in which an LLM labels every pair of a block from 0 to 3 with the judges' guideline;
the label is the score, and a pair the model refused to label has the score −1. They cover the 56 queries listed in
[`llm/queries.txt`](llm/queries.txt) (336 blocks, 8,641 pairs), so evaluate them with `--queries`:

```bash
python eval/evaluate.py runs/llm/*.run.gz runs/qwen3vl_8b_it_q4.run.gz --queries runs/llm/queries.txt
```

| Run | Model | Reasoning effort | CLI | Refused pairs |
|---|---|---|---|---:|
| `haiku55low`, `haiku55med`, `haiku55high` | Claude Haiku 5.5 (`claude-haiku-5-5`) | low, medium, high | Claude Code | 2, 1, 3 |
| `sonnet55med` | Claude Sonnet 5.5 (`claude-sonnet-5-5`) | medium | Claude Code | 0 |
| `haiku45med` | Claude Haiku 4.5 (`claude-haiku-4-5`) | medium | Claude Code | 6 |
| `sonnet46med` | Claude Sonnet 4.6 (`claude-sonnet-4-6`) | medium | Claude Code | 0 |
| `gpt6lunalow`, `gpt6lunamed`, `gpt6lunahigh` | GPT-6 Luna (`gpt-6-luna`) | low, medium, high | Codex | 52, 0, 0 |
| `gpt61terramed` | GPT-6.1 Terra (`gpt-6.1-terra`) | medium | Codex | 0 |
| `gpt56lunamed` | GPT-5.6 Luna (`gpt-5.6-luna`) | medium | Codex | 3 |
| `gpt56terramed` | GPT-5.6 Terra (`gpt-5.6-terra`) | medium | Codex | 0 |

Ranks follow the tie-breaking of `eval/evaluate.py`. A block has at most four distinct labels, so ties are
frequent and are resolved by that fixed per-block order. The runs were exported with
[`release_tools/export_llm_runs.py`](../release_tools/export_llm_runs.py); the experiment is described in
[`llm_rerank/`](../llm_rerank/README.md).
