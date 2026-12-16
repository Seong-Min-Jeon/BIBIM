*Unofficial English translation. The Korean original, bench_check/기대순위.md, is authoritative. It was written on 2026-11-27 (first version 20:35 +0900; input formats added 21:03; execution environment 21:26), before any system was run. These times are the commit times in the authors' development repository. The document was not deposited in an external registry, so the paper calls it a pre-specification; the original's own word ("사전 등록", pre-registration) is kept in the translation.*

# Benchmark validity check: expected rankings set before the experiments

> This document was written and committed **before looking at the results** (pre-registration). The models, settings, expectations, and decision rules written here will not be changed after the results are seen. If anything has to be changed, the change and the reason for it will be written down separately in the results document.
> Purpose: to see whether evaluating existing multimodal and text embedding models on this benchmark (`pooling_v4_lang`, Opus judgments) produces the rankings that can be expected from external evidence. If it does, that is evidence that the dataset properly reflects differences between models.

---

## 1. Evaluation method (same as `system_diag/nDCG5_권장설정.md`)

*[Translator's note: `system_diag/` is not part of the public release (it remains in the repository history). The evaluation method is the one implemented in `eval/evaluate.py`.]*

- Judgments: **Opus scores are used as the primary judgments** (in the team members' validation, they agreed most closely with humans). Results with the GPT scores are also reported.
- Metric: nDCG@5, obtained by re-ranking, for each block (280 queries × 6 cultures), the judged pool candidates (25.6 on average) by each system's similarity. IDCG is computed over the whole block pool. No new judgments are made.
- Preprocessing: same as before. Images: first frame, RGB, longer side 560px or less. Text: the first 300 characters of the dataset text (for queries, the OCR text).
- Model usage: **every model is run in the way its model card recommends**. For models that need a task instruction, the single sentence below is used (in English; the same sentence that was decided on for Qwen3-VL-Embedding).
  `Given a meme, retrieve memes that convey the same message and intent.`
- Comparison test: paired t-test on per-query nDCG@5 (mean over the 6 cultures). Holm correction over the comparison pairs within each hypothesis; significance level 0.05.

## 2. Systems to evaluate

| Group | System | Input | Settings (model card recommendation) |
|---|---|---|---|
| Text | BM25 | query OCR text ↔ candidate text | lowercase, Unicode word tokens, k1 = 1.2, b = 0.75, IDF from that block's pool candidates |
| Text | BGE-M3 (`BAAI/bge-m3`, dense) | text ↔ text | no instruction |
| Text | multilingual-e5-large-instruct | text ↔ text | query: `Instruct: {task}\nQuery: {text}`, candidate: text only |
| Text | Qwen3-Embedding 0.6B / 4B / 8B | text ↔ text | query: `Instruct: {task}\nQuery:{text}`, candidate: text only |
| Text | EmbeddingGemma 2 (previous S2) | text ↔ text | both sides: `task: sentence similarity \| query: ` |
| Text | Qwen3-VL-Embedding-2B (previous S5) | text ↔ text | task instruction on the query only, default instruction for candidates |
| Image | CLIP ViT-L/14 (`openai/clip-vit-large-patch14`) | image ↔ image | image embedding |
| Image | SigLIP 2 so400m (`google/siglip2-so400m-patch14-224`) | image ↔ image | image embedding |
| Image | EmbeddingGemma 2 (previous S3) | image ↔ image | no prefix |
| Image+text | EmbeddingGemma 2 (previous S1) | image+text | symmetric prefix on both sides |
| Image+text | EmbeddingGemma 2, dimensions 512 / 256 / 128 | image+text | S1 truncated to its leading dimensions and re-normalized (Matryoshka) |
| Image+text | Qwen3-VL-Embedding-2B (previous S4) / 8B | image+text | task instruction on the query only, default instruction for candidates |
| Image+text | GME-Qwen2-VL 2B / 7B | image+text | model card method (task instruction on the query) |
| Image+text | mmE5-mllama-11B | image+text | model card prompt format |

Baseline: random ranking within the pool (Opus 0.280, GPT 0.463; already computed).

## 3. Expectations (hypotheses)

| No. | Expectation | Rationale |
|---|---|---|
| H1 | Within the same family, the larger model scores higher: Qwen3-VL-Embedding 8B > 2B, GME 7B > 2B, Qwen3-Embedding 8B ≥ 4B > 0.6B | The benchmark scores in each model card and paper all follow this order |
| H2 | EmbeddingGemma 2 scores lower as its dimension is reduced: 768 ≥ 512 ≥ 256 > 128 | Overall MMEB v2 scores in the model card: 59.01 / 58.38 / 56.24 / 45.65 |
| H3 | BM25 scores lower than every neural text model | English queries and local-language candidates have almost no words in common |
| H4 | For image ↔ image, CLIP ViT-L/14 < SigLIP 2 | SigLIP 2 is more recent and larger, and was trained on multilingual data |
| H5a | The ranking of the text models is positively correlated with their ranking by MMTEB (multilingual text) score | BGE-M3 59.56, mE5-large-instruct 63.22, Qwen3-Emb-0.6B 64.33, 4B 69.45, 8B 70.58, Qwen3-VL-Emb-2B 63.87, EmbeddingGemma 2 61.36 (model card values) |
| H5b | The ranking of the image+text models is positively correlated with their ranking by MMEB-V2 image score | Qwen3-VL-Emb-8B 80.1, 2B 75.0, EmbeddingGemma 2 57.28, GME-7B 56.0, GME-2B 51.9 (model card values; mmE5 is left out because there is no value on the same basis) |

## 4. Decision rules

- H1, H3, H4: in the paired t-test on the Opus judgments, "correct" if significant in the expected direction, "wrong" if significant in the opposite direction, and "cannot distinguish" if not significant. The "≥" in H1 (Qwen3-Embedding 8B ≥ 4B) counts as correct as long as it is not significant in the opposite direction.
- H2: correct if 128 is significantly lower than 768 and the order 768 ≥ 512 ≥ 256 is not significantly reversed in the opposite direction.
- H5: correct if the Spearman correlation is greater than 0. Because there are few models (5 to 7), no significance judgment is made; only the value is reported.
- Overall judgment: each hypothesis is reported one by one. Wrong hypotheses are not hidden; whether they can be explained by the nature of this benchmark, namely understanding memes across cultures, is discussed separately.

## 5. Additional fixed input formats (added before running the GPU models and before seeing the results)

The "model card method" in Section 2 is fixed as concrete strings (`scripts/embed_mm.py`).

| System | Query | Candidate |
|---|---|---|
| GME 2B / 7B | the card's sentence-transformers method, `dict(text=text, image=image, prompt=task instruction)` | `dict(text=text, image=image)` (card: without a prompt, the default instruction is used) |
| mmE5-11B | `<\|image\|><\|begin_of_text\|>{task instruction}\nMeme text: {text}\n` | `<\|image\|><\|begin_of_text\|>Represent the given image with the following text: {text}\n` |

As in the card's example, mmE5 takes the last token of the last layer and L2-normalizes it. For both models, this follows the same principle as the other models, which put the task instruction on the query only.

## 6. Notes on the execution environment

*[Translator's note: in the original, the first bullet names the server and its path and explains why its GPU could not be used, and the change note says who asked for the move to a local machine. Those details are condensed here; everything else in this section is translated in full.]*

- The work started on a remote server whose GPU could not be used at the time. The embeddings computed earlier on another server are not used; everything is recomputed.
- Whatever can run on CPU (BM25, small text models, CLIP, SigLIP 2) is run first, and the multimodal LLM family is run once the GPU is back.

**Change (2026-11-27, before seeing the results)**: everything is rerun on a local PC (RTX 5060 8GB, of which other programs use about 2GB). The embeddings partly computed on the server are not used. Because disk space is short, models are downloaded, used, and deleted one at a time.
- Models that do not fit in 8GB in bf16 (Qwen3-Embedding-4B and 8B, Qwen3-VL-Embedding-8B, GME-7B, mmE5-11B) are quantized to 4-bit (NF4, bitsandbytes, with computation in bf16). The vision encoders of the multimodal models are not quantized.
- For H1 (size comparison within the same family), so that differences in precision do not get mixed in, the smaller models of the same families (Qwen3-VL-Embedding-2B, GME-2B, Qwen3-Embedding-0.6B) are also run once more in 4-bit, and models are compared **at the same precision**.
- For the full table and for H2–H5, bf16 results are used for models of 2B or smaller and 4-bit results for larger models, and the precision is written in the table.
- Models that do not fit in memory even in 4-bit are left out, and the reason is written down.
