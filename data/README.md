# Data files

All files are UTF-8. CSV files have a header row. Identifiers:

- `query_id`: `EN_<MemeMatch file stem>`, e.g. `EN_meme_submissions_1163846`.
- `cand_id`: starts with the culture code, e.g. `KR_10341`, `IN_train_0`, `EG_dev_000007`, `ID_test_000000`,
  `RO_00100001`, `RU_0` (the mapping to source files is below).
- `pair_id`: `P` + five digits, assigned in random order (it carries no information about strata or ranks).
- A **block** is a (query, culture) pair; there are 280 × 6 = 1,680 blocks. In qrels and runs, a block is written
  as the topic `<query_id>:<culture>`.
- Cultures: `KR` Korea, `IN` India, `EG` Egypt, `ID` Indonesia, `RO` Romania, `RU` Russia.

## queries.csv (280 rows)

| Column | Description |
|---|---|
| `query_id` | query identifier |
| `intent` | usage-intent category used for stratification (first of MemeMatch's zero-shot labels); 28 categories × 10 queries |
| `sampling_round` | 1–10: queries were drawn in ten rounds of one meme per intent category |
| `source_dataset` | `MemeMatch (Reddit)` |
| `source_file` | image file name in MemeMatch (`images/_filtered_images/<source_file>` in the distributed archive) |

## corpus.csv (93,116 rows)

Every meme of the six source datasets, with the filtering decision.

| Column | Description |
|---|---|
| `cand_id` | candidate identifier |
| `culture` | culture code |
| `source_dataset`, `source_split`, `source_file` | where the meme comes from (see below) |
| `kept` | 1 if the meme is in the collection's corpus (87,555 memes), else 0 |
| `filter_reason` | why a meme was removed (empty if kept) |
| `in_pool` | 1 if the meme occurs in at least one judged pair (17,584 memes) |

`filter_reason` values:

| Value | Count | Meaning |
|---|---:|---|
| `empty_text` | 4,960 | the dataset's text field is empty |
| `no_letters` | 50 | the dataset's text field contains no letters |
| `kr_gif` | 22 | Korean GIFs, excluded by design |
| `not_target_language` | 247 | no evidence of the target language in the dataset text or in our OCR |
| `not_target_language:manual` | 204 | borderline language evidence; removed after a visual check |
| `no_text_in_image:manual` | 15 | very small text area; removed after a visual check (only a logo, watermark, sound effect or scene text) |
| `not_target_language:audit` | 63 | removed in the re-check that followed the random audit |

Source identifiers by dataset:

| Culture | `source_dataset` | `source_split` | `source_file` | `cand_id` |
|---|---|---|---|---|
| KR | KMD | train / val / test (label file the meme is listed in) | image file name (`name` in the label files) | `KR_<file stem>` |
| IN | Memotion3 | train / val / test | row id in the split's CSV; the image is `<id>.jpg` | `IN_<split>_<id>` |
| EG | AHA-Memes | train / dev / test / silver | original image file name: the row's `id` value in the Hugging Face Parquet files | `EG_<split>_<index>` |
| ID | INDOMEME | train / test | original image file name: the row's `image_path` value in the Hugging Face Parquet files | `ID_<split>_<index>` |
| RO | RoMemes v2 | (none) | meme ID (image file stem) | `RO_<ID>` |
| RU | RUToxicMemes (Toxic Memes Detection Dataset) | (none) | image path in the dataset's `labels.csv`, e.g. `images/0.jpg` | `RU_<file stem>` |

The Egyptian corpus is the Egyptian-dialect subset of AHA-Memes, selected by the dataset's model-generated dialect
label.

## pairs.csv (43,030 rows)

| Column | Description |
|---|---|
| `pair_id`, `query_id`, `culture`, `cand_id` | the judged pair |
| `stratum` | `top` (top 5 of a pooling run, 36,310 pairs), `mid` (sampled from ranks 51–300 of run S1, 3,360), `random` (sampled from the rest of the corpus, 3,360) |
| `runs` | for `top` pairs, the pooling runs that retrieved the candidate and its rank in each, e.g. `S2:1;S5:4` |
| `rank` | `top`: best rank over the runs; `mid`: rank in S1; `random`: empty |

Pooling runs: S1 EmbeddingGemma 2 image+text, S2 EmbeddingGemma 2 text, S3 EmbeddingGemma 2 image,
S4 Qwen3-VL-Embedding-2B image+text, S5 Qwen3-VL-Embedding-2B text. Each block has two mid and two random
candidates. When the pools were rebuilt, eligible earlier draws were kept and vacancies filled with a fixed seed per
block.

## qrels/opus.qrels, qrels/gpt.qrels

TREC qrels, one line per judged pair: `<query_id>:<culture> 0 <cand_id> <label>`, labels 0–3.
`opus` (Claude Opus 5.5) is the primary judge, `gpt` (GPT-6.1 Sol) the secondary judge.

## judgments/opus.jsonl, judgments/gpt.jsonl (43,030 records each)

One JSON object per line:

| Field | Description |
|---|---|
| `pair_id`, `query_id`, `culture`, `cand_id` | the judged pair |
| `judge` | `opus` or `gpt` |
| `model` | `claude-opus-5-5` or `gpt-6.1-sol` (434 Opus records and 21 GPT records, mostly from the pilot, originally stored the judge name; normalized here) |
| `reasoning_effort` | `medium`, or `xhigh` for the 25,162 Opus labels carried over from earlier pool versions |
| `guideline_version` | `judge-v1` (the guideline in `judge/AGENT.md`) |
| `label` | 0–3 |
| `low_confidence` | true if the judge hesitated between two labels (it then chose the lower one) |
| `flags` | any of `needs_cultural_knowledge`, `not_a_meme`, `cand_image_unreadable` |
| `query_meaning`, `cand_meaning`, `relation` | the rationale: the judge's reading of the query and of the candidate, and how they relate (**in Korean**) |
| `timestamp` | when the record was written |

## human/labels.csv (100 rows)

100 English–Korean pairs: one Korean candidate for each of 100 random queries (80 top, 11 mid, 9 random). The sample
was drawn from an earlier pool version and carried over to the final pool by a maximal coupling (57 pairs kept, 43
redrawn; see `human_eval/방법.md`, in Korean), which matches a uniform draw from each final block if the earlier draw
was uniform. Two authors, both native Korean speakers, independently rated the original images with the rubric in
`docs/rubric_en.md`.

| Column | Description |
|---|---|
| `sample_id` | H001–H100 |
| `pair_id`, `query_id`, `culture`, `cand_id`, `stratum` | the pair |
| `annotator_A`, `annotator_B` | labels 0–3 |

## filtering/

| File | Content |
|---|---|
| `lang_check.csv` | language test for every corpus meme: target language found in the dataset text (`field`) and in our OCR (`ocr`), and the outcome (`pass`, `fail`, `review`) |
| `presence.csv` | for memes that passed the language test: text area measured with CRAFT (`area1`, `area2`: fraction of the image) and `presence` (`yes`, or `review` when the text area was too small to decide automatically) |
| `lang_manual.csv` | visual decisions for the 643 memes whose language evidence was borderline (`keep`, note in Korean) |
| `presence_manual.csv` | visual decisions for the 135 memes marked `review` in `presence.csv` |
| `override_manual.csv` | 63 memes that passed the automatic checks but were removed after the audit |
| `audit_sample.csv` | the random audit sample (50 pooled candidates per culture) |
| `query_decisions.csv`, `query_manual.csv` | decisions on the queries (kept or replaced, with notes in Korean) |
| `no_text_manual.csv` | memes found to carry no in-image text in an early visual check of the first 150 queries' pools (queries and candidates) |

The notes were written by the LLM assistant that made the visual checks.
