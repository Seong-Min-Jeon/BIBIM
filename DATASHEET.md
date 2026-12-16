# Datasheet

Following *Datasheets for Datasets* (Gebru et al., 2021).

## Motivation

**Purpose.** To evaluate how well retrieval systems find memes from another culture that convey the same message
and intent as an English meme. Existing meme datasets support classification, captioning and interpretation; meme
retrieval resources use context, meaning descriptions or shared templates; and multimodal and multilingual benchmarks
evaluate embeddings, retrieval, captioning or visual question answering. None directly assesses whether memes from
different cultures convey the same message and intent.

**Creators and funding.** GeonWoo Hong and Seongmin Jeon (equal contribution), Department of Artificial Intelligence,
Myongji University. The author list and funding information will be completed with the accompanying paper.

## Composition

**Instances.** 280 English query memes; 93,116 memes from six source datasets, of which 87,555 form the corpus;
43,030 judged (query, candidate) pairs in 1,680 query–culture blocks. Every judged pair has a label from each of two
LLM judges with a rationale, and 100 pairs also have labels from two human annotators. The release also holds
system runs: 24 over the whole collection and 12 LLM re-ranker runs over 56 of the queries.

**Content of an instance.** Identifiers that point to the source datasets, pool information, labels and rationales.
Images and meme texts are not included, apart from the two files named in `DATA_LICENSE.md`: the OCR texts of the
Russian memes, and the transcribed text of five query memes in a file of Korean translations prepared with the
human-validation sample.

**Labels.** 0–3 for message-and-intent equivalence (see README). Distribution over the 43,030 pairs:

| Judge | 0 | 1 | 2 | 3 | Low confidence |
|---|---:|---:|---:|---:|---:|
| Claude Opus 5.5 (primary) | 71.7% | 26.7% | 1.5% | 0.1% | 11.9% |
| GPT-6.1 Sol | 46.9% | 49.6% | 3.4% | 0.1% | 7.2% |

**Missing information.** Images and texts must be obtained from the source datasets. Under Opus, 30 blocks contain
no nonzero label and 1,242 contain no label of 2 or more.

**Structure.** Pairs are grouped in blocks (query × culture). Each pair records its pool stratum (top, mid, random)
and the pooling runs that retrieved it.

**Splits.** None: this is a test collection. Work that trains on it should hold out queries.

**Errors and noise.**
- The labels are LLM judgments. The two judges agree exactly on 71.9% of pairs (quadratic-weighted κ = 0.551); GPT
  is more lenient by 0.27 points on average.
- On the 100 human-labeled pairs, the annotators agree exactly on 71 pairs (κw = 0.685). Both judges agree more
  closely with annotator A (κw 0.696 for Opus, 0.715 for GPT) than with annotator B (0.542 and 0.575). Opus labeled
  2 of these pairs ≥ 2, while the annotators labeled 10 and 5; with so few positives, binary agreement estimates are
  imprecise.
- A random audit of the visual filtering found 3 errors in 300 (1.0%). This rate predates the additional checks that
  followed and does not estimate the final error rate. Claude Opus 5.5 made both the decisions and the audit.
- The query intent labels come from a zero-shot classifier, and the Egyptian corpus is selected by a model-generated
  dialect label.

**External resources.** The images and texts depend on the source datasets (listed in `DATA_LICENSE.md`), whose
availability and terms are controlled by their distributors.

**Confidential data.** None.

**Offensive content.** Yes. Several source datasets were collected to study hateful or toxic memes, and the
rationales describe such content.

**People.** Memes can show real people, including public figures. The judges were instructed never to identify
people from their faces, and the collection adds no identity information. The source datasets' own labels
(e.g., hate, sentiment) are not redistributed, except the Russian toxicity label, which the OCR file keeps to check
its join with the corpus.

## Collection process

**Acquisition.** All memes come from existing research datasets: MemeMatch (queries), KMD, Memotion 3, AHA-Memes,
INDOMEME, RoMemes v2 and the Toxic Memes Detection Dataset. Queries are a stratified sample over 28 usage intents; candidate corpora are the full
datasets after filtering.

**Tools.** EasyOCR 1.7.2 (in-image text), CRAFT (text areas), wordfreq 3.1.1 and lingua 2.1.1 (language evidence),
EmbeddingGemma 2 and Qwen3-VL-Embedding-2B (pooling runs), Claude Opus 5.5 in Claude Code (design proposals, most of
the code, visual checks of borderline memes and their audit, drafts of the documentation), and PaddleOCR 3.3.2 (PP-OCRv5 mobile detection and East Slavic recognition models), run without
manual correction, for the Russian memes, whose dataset has no text (texts and method in `pooling/ru_ocr/`).
For the systems added after the benchmark: PaddleOCR 2.10.0 (English), BLIP (`Salesforce/blip-image-captioning-base`)
and `all-mpnet-base-v2` for the MemeMatch Global baseline; the Claude Code and Codex command-line tools for the LLM
re-ranker runs; and Claude Fable 5.2 in Claude Code for their code and documentation.

**Who.** The authors built the collection with an LLM assistant, Claude Opus 5.5 in Claude Code (Claude Fable 5.2
for the systems added later). The assistant
proposed options for each step and wrote and ran most of the code; the authors made the decisions and inspected the
intermediate results. The relevance labels were written by Claude Opus 5.5 (in Claude Code) and GPT-6.1 Sol (in the
Codex app), each run as a coding agent that viewed the images. Two authors, both native Korean speakers,
independently labeled the human validation sample.

**Timeframe.** Corpora and pools were built in October–November 2026. The LLM judgments were written between
2026-11-03 and 2026-11-06, the human labels in November 2026, and the benchmark was run in November–December 2026.
The MemeMatch Global baseline and the LLM re-ranker runs were added on 2026-12-10 and 2026-12-11.

**Ethical review.** Two authors labeled the 100 validation pairs. There were no external participants.

**Consent.** Not applicable: the memes come from published datasets, and the human annotators are authors.

## Preprocessing, cleaning and labeling

- **Filtering.** Memes were screened for in-image text that conveys the message in the culture's language. The
  steps and the reason for every removal are recorded in `data/corpus.csv` and `data/filtering/`.
- **Pooling.** For each block: the union of the top 5 of five runs, two candidates from ranks 51–300 of the first
  run and two random candidates. When the pools were rebuilt, eligible earlier draws were kept and vacancies filled
  with a fixed seed per block.
- **Judging.** Each block was handed to a fresh sub-agent of the judge model, which read the guideline
  (`judge/AGENT.md`, translated in `docs/guideline_agent_en.md`), opened the query and candidate images and wrote
  one record per pair: its reading of the query and of the candidate, how they relate, the label, a low-confidence
  flag and optional flags. When torn between two labels, the judge picked the lower one. Judges were not allowed
  to score pairs with model APIs, scripts, OCR, translation or embedding tools.
- **Human labels.** Two authors independently rated the original images with the rubric in `docs/rubric_en.md`.
  Korean translations and explanations of the English memes, written by Opus 5.5, had been prepared with the sample.
- **LLM re-ranker runs.** Twelve further LLM configurations labeled the pairs of 56 queries with the same guideline
  and harness, without web access. Their labels are released only as system runs (`runs/llm/`), not as relevance
  judgments (`llm_rerank/`).
- **Raw data.** The internal build outputs are kept by the authors. `release_tools/` shows how each released file
  was derived from them.

## Uses

**Intended.** Evaluating retrieval and re-ranking systems on cross-cultural, meaning-level meme retrieval;
studying LLM relevance judges and their agreement with humans; analyzing how memes express the same message across
cultures.

**Possible with care.** Training on the labeled hard negatives (the mid stratum and pairs labeled 1). The
collection is then no longer an independent test set for those queries.

**Not intended.** Commercial use; generating or amplifying hateful content; identifying people; full-corpus
evaluation that treats unjudged memes as non-relevant without accounting for the shallow pool.

## Distribution

GitHub repository, <https://github.com/Seong-Min-Jeon/BIBIM>, first released in December 2026. There is no archived
copy with a DOI yet. Annotations under CC BY-NC 4.0, code under MIT;
the memes remain under the licenses of their source datasets.

## Maintenance

- **Maintainers and contact:** the authors, through the issue tracker of the repository.
- **Errata:** reported through repository issues and corrected in new versions.
- **Versioning:** each release gets a new version number and a changelog; earlier versions remain available.
- **Extensions:** new judgments should follow the same guideline and be released as a new version.

## Use of generative AI

An LLM assistant (Claude Opus 5.5 in Claude Code; Claude Fable 5.2 for the systems added later) proposed the design
options from which the authors chose, wrote
and ran most of the code, made the visual filtering decisions and their audit, and drafted this documentation. For
the paper, Claude Opus 5.5 and Claude Fable 5.2 assisted with drafting and reference checks, and OpenAI Codex with
editing and numerical verification. LLMs produced the relevance labels and rationales (Claude Opus 5.5 in Claude
Code, GPT-6.1 Sol in the Codex app) and the Korean translations and explanations prepared with the human-validation
sample (Opus 5.5). LLMs are also evaluated as systems: twelve configurations of Claude Haiku and Sonnet and of GPT Luna and
Terra models re-ranked the pools of 56 queries (`llm_rerank/`). The authors inspected the intermediate results and found problems that were then fixed: the Russian
dataset had no text, so we added an OCR pass, and some memes had no text in the image, so we filtered them out and
rebuilt the pools. The authors take responsibility for the collection.
