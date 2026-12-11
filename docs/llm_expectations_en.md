*Unofficial English translation. The Korean original, llm_rerank/expectations.md, is authoritative and is released unchanged. It was written on 2026-12-10 in the authors' working folder, outside version control, so its date is the authors' record and cannot be checked against a commit history.*

# Expectations set in advance: LLM re-ranking experiment

Written: 2026-12-10. This was written before any of the models below was run. It is not edited after the results are seen. When runs are added, they are appended at the end of this document, with the date, before those runs are started.

## What we want to know

How far the generally known order of models, from better to worse, agrees with their ranking on this benchmark.

## Systems (first wave, 8)

The reference for the "known order" is the score of each model and reasoning level on the Artificial Analysis Intelligence Index (v5.0.2). The index combines knowledge work, coding and science tasks; it does not measure the understanding of memes or cultures.

| Run name | Model | Reasoning level | Public index |
|---|---|---|---:|
| `gpt6lunalow` | GPT-6 Luna | low | 10 |
| `gpt6lunamed` | GPT-6 Luna | medium | 18 |
| `haiku55low` | Claude Haiku 5.5 | low | 19 |
| `gpt6lunahigh` | GPT-6 Luna | high | 21 |
| `haiku55med` | Claude Haiku 5.5 | medium | 25 |
| `haiku55high` | Claude Haiku 5.5 | high | 30 |
| `sonnet55med` | Claude Sonnet 5.5 | medium | 30 |
| `gpt61terramed` | GPT-6.1 Terra | medium | 38 |

For reference, the same index for the judges is 48 for Claude Opus 5.5 medium and 46 for GPT-6.1 Sol medium. All eight systems above are below that.

Sources of the index values (checked on 2026-12-10):
- Haiku 5.5 and GPT-6 Luna: the comparison page of Artificial Analysis, <https://artificialanalysis.ai/models/comparisons/claude-haiku-5-5-vs-gpt-6-luna>.
- Sonnet 5.5, GPT-6.1 Terra and the judges: <https://genaihub.net/benchmarks/aa-intelligence-index>, which reproduces the Artificial Analysis index (collected by that page on 2026-10-31). The low, medium and high values of Haiku 5.5 and GPT-6 Luna are the same in both sources.

## Measurement

- Scope: the first 56 queries (2 per intent) × 6 cultures = 336 blocks, 8,641 pairs.
- Each model labels every pair from 0 to 3 with the same guideline as the judges. This label is used as the ranking score to re-order the candidates of the block.
- Measure: nDCG@5 against the labels of the primary judge (Opus). Ties are broken by the fixed order of the scoring script. The values against the GPT labels are reported as well.
- Comparison: paired t-test on the per-query means (56 queries), Holm correction within each family of expectations, significance level 0.05.
- Verdict: "correct" if significant in the expected direction, "cannot distinguish" if not significant, "reversed" if significant in the opposite direction.

## Expectations

- **E1. Reasoning level (6 comparisons).** Within the same model, a higher reasoning level scores the same or higher.
  - Haiku 5.5: high ≥ medium, medium ≥ low, high > low
  - GPT-6 Luna: high ≥ medium, medium ≥ low, high > low
- **E2. Model tier (2 comparisons).** Within the same family and at the same reasoning level (medium), the model of the higher tier is better.
  - Sonnet 5.5 > Haiku 5.5
  - GPT-6.1 Terra > GPT-6 Luna
- **E3. Correlation with the public index.** The Spearman correlation between the public index of the 8 configurations and their nDCG@5 is positive. Kendall's τ is reported as well. With only 8 configurations the value is unstable, and this is stated with it.
- **E4. Relation to the judges.** All 8 configurations score below the reference value obtained by ranking with the labels of the second judge (GPT-6.1 Sol). On these 56 queries that reference value is 0.641 against the Opus labels (computed on 2026-12-10).

## Run conditions

- A new CLI process is started once for every block (Claude Code CLI, Codex CLI). The instructions are the same `subagent_brief.md` as in judging.
- Web search and web access tools and external connections (MCP, plugins) are turned off.
- The runner script only hands out tasks and validates the records; it does not assign labels.

## Not decided yet

The remaining 4 runs will be appended below, once decided, before they are run.

---

## Addendum 1 (2026-12-10; written before the 4 second-wave runs were started and before the scores of the first wave were computed)

### Notes on the first-wave table

- The public index of Sonnet 5.5 medium is given as 30 in the table above. Another compilation, which read the Artificial Analysis leaderboard on 2026-12-09 (<https://www.benchmarkalmanac.com/benchmarks/artificial-analysis-intelligence-index/>), gives 31. The table above is left as it is, and the correlation of E3 is reported both with 30 and with 31.
- Public index values of different versions cannot be compared with each other. All values in this document belong to the v5 series (published 2026-10-27).

### Notes on the run conditions

- One paragraph about the environment is appended to the system prompt of the Claude sessions: the PowerShell tool can only run the record command (`python -I pooling_v4_lang/judge/tools/jt.py ...`), and files are handled only with the Read and Write tools. It says nothing about the judging criteria. It was added because, in one pilot block run without it, the model gave up the record command as well after other commands had been refused.
- The Codex sessions run in a sandbox without network access (only the working folder is writable), with web search, apps, plugins, the browser and sub-agents turned off.
- For every block, the number of images the session opened and the tool calls outside the protocol are recorded in `_logs/<run>/tasks.jsonl`.

### Second-wave systems (4, all at reasoning level medium)

| Run name | Model | v5 public index (the model's best setting) | Newer model of the same tier (best setting) |
|---|---|---:|---:|
| `haiku45med` | Claude Haiku 4.5 | 7 (reasoning) | Haiku 5.5: 37 |
| `sonnet46med` | Claude Sonnet 4.6 | no v5 score | Sonnet 5.5: 55 |
| `gpt56lunamed` | GPT-5.6 Luna | 24 (max) | GPT-6 Luna: 28 |
| `gpt56terramed` | GPT-5.6 Terra | 32 (max) | GPT-6.1 Terra: 51 |

Source: the benchmarkalmanac compilation above (read on 2026-12-09). Models of the previous generation were measured in v5 only at their best setting, so there is no medium value. Claude Haiku 4.5 has no documented control of the reasoning level, so setting `medium` may have no effect.

### Second-wave expectations

- **E5. Generation (4 comparisons).** Within the same family, the same tier and the same reasoning level (medium), the newer generation is better.
  - Haiku 5.5 > Haiku 4.5
  - Sonnet 5.5 > Sonnet 4.6 (4.6 has no v5 score, so the generation is the only basis)
  - GPT-6 Luna > GPT-5.6 Luna (the index difference is small, 28 against 24)
  - GPT-6.1 Terra > GPT-5.6 Terra
- **E3b. Correlation at the level of models.** For the 7 models run at medium that have a v5 score (Sonnet 4.6 excluded), the Spearman correlation between the index of the model's best setting (Haiku 4.5 7, GPT-5.6 Luna 24, GPT-6 Luna 28, GPT-5.6 Terra 32, Haiku 5.5 37, GPT-6.1 Terra 51, Sonnet 5.5 55) and nDCG@5 is positive.
- **E4** applies unchanged to the 4 second-wave runs (all below the GPT judge reference value of 0.641).

The decision rule and the measure are the same as in the first wave. The 4 comparisons of E5 are Holm-corrected within that family.

### Run conditions added to Addendum 1 (2026-12-10, before the main second-wave runs)

- The two second-wave Codex runs (`gpt56lunamed`, `gpt56terramed`) get two lines about the environment through an `AGENTS.md` file in the run folder: open the original image at the path given in the task file directly, one at a time (do not merge or shrink images), and use the shell only to read files and to run the record and check commands. This repeats rules that are already in the instructions (`subagent_brief.md`) and says nothing about the judging criteria. It was added because, in a pilot block, GPT-5.6 Terra viewed the 30 images as 3 contact sheets.
- The four first-wave Codex runs do not have this note. Without it, they opened the originals one at a time in almost all blocks (the number of images opened per block is in the logs).
