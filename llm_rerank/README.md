# LLM re-rankers

Twelve runs in which an image-capable LLM acts as the retrieval system: it labels every pair of a block from 0 to 3
with the judges' guideline, and the labels are used as ranking scores. The runs were added after the pre-specified
tests of the benchmark (H1–H5) and are not part of them. The question was how far the generally known order of
models agrees with their ranking on this collection; the expectations and decision rules were written down before
the runs ([`expectations.md`](expectations.md), Korean original;
[`../docs/llm_expectations_en.md`](../docs/llm_expectations_en.md), English translation).

- **Scope.** The first 56 queries of the judging order, two per intent, in all six cultures: 336 blocks,
  8,641 pairs ([`../runs/llm/queries.txt`](../runs/llm/queries.txt)).
- **Runs.** [`../runs/llm/`](../runs/llm/), described in [`../runs/README.md`](../runs/README.md#llm-re-rankers).
- **Dates.** All runs were made between 2026-12-10 and 2026-12-11.

## Systems

| Run | Model | Reasoning effort | CLI | Wave |
|---|---|---|---|---|
| `haiku55low`, `haiku55med`, `haiku55high` | Claude Haiku 5.5 | low, medium, high | Claude Code | 1 |
| `sonnet55med` | Claude Sonnet 5.5 | medium | Claude Code | 1 |
| `gpt6lunalow`, `gpt6lunamed`, `gpt6lunahigh` | GPT-6 Luna | low, medium, high | Codex | 1 |
| `gpt61terramed` | GPT-6.1 Terra | medium | Codex | 1 |
| `haiku45med` | Claude Haiku 4.5 | medium | Claude Code | 2 |
| `sonnet46med` | Claude Sonnet 4.6 | medium | Claude Code | 2 |
| `gpt56lunamed` | GPT-5.6 Luna | medium | Codex | 2 |
| `gpt56terramed` | GPT-5.6 Terra | medium | Codex | 2 |

The paper's table shows the eight medium-effort runs; the other four are the effort variants of Haiku 5.5 and
GPT-6 Luna.

## How a run works

Each run has its own copy of the judging kit without any judge labels. The guideline
([`../judge/AGENT.md`](../judge/AGENT.md)), the sub-agent brief
([`../judge/subagent_brief.md`](../judge/subagent_brief.md)) and the record tool
([`../judge/tools/jt.py`](../judge/tools/jt.py)) in every run folder are identical to the released ones.

- [`harness/run_llm.py`](harness/run_llm.py) asks `jt.py` for the next block, starts one fresh non-interactive CLI
  session for it with the same four-line message a judge's sub-agent received, and closes the block when the
  session ends. It never assigns a label. [`harness/run_all.py`](harness/run_all.py) keeps one such process alive
  per run, and [`harness/status.py`](harness/status.py) prints the progress.
- **No web access.** Claude sessions have only the Read, Write and PowerShell tools, and PowerShell may only run the
  record command ([`harness/claude_settings.json`](harness/claude_settings.json) is the settings file of a run
  folder). Codex sessions run in a sandbox without network access, with web search, apps, plugins, the browser and
  sub-agents turned off.
- **Environment notes.** Claude sessions get one paragraph about the tool restriction appended to the system prompt
  (`CLAUDE_NOTE` in `run_llm.py`). The two second-wave Codex runs get the two lines in
  [`harness/AGENTS.md`](harness/AGENTS.md). Neither says anything about the judging criteria; the reasons are in
  `expectations.md`.
- **Audit.** For every block the runner logged the session's tool calls and how many of the block's images the
  session opened. The logs hold local paths and are not released. The image counts are in the table below. In the
  roughly 116,000 logged tool calls of the twelve runs (inputs logged up to 1,500 characters), none contains a web
  address or a web request, and none names the judges' labels or the evaluation files, which were not in the run
  folders. Sessions did make calls outside the protocol, such as other shell commands and scripts; they were
  logged, not analyzed further.

The scripts are the ones that were run, on Windows, and are released as a record of the conditions. They expect the
experiment folder to hold one sub-folder per run with the judging kit and the images inside.

## Results

nDCG@5 on the 336 blocks, with 95% confidence intervals from 2,000 bootstrap resamples of the 56 queries. "Images"
is the number of blocks, out of 336, in which the session opened every image of the block.

| Run | Opus nDCG@5 [95% CI] | GPT nDCG@5 | Refused pairs | Images |
|---|---|---:|---:|---:|
| `sonnet55med` | 0.825 [0.799, 0.850] | 0.851 | 0 | 335 |
| `gpt61terramed` | 0.743 [0.714, 0.772] | 0.886 | 0 | 336 |
| `sonnet46med` | 0.719 [0.686, 0.753] | 0.794 | 0 | 334 |
| `gpt56terramed` | 0.686 [0.652, 0.720] | 0.833 | 0 | 324 |
| `haiku55low` | 0.646 [0.603, 0.684] | 0.796 | 2 | 325 |
| `gpt6lunamed` | 0.645 [0.606, 0.684] | 0.781 | 0 | 323 |
| `gpt6lunahigh` | 0.642 [0.603, 0.681] | 0.803 | 0 | 326 |
| `haiku55high` | 0.628 [0.586, 0.668] | 0.789 | 3 | 335 |
| `haiku55med` | 0.626 [0.588, 0.662] | 0.792 | 1 | 322 |
| `gpt56lunamed` | 0.596 [0.554, 0.638] | 0.752 | 3 | 312 |
| `gpt6lunalow` | 0.574 [0.531, 0.617] | 0.717 | 52 | 291 |
| `haiku45med` | 0.566 [0.523, 0.610] | 0.730 | 6 | 321 |
| Qwen3-VL-Embedding-8B (4-bit), best embedding run | 0.588 [0.545, 0.630] | 0.787 | | |
| Random | 0.293 [0.264, 0.325] | 0.463 | | |
| Reference: the other judge's labels as a ranker | 0.641 [0.600, 0.679] | 0.867 | | |

The full output, with per-culture scores and all 17 baselines on the same queries, is in
[`results/summary.md`](results/summary.md).

### Expectations

| | Expectation | Outcome under Opus (primary) | Under GPT |
|---|---|---|---|
| E1 | A higher reasoning effort is at least as good (6 comparisons) | 2 as expected (GPT-6 Luna: medium and high above low), 4 not distinguished, none reversed | same |
| E2 | The higher tier is better (2 comparisons) | both as expected (+0.199, +0.099) | both as expected |
| E5 | The newer generation is better (4 comparisons) | all as expected (+0.049 to +0.106) | all as expected |
| E3 | Positive rank correlation with the public index, 8 configurations | Spearman +0.49 (+0.55 with the alternative index value) | +0.74 (+0.79) |
| E3b | The same at the level of models, 7 models | Spearman +0.89 | +0.93 |
| E4 | Every run is below the other judge's labels used as a ranker | not met: 7 of 12 runs are at or above 0.641 | 1 of 12 is above 0.867 |

Tests are paired t-tests on per-query means with Holm correction within each family at 0.05.

## Reproducing the numbers

```bash
python eval/evaluate.py runs/llm/*.run.gz runs/qwen3vl_8b_it_q4.run.gz --queries runs/llm/queries.txt
python llm_rerank/score_llm.py --check
```

[`score_llm.py`](score_llm.py) prints the tables of `results/summary.md` from the released runs, adds the agreement
of each run's labels with the two judges, and with `--check` compares every score with `results/summary.json` (the
difference is zero). The original script read the label records of the run folders;
[`../release_tools/export_llm_runs.py`](../release_tools/export_llm_runs.py) turned those records into the runs.

## What to keep in mind

- The re-rankers belong to the same model families as the judges (Claude Opus 5.5 and GPT-6.1 Sol) and use the
  judges' guideline. Each judge ranks the top model of its own family first, so the scores may partly reflect
  affinity between judge and model. Compare across families: under Opus the best GPT model scores 0.743, and under
  GPT the best Claude model scores 0.851, against 0.588 and 0.787 for the best embedding model.
- Only 56 of the 280 queries are covered, so the confidence intervals are wider than in the main table.
- The model name inside a label record was written by the session itself and is not reliable (the list after the
  tables of `results/summary.md` shows the variants); the run name is.
- Two pilot blocks were run before the audit was complete and were kept: in the first block of `gpt6lunamed` the
  number of opened images was not recorded, and in the first block of `gpt56terramed` the model viewed the 30 images
  as three contact sheets. Both count as blocks without every image opened in the table above.
- The rationales the models wrote for each pair are not part of the release.

## Files

```
expectations.md         expectations and decision rules, written before the runs (Korean original, unchanged)
score_llm.py            scoring from the released runs
results/summary.md      output of the original scoring script (2026-12-11)
results/summary.json    the same scores in JSON
harness/run_llm.py      runner: one CLI session per block, with the audit
harness/run_all.py      supervisor that restarts runners
harness/status.py       progress report
harness/claude_settings.json   project settings of a Claude run folder
harness/AGENTS.md       environment note of the two second-wave Codex runs (Korean)
```
