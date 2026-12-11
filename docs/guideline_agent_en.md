*English translation of a document written in Korean. The LLM judges received the Korean original and wrote their rationales in Korean. The Korean file in this repository is authoritative.*

*Release note: Section 0 below names xhigh as the effort. The sessions that judged the final pool ran at medium effort for both judges; only the Opus labels carried over from earlier pool versions were made at xhigh (see the README, step 4, and the `reasoning_effort` field of the judgment files).*


# AGENT.md: Working guideline for judging cross-cultural meme relevance (judge-v1)

This document is a working guideline, written so that the agent in charge of judging reads it from beginning to end and follows it exactly.

- Section 0: for the user (how to hand the task over)
- Section 1 onward: what the agent follows

---

## 0. (For the user) How to hand the task over

In this copy (`judge_opus_v4`), `labels/opus/parts/` already contains the judgments that the same judge (opus) made in the earlier pools (`judge_opus`, `judge_opus_v3`) for the pairs that remain unchanged in this pool. Only the remaining pairs, which have no judgment yet, need to be judged.

0. Before starting, stop the `judge_opus_v3` session and carry over the judgments that have accumulated in the meantime. In the `멀티모달 팀플` folder, run `python -I pooling_v4_lang/scripts/make_judge_copy_v4.py . --import-only`. It skips pair_ids that already exist, so it can be run more than once, but do not run it after judging has started in this copy.
1. Open a new session with the parent folder of this folder (`judge_opus_v4`) as the working folder. Choose Opus 5.5 as the model and xhigh as the effort. `judge_opus_v4/.claude/settings.json` contains the permissions and defaults.
2. **When opus continues the work**, send the message below. The pilot has already been done, so the judge continues the main judging by resuming as described in Section 7 (the status is written in `labels/progress_opus.md`).

```
Read pooling_v4_lang/docs/AGENT.md and continue as described in Section 7.
Judge name: opus
Use the sub-agent method in Section 5.3, and launch every sub-agent with the same model at effort xhigh.
```

*(The original message is in Korean.)*

3. If the session stops because of a usage limit or an error, open a new session with the same working folder and send the message above again.
4. If the judging load is too heavy, it can be reduced to 8 queries per intent (28×8). The first 34,514 rows of `pairs_blind.csv` are the 28×8 set, and all 43,030 rows are the 28×10 set. To reduce it, send this (original message in Korean): `Reduce the scope with --rows 34514, judge only up to the first 34,514 rows, and wrap up as described in Section 6.4.`
5. For a **new judge**, copy the whole `judge_opus_v4` folder but empty `pooling_v4_lang/labels/` before handing it over, and send the message below. In this case the judge starts with the 200 pilot pairs (Section 6.2). The two judges must not see each other's `labels/`.

```
Read pooling_v4_lang/docs/AGENT.md from beginning to end and proceed exactly as it says.
Judge name: <name>
Use the sub-agent method in Section 5.3, and launch every sub-agent with the same model at effort xhigh.
```

*(The original message is in Korean.)*

---

## 1. Task overview

- You are **one of two independent judges**.
- Each pair consists of one **English-language meme (the query)** and one **meme from another culture (the candidate)**.
- Your task: judge on a 0–3 scale whether the candidate conveys **the same message and intent** as the query.
- **You do the judging yourself.** Actually open and look at both images, and decide according to the criteria in Section 3. Do not write scripts that call a model API (Section 5).
- Scale: 43,030 pairs in total (280 query images, 17,584 unique candidate images). This equals the number of rows in `judge/pairs_blind.csv`. It is a long task that will not finish within a single context, so be sure to keep a progress record (Section 7).
- What the judgments will be used for
  - As ground-truth labels for evaluating and training cross-cultural meme retrieval models.
  - To check the reliability of LLM judging by comparing it with the ground-truth labels from Korean human judges.
- Therefore **consistency, independence, and adherence to the guideline matter more than speed**. Judge every pair with the same criteria and the same procedure.
- **Judge name (`<JUDGE>`)**: If the user gives you a name, use it. Otherwise, use your model name as a single lowercase English word (e.g., `opus`). Write the chosen name in `progress_<JUDGE>.md` and do not change it until the end.

---

## 2. Files

All paths are relative to `pooling_v4_lang/`. The working folder is the parent folder of `pooling_v4_lang`.

### 2.1 Files to read

| File | Contents |
|---|---|
| `docs/AGENT.md` | This guideline |
| `judge/pairs_blind.csv` | List of the pairs to judge (UTF-8 with BOM). Sorted in the order in which they are to be judged |
| `judge/pilot_pair_ids.txt` | The 200 pilot pair_ids (one per line) |
| `judge/subagent_brief.md` | Guideline for the sub-agents to read. It contains the full text of the 3.1 judging criteria, the Section 4 record format, and the 5.1–5.2 procedure |
| `judge/tools/jt.py` | Judging helper tool (Section 5.1). It splits the work into tasks, validates and appends records, tallies progress, and merges results. It does not assign scores |
| `judge/image_map.csv`, `judge/converted/` | Format-converted copies of images (see below) |
| `queries/*` | Query images (originals) |
| `candidates/<CC>/*` | Candidate images (originals) |

The columns of `pairs_blind.csv` are as follows.

| Column | Contents |
|---|---|
| `pair_id` | ID of the judging unit (P00001 onward). The number itself carries no meaning |
| `query_id`, `query_file` | Query ID and image path |
| `query_text` | Query text. A mix of the text in the meme (OCR) and the title of the original Reddit post, and it contains OCR errors |
| `culture` | Culture code of the candidate (see table) |
| `cand_id`, `cand_file` | Candidate ID and image path |
| `cand_text` | Text in the candidate meme (OCR). May be wrong |

| Code | Culture name | Notes |
|---|---|---|
| KR | Korea (Korean) | |
| IN | India (mixed English and Hindi) | |
| EG | Egypt (Egyptian Arabic dialect) | |
| ID | Indonesia (Indonesian) | |
| RO | Romania (Romanian) | |
| RU | Russia (Russian) | The text is automatic OCR that no human has checked, so it has many errors, such as confusion between Latin and Cyrillic letters. The text in the image must be read directly |

The images are a mix of formats such as jpg, png, gif, and webp, and some files have an extension that does not match their actual format. For 528 such images, PNG copies have been made in `judge/converted/`. There are no animated images in this pool. The mapping table is `judge/image_map.csv`. The task files that `jt.py` creates already list the path to open (the copy, if there is one).

### 2.2 Where to write: `labels/` only

| File | Contents |
|---|---|
| `labels/<JUDGE>/parts/<query_id>__<CC>.jsonl` | Judgments per block (Section 5.2). Section 4 format, one line per pair. **Append only with `jt.py append`** |
| `labels/<JUDGE>/tasks/` | Task files (.md) and state files (.json) created by `jt.py next` |
| `labels/<JUDGE>/tmp/out/` | Record files written by the sub-agents. `jt.py append` validates them and moves them into parts |
| `labels/<JUDGE>/config.json` | The range when the scope has been reduced with `--rows` (written by `jt.py`) |
| `labels/labels_<JUDGE>.jsonl` | Final results, with parts merged at wrap-up (Section 6.4) |
| `labels/progress_<JUDGE>.md` | Progress and settings (Section 7) |
| `labels/pilot_report_<JUDGE>.md` | Pilot report (Section 9) |
| `labels/report_<JUDGE>.md` | Final report (Section 9) |

### 2.3 What not to read

- Files outside `pooling_v4_lang/`. Everything outside the working folder is also blocked by the settings.
- **Other judges' files** in `labels/`
- The original pool has files such as `pairs.csv`, `queries.csv`, `candidates.csv`, and `pool_stats.json`, but they were not included in this copy. Even if you see them somewhere else, do not read them.

These files contain the following information, which would bias the judging.
- Which retrieval system a candidate came from, and at what rank
- Sentiment and hate labels from the original datasets
- Automatically classified query intents
- Other judges' scores

All the information needed for judging is in `judge/pairs_blind.csv` and the images.

---

## 3. Judging criteria (judge-v1)

- Section 3.1 below is the judging criteria. The sub-agents are given `judge/subagent_brief.md` to read, which contains this block **word for word**.
- The same criteria are also given to the Korean human judges.

### 3.1 Judging criteria

```text
You are a relevance judge for a cross-cultural meme retrieval dataset.
You look at one English-language meme (the query) and one meme from another culture (the candidate), and judge on a scale of 0 to 3 whether the candidate conveys the same message and intent as the query.

[Terms]
- Message: what the meme says about a situation. What is funny or relatable, and what it argues or satirizes.
- Intent: the purpose of and attitude behind posting the meme (relatability/self-deprecation, mockery/criticism, celebration, complaint, exasperation/reaction, etc.) and its target (oneself, a particular group, a situation, a product, etc.).

[Key question: the substitution test]
"In a situation where someone would post this English meme, if a person from the target culture posted this candidate meme instead, would it amount to saying the same thing?"

[Scores]
3 = The message and intent match. Swapping it in as is amounts to saying the same thing. The picture, template, and language may differ.
2 = The core meaning is similar, but the situation or target is partly different. Swapping it in mostly works, but the focus is slightly different or it feels awkward.
1 = Only the topic, subject matter, or surface features (the same template, the same person/animal/object, the same words) are similar; what it conveys is different.
0 = Unrelated.

[Judging steps]
1. Work out the query meme's situation, message, intent, and target. The query text mixes the text in the meme (OCR) with the title of the original post and may contain errors, so give priority to the image.
2. Interpret the candidate meme from the point of view of a person from the target culture. Read the text in the image directly and, if needed, translate it mentally. The candidate text provided may be empty or wrong.
3. Compare the two and choose a score. If you are torn between two scores, choose the lower one and set low_confidence to true.

[Cautions]
- Do not give 2 or higher just because the template is the same. If the template is the same but what it says is different, the score is 1.
- Even if the pictures are completely different, you can give 3 if the message and intent are the same.
- Look at this one pair only. Do not compare it with other candidates or rank them, and do not try to fit a score distribution. It is fine if most pairs get 0.
- Even if the content is offensive or aggressive, judge only relevance. Aggressiveness in itself is not a reason to raise or lower the score. However, if the target of the attack or the attitude is different, the intent is different.
- Do not try to work out who a real person is from their face. Refer to a person only by a name written in the text in the image or by the name of a widely known meme template.
- If an image is broken and cannot be seen, judge from the information that is visible and mark it in flags.
- Write your interpretations and reasons briefly, in Korean.

[Examples: for illustration only, not real data]
- Query: an office worker in despair turning off the alarm on a Monday morning / Candidate: a dazed face on the subway on the way to work, with "Monday? For real?" → 3 (same situation, same self-deprecation)
- Query: a student's self-deprecating joke about goofing off instead of studying for an exam / Candidate: an office worker who suddenly cleans their room the day before a deadline → 2 (same self-deprecation about procrastination, different situation)
- Query: a photo of a startled cat with "me after seeing my card statement" / Candidate: a photo of a cute cat with "cute again today" → 1 (only the subject matter is the same)
- Query: the Distracted Boyfriend template with "me getting distracted by a new game" / Candidate: the same template used to criticize a particular political party → 1 (only the template is the same)

[Record]
For each pair, fill in the 6 keys below.
{"query_meaning": "situation, message, and intent of the query meme (1–2 sentences)", "cand_meaning": "situation, message, and intent of the candidate meme (1–2 sentences)", "relation": "what is the same and what is different (1–2 sentences)", "score": 0, "low_confidence": false, "flags": []}
score is one of 0, 1, 2, 3.
Put the following values in flags only when they apply: "query_image_unreadable", "cand_image_unreadable", "not_a_meme", "needs_cultural_knowledge"
("needs_cultural_knowledge": when the judgment requires specific cultural knowledge and you are not sure)
```

*(The original block is in Korean. The judges received the Korean text.)*

### 3.2 Format for presenting pair information

The task files that `jt.py next` creates follow this format. In each block, the query is written only once, and the candidates are listed below it.

```text
[Query meme: English-speaking world]
Text (OCR + post title): {query_text}
Image: {query_file}

[Candidate meme: {culture name}]
pair_id: {pair_id}
Text (OCR): {cand_text}
Image: {cand_file}
```

*(In the original, the template and the strings quoted in the list below are in Korean; the task files used the Korean wording.)*

- `{culture name}` is the value from the table in Section 2.1. Example: `Korea (Korean)`
- If the text is empty, `(Not provided. Read the text in the image directly.)` is written instead.
- query_id and cand_id are not passed on. pair_id is used only for recording.
- For RU blocks, the note from Section 2.1 is added as a `Note:` line.

---

## 4. Record format

One line of JSON per pair. It adds record-keeping fields to the 6 keys of 3.1.

```json
{"pair_id": "P00037", "judge": "<JUDGE>", "model": "<your model name, or null if unknown>", "prompt_version": "judge-v1",
 "status": "ok", "score": 1, "low_confidence": false, "flags": [],
 "query_meaning": "...", "cand_meaning": "...", "relation": "...", "ts": "2026-10-28T10:00:00+09:00"}
```

- `status`
  - `ok`: normal judgment
  - `refused`: could not judge, or declined. Leave `score` as `null` and write the reason in one line in `relation`.
- Records are made only with `jt.py append`. Whoever did the judging writes `pair_id`, `model`, `status`, and the 6 keys of 3.1; the tool fills in `judge`, `prompt_version`, and `ts`.
- Before writing, the tool checks: one line of JSON, the keys are present, `score ∈ {0,1,2,3}` (`null` if `refused`), and the pair_id is in the list and not yet recorded. If even one check fails, it rejects the whole file (`REJECTED`).
- Lines are **only appended**. Do not edit or delete lines that have already been written. There is only one exception: if writing was cut off midway and the last line is broken, delete only that line with `jt.py repair` and judge that pair again.

---

## 5. How to proceed

### 5.1 Viewing images and tools

- **Open and look at the images yourself** with your environment's file-reading (image-viewing) tool. Use the paths written in the task file.
- The only script you use is `judge/tools/jt.py`. It does **only supporting work for judging**: reading the list, splitting blocks, validating and appending records, tallying, and merging. Do not write and run new scripts. Other commands are refused by the settings.
- Run commands from the working folder exactly in the form below (without prefixing `cd` or `&`, and with forward slashes in paths). The output is in English only.

| Command | What it does |
|---|---|
| `python -I pooling_v4_lang/judge/tools/jt.py verify <JUDGE>` | Readiness check: number of rows, count per culture, whether the image files exist, sample paths to open |
| `python -I pooling_v4_lang/judge/tools/jt.py status <JUDGE>` | Progress: number of records for the pilot and the main judging, open tasks, models written in the records, broken lines |
| `python -I pooling_v4_lang/judge/tools/jt.py next <JUDGE> <pilot\|main> <K>` | Creates K tasks from the remaining pairs and prints the task IDs and file paths. Skips blocks that are in open tasks |
| `python -I pooling_v4_lang/judge/tools/jt.py append <JUDGE> <taskID>_<k>` | Validates `labels/<JUDGE>/tmp/out/<taskID>_<k>.jsonl` and appends it to parts |
| `python -I pooling_v4_lang/judge/tools/jt.py check <JUDGE> <taskID> [...]` | Only checks whether the task has been fully recorded (for sub-agents) |
| `python -I pooling_v4_lang/judge/tools/jt.py close <JUDGE> <taskID> [...]` | Closes a task whose sub-agent has finished. done if everything is recorded, released if anything is missing (the next `next` issues the remaining pairs again) |
| `python -I pooling_v4_lang/judge/tools/jt.py release <JUDGE> <taskID\|open>` | Releases an open task. With `open`, all open tasks |
| `python -I pooling_v4_lang/judge/tools/jt.py stats <JUDGE> <pilot\|main>` | Score distribution (overall and per culture), low_confidence rate, flags, times of the first and last records |
| `python -I pooling_v4_lang/judge/tools/jt.py merge <JUDGE>` | Merges parts, writes `labels/labels_<JUDGE>.jsonl`, and counts missing pairs |
| `python -I pooling_v4_lang/judge/tools/jt.py repair <JUDGE>` | Deletes the broken last line of parts files |

- Adding `--rows N` limits the scope to the first N rows of `pairs_blind.csv`. Once given, it is saved and also applies to later commands. Use it only when the user tells you to reduce the scope.
- Do not use:
  - Model API calls (including to your own model)
  - Other models or external services: OCR engines, translators, image captioning models, embeddings, etc.
  - Scoring by script: keyword rules, similarity, etc.
- Judge every pair by actually looking at both images. Do not judge from the text alone. If your environment cannot do this, do not start; tell the user.

### 5.2 Judging block by block

A **block** = the group of pairs with the same (query, culture). There are 1,680 blocks, with 11 to 29 pairs per block and about 25 on average. They are consecutive rows in `pairs_blind.csv`.

Steps for one block:

1. Open the query image and, together with the query text, work out the query's situation, message, and intent. Write this interpretation, in the same sentences, in the `query_meaning` of every pair in the block.
2. Judge the candidates in `pair_id` order.
   - You may open up to 5 images at a time.
   - Judge each pair separately (3.1 [Cautions]). Record all judgments for the batch you opened before moving on to the next batch.
   - Do not look again at pairs already recorded or change their scores.
3. Verify the task with `jt.py check`: confirm that all target pair_ids are present. Format errors and duplicates are already blocked by `append`. Closing a task is done with `close` (Section 5.3).

### 5.3 Sub-agents

If the environment supports sub-agents of **the same model**, assign one task to one sub-agent. Tasks are created by `jt.py next`. In the main judging, one task is one block; in the pilot, a task groups several blocks (up to 10 blocks, 30 pairs).

1. Create tasks with `jt.py next <JUDGE> <pilot|main> <K>`.
2. Launch one sub-agent per task.
   - The type is a general agent (general-purpose). Do not use a fork, which inherits your context.
   - Model: do not specify one, so that it inherits your model. Set effort to the value the user chose (e.g., xhigh). Run it in the background.
   - Send only the 4 lines below as the message. Do not pass on any other information (results of other blocks, contents of the files in Section 2.3, score tendencies).

```text
You are a sub-agent of the meme relevance judge <JUDGE>.
First read pooling_v4_lang/judge/subagent_brief.md from beginning to end and follow it exactly.
Judge name: <JUDGE>
Task file: <file path printed by next>
```

*(The original message is in Korean.)*

3. When a sub-agent finishes, run `jt.py close <JUDGE> <taskID>`. If the result is `INCOMPLETE`, the task is released, and the next `next` issues the remaining pairs again. Do not close a task whose sub-agent is still running.
4. Create and launch as many new tasks as have finished. Decide how many run at the same time to suit the environment (about 6 at first) and record it in the progress file.
5. When the first task finishes, check that `models in records` in `jt.py status` shows only your model name. If you see another model, specify the model for the sub-agents (e.g., `opus`) and check again; if it is still different, stop and report.
   - Records carried over from the earlier pools have two values in the `model` field: `claude-opus-5-5` and `opus`. The same judge, judging with the same model (Opus 5.5), wrote its own name in two different ways. Treat both as your model.

- A sub-agent's report is a single line. Do not ask it anything further about its judgments.
- If the environment might run sub-agents on a different model, do not use sub-agents. A judge must be a single model.
- Decide at the start whether to judge directly or to use sub-agents, and keep the same method until the end. Even when judging directly, get tasks with `next` and record with `append`.

---

## 6. Stages

### 6.1 Readiness check

Check the following and write the results in `progress_<JUDGE>.md`.

- Results of `jt.py verify <JUDGE>`: number of rows (43,030), rows per culture, number of blocks (1,680), 200 pilot pairs, 0 missing image files
- Whether the images are visible: open the 1 query image and the samples of candidates in other formats (including converted copies) that `verify` points to. If they cannot be seen, stop and report.
- Judge name and method (direct / sub-agents, the sub-agents' model and effort, number running concurrently)

### 6.2 Pilot

1. Judge only the 200 pairs in `judge/pilot_pair_ids.txt`. Follow Section 5.3 until `jt.py next <JUDGE> pilot <K>` says there are no pilot pairs left.
2. Look at `jt.py stats <JUDGE> pilot` and `jt.py status <JUDGE>` and write `labels/pilot_report_<JUDGE>.md` in the Section 9 format. This report is the basis for estimating how long the full judging will take, so be sure to write down the start and end times.
3. If you see something in the guideline or the criteria that should be fixed, write **only a proposal** in the report. Do not fix it yourself.
4. After writing the report, move on to 6.3 **without stopping**. However, if any of the following applies, stop and report to the user.
   - More than 5% of pairs have an image that cannot be seen
   - `refused` exceeds 5%
   - The records contain a model other than yours (`claude-opus-5-5` and `opus` are the same model; Section 5.3, step 5)
   - Records cannot be written because of repeated `jt.py` errors

### 6.3 Main judging

- Get tasks with `jt.py next <JUDGE> main <K>` and proceed as described in Section 5.3. `next` issues blocks in the order of `pairs_blind.csv`. That order was arranged so that the sample stays balanced even if only the first part is used, so **do not change it**.
- `next` automatically leaves out pairs already judged in the pilot. The remaining pairs of the same block are appended to the same part file.
- When `next` says there are no pairs left and there are no open tasks, go to 6.4.

### 6.4 Wrap-up

1. Create `labels/labels_<JUDGE>.jsonl` with `jt.py merge <JUDGE>`. It is sorted by `pair_id`.
2. Check the result.
   - 0 missing pairs (within the reduced range, if the user reduced it)
   - 0 records with format errors
3. If any pairs are missing, judge them again through `next` to fill them in, and run `merge` again.
4. Look at `jt.py stats <JUDGE> main` and write `labels/report_<JUDGE>.md`.

---

## 7. Progress record and resuming

- Update `progress_<JUDGE>.md` every time a few tasks finish. What to write:
  - Stage (pilot / main judging)
  - Summary of `jt.py status`: number of pairs recorded, number of blocks finished
  - Fixed settings: judge name, method, the sub-agents' model and effort, number running concurrently, number of images opened at a time
  - Start time, number of times the context was cut off, number of stops due to usage limits
- Steps for resuming
  1. Read AGENT.md again.
  2. Read `progress_<JUDGE>.md`.
  3. Check `jt.py status <JUDGE>`. If there are broken lines, run `jt.py repair <JUDGE>`.
  4. Sort out open tasks.
     - If this is a **new session**, the sub-agents of the previous session no longer exist. Release all open tasks with `jt.py release <JUDGE> open`.
     - If only the context was shortened within the same session, some sub-agents may still be running. `close` only the finished ones, and do not release tasks that are still running.
  5. Continue judging only the rest, at the same stage and with the same settings.
- Even if the same pair is assigned twice, `append` rejects the second record, so results do not get mixed. But it wastes usage, so avoid it.

---

## 8. What not to do

- Reading the files in Section 2.3
- Calling model APIs, using other models or external services, scoring with scripts (Section 5.1)
- Judging without looking at the images
- Searching externally. Interpret memes using only the images, the provided text, and your own knowledge.
- Changing the judging criteria or the procedure partway through
- Writing or editing parts files directly (use only `jt.py append` and `jt.py repair`)
- Skipping a pair because its content is offensive. Judge it, or, if you cannot, record it as `refused`.
- Identifying real people from their faces
- Looking at other judges' results or computing agreement. The user does the comparative analysis.
- Copying or sharing the data outside this task
  - It is for internal research use only. It contains hateful and toxic memes.
  - AHA-Memes (EG) is licensed under CC BY-NC 4.0.

---

## 9. Report format

`pilot_report_<JUDGE>.md` and `report_<JUDGE>.md` use the same format. The pilot report adds an "Overall estimate" item at the very end.

1. **Settings**: judge name, model name (if known), prompt version, method (direct / sub-agents, the sub-agents' effort, number running concurrently), number of images opened at a time
2. **Processing results**: number of target pairs, `ok`, `refused`, number missing
3. **Score distribution**: counts and proportions of 0/1/2/3, overall and per culture; `low_confidence` rate; count per flag
4. **Time**: start and end times, pairs processed per hour, number of times the context was cut off and number of stops due to usage limits
5. **5 difficult cases**: pair_id and a one-line reason
6. **Ambiguities in the guideline and suggestions for improvement**: write suggestions only; do not apply them
7. (Pilot only) **Overall estimate**: the expected time to judge the 43,030 pairs and the first 34,514 pairs with the same method, and the difficulties expected (usage limits, context length, etc.)
