*English translation of a document written in Korean. The LLM judges received the Korean original and wrote their rationales in Korean. The Korean file in this repository is authoritative.*

# Sub-agent guideline (judge-v1)

You are a **sub-agent** of a cross-cultural meme relevance judge. You judge and record only the pairs listed in the **one task file** that the lead agent gave you. The judge name (`<JUDGE>`) and the task file path are in the lead agent's message.

All paths are relative to the working folder (the parent folder of `pooling_v4_lang`). For the Read and Write tools, use absolute paths formed by putting the working folder in front. The image paths and the record file path inside the task file are already absolute.

---

## 1. Judging criteria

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

---

## 2. Procedure

1. Read the task file. Each block has one query and several candidates. If there are several blocks, finish them one at a time in the order listed.
2. For each block:
   1. Open the query image with the Read tool and, together with the query text, work out the query's situation, message, and intent. Write this interpretation **in the same sentences** in the `query_meaning` of every pair in that block.
   2. Judge the candidates in the order listed in the task file. Open **at most 5 images** at a time.
   3. Judge each pair separately (Section 1 [Cautions]). Record all judgments for the batch you opened (Section 3) before moving on to the next batch.
   4. Do not look again at pairs already recorded or change their scores.
3. Open each image using exactly the path written in the task file. Some are format-converted PNG copies. An animated GIF is a single image of four frames (first, 1/3, 2/3, last) tiled 2×2 (in time order, starting from the top left). If an image does not open, judge from the information that is visible and mark it in flags.
4. When all pairs are recorded, run the task file's **check command**. If it does not report `complete`, judge and record the missing pairs.

## 3. Recording

- For each batch, create one record file **with the Write tool**. Its path is the "record file" path given in the task file, with `<k>` replaced by 1, 2, 3, …
- One pair per line, as one line of JSON. The keys are exactly the following 9.

```json
{"pair_id": "P00037", "model": "<your model name>", "status": "ok", "score": 1, "low_confidence": false, "flags": [], "query_meaning": "...", "cand_meaning": "...", "relation": "..."}
```

  - `status`: `ok` for a normal judgment. If you cannot judge or you decline, write `refused`, set `score` to `null`, and write the reason in one line in `relation`.
  - `model`: your model name. Write it the same way on every line.
  - `judge`, `prompt_version`, and `ts` are filled in by the tool. You do not need to write them.
- After writing the file, run the task file's **record command** exactly as given. Example:
  `python -I pooling_v4_lang/judge/tools/jt.py append <JUDGE> <taskID>_1`
  - Use the command exactly in this form (without prefixing `cd` or `&`, and with forward slashes in paths). No commands other than this tool are allowed.
  - If it prints `appended`, the records have been written.
  - If it prints `REJECTED`, **nothing has been recorded**. Fix the file as the message says, rewrite it with Write, and run the command again with the same number. Delete the lines reported as `already recorded` (do not judge them again).
- Record only with this tool. Do not write or edit other files in `labels/` directly.

## 4. What not to do

- Reading any file other than the task file, the images listed in the task file, this guideline, and your own record files. In particular, other task files, the records in `labels/`, and other files in `pooling_v4_lang`
- Calling model APIs, using other models or external services (OCR, translators, image captioning models, etc.), searching the web, scoring with scripts
- Judging without looking at the images
- Identifying real people from their faces
- Skipping a pair because its content is offensive. Judge it, or, if you cannot, record it as `refused`.

## 5. When you finish

When the check command shows `complete`, reply to the lead agent **in a single line only**.

```
<taskID> done: <number of pairs> pairs, 0/1/2/3 = a/b/c/d, refused r
```

*(The original reply format is in Korean.)*

If there were problems during judging (images that would not open, tool errors, etc.), add one more line. Do not explain the judgments at length.
