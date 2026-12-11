# Russian OCR texts

The Russian corpus comes from the Toxic Memes Detection Dataset (RUToxicMemes; Raikovskaia, Rakhimzhanov and
Rogachev, Zenodo 2023, doi:10.5281/zenodo.8302963), which has images and toxicity labels but no text.
[`russian_memes_ocr.csv`](russian_memes_ocr.csv) holds the in-image text that we extracted from all 6,507 images
with PaddleOCR on 2026-10-31. The texts were not translated or corrected, and the output was not reviewed by hand.

## How the texts were made

**Engine.** PaddleOCR 3.3.2 (Cui et al., *PaddleOCR 3.0 Technical Report*, arXiv:2507.05595) with PaddlePaddle
3.2.2, run locally on 4 CPU threads with MKL-DNN enabled.

| Step | Model and settings |
|---|---|
| Input | each image, opened from its dataset path, converted to RGB and passed in BGR channel order |
| Text detection | `PP-OCRv5_mobile_det`; longer side of the detection input capped at 1,280 px; detection threshold 0.3, box threshold 0.5, unclip ratio 1.5 |
| Text recognition | `eslav_PP-OCRv5_mobile_rec` (East Slavic); batch size 8; score threshold 0.0, so strings with low scores are kept |
| Not used | document orientation classification, document unwarping, text-line orientation |
| Output | the recognized region strings in the order the engine returned them, joined by line breaks |

Nothing was translated, spell-corrected or post-edited with an LLM. Each image's result was saved as soon as it was
done, so an interrupted run could resume without redoing finished images.

**Choosing the engine.** Before the full run, we read the same 100 images with PaddleOCR and with EasyOCR 1.7.2
(languages `ru` and `en`). The sample was stratified by aspect ratio (above 1.6, below 0.65, in between), longer
side (up to 600 px, above 600 px) and toxicity label: up to two images per stratum, then a random fill without
replacement (seed 20261031). Both engines found text in 99 of the 100 images. Their summed per-image times were
97.6 s for PaddleOCR and 346.1 s for EasyOCR; the end of the EasyOCR pass overlapped with the full PaddleOCR run.
We compared both outputs with the images, with AI assistance, for 24 images: the 12 with the lowest PaddleOCR mean
confidence and 12 others drawn at random. PaddleOCR kept the main text better in several of them (e.g., image IDs
592, 1145, 2256 and 2294), so we used it for the full run. The same check found PaddleOCR errors: in image 1308 it
read Cyrillic `Я` as Latin `R`, and in image 3798 it mixed up the order of the bottom-left and bottom-right texts.
This was a qualitative check; we did not measure character or word error rates against human transcriptions.

**Full run.** The 100 pilot results, made with the same settings, were reused, and the remaining 6,407 images were
processed. 6,464 images gave at least one character and 43 gave none; the empty rows are kept. Checked against the
dataset's `labels.csv`, no ID is missing, no path or toxicity label differs, and no image failed. The summed
per-image time was 1 h 38 min 52 s (0.912 s per image), excluding installation and model setup.

## Use in the collection

[`pooling/scripts/add_ru_ocr.py`](../scripts/add_ru_ocr.py) joins the file to the Russian corpus by `image_path`
(`meta.orig` in the corpus file), checks the join with `is_toxic`, and uses `ocr_text` with runs of whitespace
collapsed to one space. The language-text filter then treats this text like the other datasets' text. For Russian,
the evidence is at least two Cyrillic letters, so other Cyrillic-script languages such as Ukrainian are not told
apart. Memes whose evidence came only from our separate EasyOCR pass, or was borderline, were checked visually.
EasyOCR served only as language evidence; the candidate text is always the text in this file.

The 43 memes with empty text are removed (`empty_text` in [`data/corpus.csv`](../../data/corpus.csv)), and 6,358 of
the 6,507 memes stay in the corpus. Of these, 3,043 occur in the 7,346 judged Russian pairs.

## Columns

| Column | Content |
|---|---|
| `image_id` | image ID from the first, unnamed column of the dataset's `labels.csv` |
| `image_path` | image path relative to the dataset's `data` folder, e.g. `images/0.jpg` |
| `is_toxic` | the dataset's toxicity label (1 toxic, 0 non-toxic); kept to check the join |
| `ocr_text` | the text used downstream; identical to `ocr_text_raw` in this file |
| `ocr_text_raw` | the text of the detected regions, joined by line breaks |
| `mean_confidence` | the OCR model's region scores averaged with character-count weights (0–1; empty when no region was found) |
| `min_confidence` | the lowest region score (0–1; empty when no region was found) |
| `detected_regions` | number of detected text regions (0 for 36 images) |
| `review_status` | `needs_review` (4,171 images) when any check below fired, otherwise `automatic_unreviewed` (2,336) |
| `review_flags` | the checks that fired, separated by `;` |

The checks, with the number of images flagged:

| Flag | Condition | Images |
|---|---|---:|
| `empty_text` | the text is empty after trimming | 43 |
| `low_confidence_region` | some region scored below 0.8 | 3,337 |
| `low_mean_confidence` | the weighted mean score is below 0.9 | 1,591 |
| `very_short_text` | the text has fewer than 3 characters | 10 |
| `latin_and_cyrillic_present` | the text contains both Latin and Cyrillic letters | 2,900 |
| `mixed_scripts_in_word` | one word mixes Latin and Cyrillic letters (e.g. `A` and `А`) | 1,158 |
| `isolated_single_character` | a region's text is a single letter or digit | 1,098 |
| `possible_multiple_columns` | side-by-side regions at the same height and far apart, whose reading order may be mixed | 1,642 |

The 4,171 flagged images are the first ones to compare with their images in a manual check, which has not been
done. A flag is not an error: memes that really mix Russian and English text, for example, are flagged too. Scores
are the OCR model's own confidence, not measured accuracy.

**Format.** UTF-8 with a byte-order mark. Records end with CRLF, and line breaks inside texts are LF. The file is
stored byte for byte as produced (SHA-256 `2ccc61d5071a12d5ab27a50be776faa3b7b0f81e3a23a75ca0df3400c37bceb6`).

**License.** The file is derived from the Toxic Memes Detection Dataset and is released under that dataset's
license, CC BY 4.0 (<https://creativecommons.org/licenses/by/4.0/>). Change made: the texts were extracted from the
images with PaddleOCR. Cite the dataset when you use the file.
