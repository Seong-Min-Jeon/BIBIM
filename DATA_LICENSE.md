# Data license

The annotations created for this collection are released under the
**Creative Commons Attribution-NonCommercial 4.0 International license (CC BY-NC 4.0)**,
<https://creativecommons.org/licenses/by-nc/4.0/>. They comprise the query and corpus lists, the pool, the relevance
labels and rationales, the human labels, the filtering decisions and the baseline runs. The non-commercial
condition follows the most restrictive terms among the source datasets (AHA-Memes, and Memotion 3's terms of use).

The memes themselves (images and their texts) are **not** redistributed. They belong to the source datasets below
and remain under their licenses and terms of use. The rationales and the notes of the manual filtering decisions
describe the memes and may quote short pieces of their text.

Two files are exceptions.

- [`pooling/ru_ocr/russian_memes_ocr.csv`](pooling/ru_ocr/README.md) is our automatic OCR of the Russian memes,
  whose dataset has no text. It is derived from the Toxic Memes Detection Dataset: the texts were extracted from its
  images without correction, and the `image_id`, `image_path` and `is_toxic` columns come from its label file. The
  file is released under that dataset's license, CC BY 4.0; cite the dataset when you use it.
- [`human_eval/new_translations.csv`](human_eval/new_translations.csv) holds, for five query memes of the
  human-validation sample, a transcription of the meme's text and post title with short descriptions of its
  pictures, a Korean translation and an explanation. An LLM assistant wrote them from the images when the sample was
  prepared. The memes come from MemeMatch, which is distributed under CC BY 4.0; cite that dataset when you use
  the transcriptions. The translations and explanations are annotations of this collection.

| Used for | Dataset | Reference | Where to obtain | License or terms, as stated by the distributor |
|---|---|---|---|---|
| Queries | MemeMatch (Reddit part) | Le et al., ICWSM 2026, doi:10.1609/icwsm.v20i1.42785 | Kaggle, <https://www.kaggle.com/datasets/trianle171/memematch-v1-0> (doi:10.34740/kaggle/dsv/14510064); a Kaggle account is needed to download | CC BY 4.0 |
| KR | KMD: Korean Meme Dataset | Seong et al., IEEE BigData 2025 | <https://github.com/dxlabskku/KMD>: label files in the repository; images through the download links in its `data/README.md` | No license stated |
| IN | Memotion 3 | Mishra et al., De-Factify 2 workshop at AAAI 2023, <https://ceur-ws.org/Vol-3555/paper4.pdf> | Organizers' page, <https://aiisc.cse.sc.edu/defactify2/Memotion.html>, and the CodaLab competition, <https://codalab.lisn.upsaclay.fr/competitions/8299>; registration required, and the archives are password-protected (access through the organizers) | No license named; the competition terms allow use for non-commercial academic research and do not allow redistribution |
| EG | AHA-Memes, Egyptian-dialect subset | Kmainasi et al., ArabicNLP 2026 | Hugging Face, <https://huggingface.co/datasets/QCRI/AHA-MEMES>: Parquet files with the images embedded; `source_file` is the row's `id` value. The repository <https://github.com/MohamedBayan/AHA-Memes> holds the code only | CC BY-NC 4.0 (dataset card and repository license; the paper's appendix states CC BY-NC-SA 4.0) |
| ID | INDOMEME | Pamungkas et al., PeerJ Computer Science 2026 | Hugging Face mirror, <https://huggingface.co/datasets/aiatums/INDOMEME>: Parquet files with the images embedded; `source_file` is the row's `image_path` value. Also the supplemental file of the article, <https://peerj.com/articles/cs-3736/> (doi:10.7717/peerj-cs.3736/supp-1), which we did not check against our identifiers | No license stated by PeerJ for the data; CC BY 4.0 on the Hugging Face mirror |
| RO | RoMemes v2 | Păiș and Gîfu, SpeD 2025 | Zenodo, <https://zenodo.org/records/15424025> | CC BY 4.0 |
| RU | Toxic Memes Detection Dataset (RUToxicMemes) | Raikovskaia, Rakhimzhanov and Rogachev, Zenodo 2023, doi:10.5281/zenodo.8302963 | Zenodo, <https://zenodo.org/records/8302963> (images and toxicity labels; no text) | CC BY 4.0 |

Our AHA-Memes and INDOMEME identifiers come from the Hugging Face Parquet files at revisions `92536b8`
(QCRI/AHA-MEMES) and `3e0cb8c` (aiatums/INDOMEME). In December 2026 the Parquet files on the Hub were byte-identical
to those revisions (same SHA-256), and the `source_file` values of all 60,488 Egyptian and 5,023 Indonesian memes in
`data/corpus.csv` matched the `id` and `image_path` values of their rows.

Checked in December 2026. Licenses and links can change; the distributor's page is authoritative.
