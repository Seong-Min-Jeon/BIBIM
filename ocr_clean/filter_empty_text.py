"""pooling_v2 에서 문구 칸이 빈 후보를 뺀 풀(pooling_v2_ocr_clean)을 다시 만든다.

팀원이 만든 풀을 같은 규칙으로 재현하는 스크립트다. 규칙은 하나뿐이다.
- 후보의 `text(OCR)` 가 공백뿐이면 그 후보와 그 후보의 pair 를 모두 뺀다.
- 질의는 모두 남긴다. 빠진 자리는 채우지 않는다. pair_id 는 그대로 둔다.

출력 (pooling_v2_ocr_clean 과 같은 형식)
- pairs.csv      : pair_id, query_id, candidate_id
- memes_ocr.csv  : meme_id, role, culture, image_path, text, text_source, source_dataset
- queries/, candidates/ : 남은 밈의 원본 이미지 (--no-images 면 복사하지 않음)

사용
  python -I filter_empty_text.py <pooling_v2> <출력 폴더> [--no-images] [--check <팀원 pooling_v2_ocr_clean>]
--check 를 주면 pair 집합과 밈별 값(역할, 문화권, 경로, 문구, 출처)이 팀원 파일과 같은지 비교한다. 행 순서는 비교하지 않는다.
"""
import argparse
import collections
import csv
import os
import shutil

DATASET = {"KR": "KMD", "IN": "Memotion3", "EG": "AHA-Memes", "ID": "INDOMEME", "RO": "RoMemes v2",
           "RU": "RUToxicMemes", "EN": "MemeMatch"}
MEME_COLS = ["meme_id", "role", "culture", "image_path", "text", "text_source", "source_dataset"]


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, cols, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(rows)


ap = argparse.ArgumentParser()
ap.add_argument("v2")
ap.add_argument("out")
ap.add_argument("--no-images", action="store_true")
ap.add_argument("--check")
a = ap.parse_args()

pairs = read(f"{a.v2}/pairs.csv")
queries = {r["query_id"]: r for r in read(f"{a.v2}/queries.csv")}
cands = {r["cand_id"]: r for r in read(f"{a.v2}/candidates.csv")}

empty = {c for c, r in cands.items() if not r["text(OCR)"].strip()}
kept = [p for p in pairs if p["cand_id"] not in empty]
used_q = sorted({p["query_id"] for p in kept})
used_c = sorted({p["cand_id"] for p in kept})

memes = []
for q in used_q:
    r = queries[q]
    memes.append([q, "query", "EN", r["file"], r["text(OCR+제목)"], "ocr_and_post_title", DATASET["EN"]])
for c in used_c:
    r = cands[c]
    memes.append([c, "candidate", r["culture"], r["file"], r["text(OCR)"], "provided_ocr", DATASET[r["culture"]]])

os.makedirs(a.out, exist_ok=True)
write(f"{a.out}/pairs.csv", ["pair_id", "query_id", "candidate_id"],
      [[p["pair_id"], p["query_id"], p["cand_id"]] for p in kept])
write(f"{a.out}/memes_ocr.csv", MEME_COLS, memes)
if not a.no_images:
    for m in memes:
        dst = f"{a.out}/{m[3]}"
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(f"{a.v2}/{m[3]}", dst)

removed = empty & {p["cand_id"] for p in pairs}
print("pairs:", len(pairs), "->", len(kept))
print("removed candidates:", len(removed), dict(collections.Counter(cands[c]["culture"] for c in removed)))
print("kept pairs by culture:", dict(collections.Counter(p["culture"] for p in kept)))
print("queries:", len(used_q), "candidates:", len(used_c))

if a.check:
    tp = {(p["pair_id"], p["query_id"], p["candidate_id"]) for p in read(f"{a.check}/pairs.csv")}
    mp = {(p[0], p[1], p[2]) for p in ([p["pair_id"], p["query_id"], p["cand_id"]] for p in kept)}
    tm = {r["meme_id"]: [r[k] for k in MEME_COLS] for r in read(f"{a.check}/memes_ocr.csv")}
    mm = {m[0]: m for m in memes}
    diff = [k for k in set(tm) | set(mm) if tm.get(k) != mm.get(k)]
    print("check pairs identical:", tp == mp, f"(teammate {len(tp)}, ours {len(mp)})")
    print("check memes identical:", not diff, f"(teammate {len(tm)}, ours {len(mm)}, differing {len(diff)})", diff[:5])
