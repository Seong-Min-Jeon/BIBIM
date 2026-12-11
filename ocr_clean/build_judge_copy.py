"""팀원 풀(pooling_v2_ocr_clean)로 판정자용 폴더를 만든다.
- judge/pairs_blind.csv, judge/pilot_pair_ids.txt : pooling_v2/scripts/make_judge_files.py 와 같은 방식 (라운드 순 정렬, 파일럿 난수 1)
- judge/converted/ : 확장자와 실제 형식이 다르거나 gif·webp·jfif 이거나 긴 변이 4000px 넘는 이미지의 PNG 사본 (GIF는 첫 프레임)
- judge/image_map.csv : 원본 경로 -> 판정 때 열 경로
- queries/, candidates/ : 팀원 풀의 이미지 그대로
사용: python -I build_judge_copy.py <pooling_v2> <pooling_v2_ocr_clean> <출력 pooling_v2 폴더>
"""
import collections
import csv
import os
import random
import shutil
import sys

from PIL import Image

V2, T, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
N_PILOT = 200
FMT = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG"}


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


kept = {p["pair_id"] for p in read(f"{T}/pairs.csv")}
pairs = [p for p in read(f"{V2}/pairs.csv") if p["pair_id"] in kept]
assert len(pairs) == len(kept)
queries = read(f"{V2}/queries.csv")
qtext = {r["query_id"]: r["text(OCR+제목)"] for r in queries}
qround = {r["query_id"]: int(r["round"]) for r in queries}
ctext = {r["cand_id"]: r["text(OCR)"] for r in read(f"{V2}/candidates.csv")}
mtext = {r["meme_id"]: r["text"] for r in read(f"{T}/memes_ocr.csv")}
assert all(mtext[q] == qtext[q] for q in {p["query_id"] for p in pairs})
assert all(mtext[p["cand_id"]] == ctext[p["cand_id"]] for p in pairs)

pairs.sort(key=lambda p: (qround[p["query_id"]], p["query_id"], p["culture"], p["pair_id"]))
os.makedirs(f"{OUT}/judge", exist_ok=True)
with open(f"{OUT}/judge/pairs_blind.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(["pair_id", "query_id", "query_file", "query_text", "culture", "cand_id", "cand_file", "cand_text"])
    for p in pairs:
        w.writerow([p["pair_id"], p["query_id"], p["query_file"], qtext[p["query_id"]], p["culture"],
                    p["cand_id"], p["cand_file"], ctext[p["cand_id"]]])

by = collections.defaultdict(list)
for p in pairs:
    by[p["culture"]].append(p)
cultures = sorted(by)
rng = random.Random(1)
pilot = []
for i, cc in enumerate(cultures):
    n = N_PILOT // len(cultures) + (i < N_PILOT % len(cultures))
    pilot += rng.sample(by[cc], n)
pilot.sort(key=lambda p: (p["query_id"], p["culture"], p["pair_id"]))
with open(f"{OUT}/judge/pilot_pair_ids.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(p["pair_id"] for p in pilot) + "\n")

for sub in ("queries", "candidates"):
    shutil.copytree(f"{T}/{sub}", f"{OUT}/{sub}", dirs_exist_ok=True)

files = sorted({p["query_file"] for p in pairs} | {p["cand_file"] for p in pairs})
conv = collections.Counter()
with open(f"{OUT}/judge/image_map.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["file", "view_file", "reason"])
    for rel in files:
        src = f"{OUT}/{rel}"
        ext = os.path.splitext(rel)[1].lower()
        with Image.open(src) as im:
            reason = []
            if FMT.get(ext) != im.format:
                reason.append(f"{ext[1:]}_is_{im.format.lower()}")
            if getattr(im, "n_frames", 1) > 1:
                reason.append("animated_first_frame")
            if max(im.size) > 4000:
                reason.append("too_large")
            if not reason:
                continue
            im.seek(0)
            fr = im.convert("RGBA" if im.mode in ("RGBA", "LA", "P") else "RGB")
            if max(fr.size) > 4000:
                fr.thumbnail((2000, 2000))
            view = "judge/converted/" + os.path.splitext(rel)[0] + ".png"
            os.makedirs(os.path.dirname(f"{OUT}/{view}"), exist_ok=True)
            fr.save(f"{OUT}/{view}")
        w.writerow([rel, view, "+".join(reason)])
        conv["+".join(reason)] += 1

print("pairs_blind:", len(pairs), "pilot:", len(pilot), dict(collections.Counter(p["culture"] for p in pilot)),
      "pilot kind:", dict(collections.Counter(p["kind"] for p in pilot)))
print("rounds 1-8 rows:", sum(1 for p in pairs if qround[p["query_id"]] <= 8))
print("converted:", sum(conv.values()), dict(conv))
