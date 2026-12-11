"""움직이는 이미지의 변환본을 네 프레임(처음, 1/3, 2/3, 끝)을 2x2로 붙인 PNG로 바꾼다.
image_map.csv 의 reason 도 animated_first_frame -> animated_4frames 로 고친다.
사용: python -I gif_sheets.py <judge_opus/pooling_v2>
"""
import csv
import sys

from PIL import Image

R = sys.argv[1]
MAP = f"{R}/judge/image_map.csv"
with open(MAP, encoding="utf-8", newline="") as f:
    all_rows = list(csv.DictReader(f))
rows = [r for r in all_rows if "animated" in r["reason"]]
for r in rows:
    with Image.open(f"{R}/{r['file']}") as im:
        n = im.n_frames
        idx = sorted({0, n // 3, 2 * n // 3, n - 1})
        frames = []
        for i in idx:
            im.seek(i)
            frames.append(im.convert("RGB"))
    w, h = frames[0].size
    sheet = Image.new("RGB", (w * 2 + 8, h * 2 + 8), "white")
    for k, fr in enumerate(frames):
        sheet.paste(fr.resize((w, h)), ((k % 2) * (w + 8), (k // 2) * (h + 8)))
    if max(sheet.size) > 2000:
        sheet.thumbnail((2000, 2000))
    sheet.save(f"{R}/{r['view_file']}")
    print(r["file"].encode("ascii", "backslashreplace").decode(), "frames", n, "used", idx)
    r["reason"] = r["reason"].replace("animated_first_frame", "animated_4frames")
with open(MAP, "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["file", "view_file", "reason"])
    w.writeheader()
    w.writerows(all_rows)
print("sheets:", len(rows))
