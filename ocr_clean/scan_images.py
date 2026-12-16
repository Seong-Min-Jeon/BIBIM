"""이미지 실제 형식, 확장자 불일치, 모드, 크기, 문구에 글자가 없는 후보를 센다.
사용: python -I scan_images.py <pooling_v2_ocr_clean>
"""
import collections
import csv
import os
import sys
import unicodedata

from PIL import Image

T = sys.argv[1]
with open(f"{T}/memes_ocr.csv", encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

fmt = collections.Counter()
odd = []
big = 0
for r in rows:
    p = os.path.join(T, r["image_path"])
    ext = os.path.splitext(p)[1].lower()
    try:
        with Image.open(p) as im:
            k = (ext, im.format, getattr(im, "n_frames", 1) > 1)
            fmt[k] += 1
            if im.mode not in ("RGB", "L", "RGBA", "P", "LA"):
                odd.append((r["image_path"], im.mode))
            if max(im.size) > 4000:
                big += 1
    except Exception as e:
        fmt[(ext, "ERROR", False)] += 1
        odd.append((r["image_path"], repr(e)[:80]))
for k, v in sorted(fmt.items(), key=str):
    print(k, v)
print("unusual mode or error:", len(odd), odd[:10])
print("longest side > 4000px:", big)

noletter = collections.Counter()
for r in rows:
    if r["role"] == "candidate" and not any(unicodedata.category(ch).startswith("L") for ch in r["text"]):
        noletter[r["culture"]] += 1
print("candidates whose text has no letters:", dict(noletter))
