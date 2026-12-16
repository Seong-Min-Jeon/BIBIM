"""영어 질의(현재 280개 + 범주별 예비 4개)의 이미지 속 글자를 EasyOCR(영어)로 다시 읽는다.
MemeMatch 의 문구(local_context)에는 밈 속 글자와 Reddit 게시물 제목이 섞여 있어, 이미지 속 글자만 남기려는 것이다.
- 첫 프레임, 긴 변 1280px 이하로 줄여 읽는다. 신뢰도 0.3 미만 조각은 버린다.
- 조각은 위에서 아래, 같은 줄은 왼쪽에서 오른쪽 순으로 잇는다.
출력: <v3>/queries/ocr.csv (cid, orig, ocr_text, n_parts, mean_conf)
사용: CUDA_VISIBLE_DEVICES=2 python -I ocr_queries.py <v3 폴더>
"""
import csv
import os
import sys

import easyocr
import numpy as np
from PIL import Image

V3 = sys.argv[1]
SIDE, MIN_CONF = 1280, 0.3
with open(f"{V3}/queries/check.csv", encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))
reader = easyocr.Reader(["en"], gpu=True, verbose=False,
                        model_storage_directory="/data/project/smjeon/multimodal/cache/easyocr")


def read_lines(path):
    with Image.open(path) as im:
        im.seek(0)
        im = im.convert("RGB")
        im.thumbnail((SIDE, SIDE))
        arr = np.array(im)
    res = [r for r in reader.readtext(arr, detail=1, paragraph=False) if r[2] >= MIN_CONF and r[1].strip()]
    # 줄 묶기: 세로 중심이 앞 조각 높이의 절반 안이면 같은 줄
    items = sorted(((min(p[1] for p in b), max(p[1] for p in b), min(p[0] for p in b), t, c) for b, t, c in res))
    lines = []
    for y1, y2, x1, t, c in items:
        yc = (y1 + y2) / 2
        if lines and abs(yc - lines[-1]["yc"]) <= lines[-1]["h"] / 2:
            lines[-1]["parts"].append((x1, t))
        else:
            lines.append({"yc": yc, "h": y2 - y1, "parts": [(x1, t)]})
    text = " ".join(" ".join(t for _, t in sorted(l["parts"])) for l in lines)
    return " ".join(text.split()), len(res), (sum(r[2] for r in res) / len(res) if res else 0.0)


out = []
for k, r in enumerate(rows, 1):
    text, n, conf = read_lines(os.path.join(V3, "queries", "images", r["orig"]))
    out.append({"cid": r["cid"], "orig": r["orig"], "ocr_text": text, "n_parts": n, "mean_conf": round(conf, 3)})
    if k % 50 == 0:
        print(k, "/", len(rows), flush=True)
with open(f"{V3}/queries/ocr.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["cid", "orig", "ocr_text", "n_parts", "mean_conf"])
    w.writeheader()
    w.writerows(out)
print("rows", len(out), "no letters:", sum(not any(ch.isalpha() for ch in r["ocr_text"]) for r in out))
