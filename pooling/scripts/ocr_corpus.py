"""후보 이미지를 그 문화권 언어 + 영어 EasyOCR 로 직접 읽는다. 데이터셋 문구 칸과 별개로, 이미지에 그 언어 글자가 실제로 있는지 보기 위함이다.
대상: v3/corpus_keep.csv 에서 keep=1 인 후보. 첫 프레임, 긴 변 1280px 이하, 신뢰도 0.3 미만 조각은 버림.
출력 CSV: cid, culture, n_parts, mean_conf, ocr_text, error. 이미 있는 cid 는 건너뛰므로 이어서 돌릴 수 있다.
사용: CUDA_VISIBLE_DEVICES=1 python -I ocr_corpus.py <CC> <shard i/n> <출력 csv> [최대 장수]
"""
import csv
import json
import os
import sys
import time

P = "/data/project/smjeon/multimodal/pooling"
LANGS = {"KR": ["ko", "en"], "EG": ["ar", "en"], "RU": ["ru", "en"], "ID": ["id", "en"], "RO": ["ro", "en"], "IN": ["hi", "en"]}
CC = sys.argv[1]
SH, NSH = map(int, sys.argv[2].split("/"))
DST = sys.argv[3]
LIMIT = int(sys.argv[4]) if len(sys.argv) > 4 else None
SIDE, MIN_CONF = 1280, 0.3
csv.field_size_limit(10**9)

with open(f"{P}/v3/corpus_keep.csv", encoding="utf-8", newline="") as f:
    keep = {r["cid"] for r in csv.DictReader(f) if r["keep"] == "1"}
items = [json.loads(l) for l in open(f"{P}/corpus/corpus_{CC}.jsonl", encoding="utf-8")]
items = [it for it in items if it["cid"] in keep]
items = [it for k, it in enumerate(items) if k % NSH == SH]
done = set()
if os.path.exists(DST):
    with open(DST, encoding="utf-8", newline="") as f:
        done = {r["cid"] for r in csv.DictReader(f)}
todo = [it for it in items if it["cid"] not in done][:LIMIT]
print(CC, "items", len(items), "done", len(done), "todo", len(todo), flush=True)

import easyocr  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

reader = easyocr.Reader(LANGS[CC], gpu=True, verbose=False,
                        model_storage_directory="/data/project/smjeon/multimodal/cache/easyocr")
new = not os.path.exists(DST)
t0 = time.time()
with open(DST, "a", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    if new:
        w.writerow(["cid", "culture", "n_parts", "mean_conf", "ocr_text", "error"])
    for k, it in enumerate(todo, 1):
        try:
            with Image.open(it["path"]) as im:
                im.seek(0)
                im = im.convert("RGB")
                im.thumbnail((SIDE, SIDE))
                arr = np.array(im)
            res = [r for r in reader.readtext(arr, detail=1, paragraph=False, batch_size=16) if r[2] >= MIN_CONF and r[1].strip()]
            res.sort(key=lambda r: (round(min(p[1] for p in r[0]) / 20), min(p[0] for p in r[0])))
            text = " ".join(" ".join(r[1] for r in res).split())
            conf = sum(r[2] for r in res) / len(res) if res else 0.0
            w.writerow([it["cid"], CC, len(res), round(conf, 3), text, ""])
        except Exception as e:
            w.writerow([it["cid"], CC, "", "", "", type(e).__name__])
        if k % 500 == 0 or k == len(todo):
            f.flush()
            print(f"{CC} {SH}/{NSH} {k}/{len(todo)}  {k / (time.time() - t0):.1f} images/s", flush=True)
