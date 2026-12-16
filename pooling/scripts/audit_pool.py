"""최종 풀의 후보를 문화권마다 무작위로 뽑아 눈으로 검수할 모음 이미지를 만든다.
검수 질문: 이미지에 그 문화권 언어(IN 은 영어·힌디어)로 된, 뜻을 전하는 문구가 있는가?
출력(<출력 폴더>): audit.tsv(번호, 문화권, cid, 문구 칸), audit_<CC>_XX.jpg (25장씩, 5x5)
사용: python -I audit_pool.py <풀 폴더> <출력 폴더> <문화권당 장수> [난수]
"""
import csv
import os
import random
import sys

from PIL import Image, ImageDraw

POOL, DST, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
SEED = sys.argv[4] if len(sys.argv) > 4 else "audit"
os.makedirs(DST, exist_ok=True)
with open(f"{POOL}/candidates.csv", encoding="utf-8-sig", newline="") as f:
    cands = list(csv.DictReader(f))
CELL, COLS = 360, 5
with open(f"{DST}/audit.tsv", "w", encoding="utf-8") as tf:
    for cc in ["KR", "IN", "EG", "ID", "RO", "RU"]:
        pool = sorted((c for c in cands if c["culture"] == cc), key=lambda c: c["cand_id"])
        pick = random.Random(f"{SEED}|{cc}").sample(pool, N)
        for p in range(0, N, COLS * COLS):
            page = pick[p:p + COLS * COLS]
            sheet = Image.new("RGB", (COLS * CELL, ((len(page) + COLS - 1) // COLS) * CELL), "white")
            d = ImageDraw.Draw(sheet)
            for k, c in enumerate(page):
                with Image.open(f"{POOL}/{c['file']}") as im:
                    im.seek(0)
                    im = im.convert("RGB")
                    im.thumbnail((CELL - 6, CELL - 22))
                    sheet.paste(im, (k % COLS * CELL + 3, k // COLS * CELL + 19))
                d.text((k % COLS * CELL + 3, k // COLS * CELL + 4), f"{p + k} {cc}", fill="red")
                tf.write(f"{cc}\t{p + k}\t{c['cand_id']}\t{' '.join(c['text(OCR)'].split())[:100]}\n")
            sheet.save(f"{DST}/audit_{cc}_{p // (COLS * COLS):02d}.jpg", quality=90)
print("done", N, "per culture")
