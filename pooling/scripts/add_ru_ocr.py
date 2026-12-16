"""RU 코퍼스에 OCR 문구를 붙인다. 이미지 경로로 잇고 is_toxic 으로 연결이 맞는지 확인한다.
`ocr_text` 는 공백만 정리해서 쓴다 (번역·교정 없음). 문구가 비면 text="" 로 두어 이미지로만 검색된다.
사용: python -I add_ru_ocr.py <corpus_RU.jsonl> <russian_memes_ocr.csv> <출력 jsonl>
"""
import collections
import csv
import json
import re
import statistics
import sys

SRC, OCR, DST = sys.argv[1:4]
csv.field_size_limit(10**9)


def clean(t):
    return re.sub(r"\s+", " ", (t or "")).strip()


items = [json.loads(l) for l in open(SRC, encoding="utf-8")]
with open(OCR, encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))
by_path = {r["image_path"]: r for r in rows}

print("corpus", len(items), "| csv rows", len(rows), "| csv unique paths", len(by_path))
miss = [i["meta"]["orig"] for i in items if i["meta"]["orig"] not in by_path]
extra = set(by_path) - {i["meta"]["orig"] for i in items}
print("in corpus not csv", len(miss), miss[:5], "| in csv not corpus", len(extra), sorted(extra)[:5])
assert not miss and not extra and len(by_path) == len(rows)

bad_toxic = [i["meta"]["orig"] for i in items if str(i["meta"]["is_toxic"]) != by_path[i["meta"]["orig"]]["is_toxic"]]
print("is_toxic mismatch", len(bad_toxic), bad_toxic[:5])
assert not bad_toxic

print("ocr_text != ocr_text_raw", sum(r["ocr_text"] != r["ocr_text_raw"] for r in rows))
print("review_status", dict(collections.Counter(r["review_status"] for r in rows)))

out = []
for it in items:
    r = by_path[it["meta"]["orig"]]
    it = dict(it, text=clean(r["ocr_text"]))
    it["meta"] = dict(it["meta"], text_source="user OCR (russian_memes_ocr.csv)", ocr_mean_confidence=r["mean_confidence"],
                      ocr_review_status=r["review_status"], ocr_review_flags=r["review_flags"])
    out.append(it)

texts = [i["text"] for i in out]
has = [t for t in texts if t]
lens = sorted(len(t) for t in has)
cyr = sum(bool(re.search(r"[А-Яа-яЁё]", t)) for t in has)
conf = [float(r["mean_confidence"]) for r in rows if r["mean_confidence"]]
print("with text", len(has), "| empty", len(texts) - len(has), "| with cyrillic", cyr)
print("length p10/p50/p90/max", lens[len(lens) // 10], lens[len(lens) // 2], lens[len(lens) * 9 // 10], lens[-1],
      "| over 300 chars", sum(n > 300 for n in lens))
print("mean_confidence p10/p50/p90", *[round(sorted(conf)[int(len(conf) * q)], 3) for q in (0.1, 0.5, 0.9)],
      "mean", round(statistics.mean(conf), 3))

with open(DST, "w", encoding="utf-8") as f:
    for r in out:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("wrote", DST)
