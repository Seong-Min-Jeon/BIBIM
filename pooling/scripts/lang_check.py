"""후보마다 "그 문화권 언어로 된 문구인가"를 판정한다 (이미지에 글자가 실제로 있는지는 presence_check.py 가 따로 본다).
  F: 데이터셋 문구 칸에 그 언어가 있음
  O: 이미지를 그 언어 + 영어 EasyOCR 로 직접 읽은 결과(ocr_corpus.py)에 그 언어가 있음
F 면 pass, F 가 아니고 O 면 review(눈으로 확인), 둘 다 아니면 fail.
ID·RO·IN 은 짧은 문구나 혼용(예: 힌디어 로마자 표기)을 기준이 놓칠 수 있어, 둘 다 아니어도 문구 칸에 3자 이상 단어가 2개 이상이면 review 로 둔다.
워터마크·주소·계정명(@, r/, .com, made with mematic 등)은 지우고 본다.

언어 기준 (wordfreq 단어 빈도, zipf)
  KR 한글 1자 이상(한글 한 자는 한 음절이라 "헐!" 같은 반응도 한국어다) / EG 아랍 문자 2자 이상 / RU 키릴 문자 2자 이상
  ID 인도네시아어, RO 루마니아어: 그 언어에서 흔하고(zipf>=3) 영어보다 0.5 이상 흔한 단어가 2개 이상,
     또는 1개이면서 언어 판별(lingua) 1순위가 그 언어
  EN 영어: 영어에서 흔한(zipf>=3) 단어가 3개 이상, 또는 3자 이상인 흔한 단어가 2개 이상
  IN 영어 또는 힌디어: EN 기준, 또는 데바나가리 2자 이상, 또는 힌디어(로마자 포함)에서 흔하고 영어보다 흔한 단어 2개 이상
출력(<v4>/): lang_check.csv, lang_review_<CC>.tsv, lang_review_<CC>_XX.jpg (30장씩)
사용: python -I lang_check.py <v4 폴더>
"""
import collections
import csv
import glob
import json
import os
import re
import sys
import unicodedata

from lingua import Language, LanguageDetectorBuilder
from wordfreq import zipf_frequency

P = "/data/project/smjeon/multimodal/pooling"
csv.field_size_limit(10**9)

WM_RE = re.compile(r"(https?://\S+|www\.\S+|\S+\.(?:com|net|org|ru|id|ro|in|co|me|tv|ua)\b\S*|\S+_com\b|@\S+|\br/\S+|\bu/\S+|#\S+"
                   r"|made with mematic|mematic|imgflip|imgiip|memegenerator|meme generator|memecreator|9gag|ifunny|instagram"
                   r"|facebook|tiktok|tenor)", re.I)
SCRIPT = {"KR": "HANGUL", "EG": "ARABIC", "RU": "CYRILLIC"}
LANG = {"ID": ("id", Language.INDONESIAN), "RO": ("ro", Language.ROMANIAN)}
det = LanguageDetectorBuilder.from_languages(
    Language.ENGLISH, Language.INDONESIAN, Language.MALAY, Language.ROMANIAN, Language.TAGALOG, Language.SPANISH,
    Language.FRENCH, Language.GERMAN, Language.ITALIAN, Language.PORTUGUESE, Language.DUTCH).build()


def clean(t):
    return " ".join(WM_RE.sub(" ", t or "").split())


def script_letters(t, name):
    return sum(1 for ch in t if ch.isalpha() and unicodedata.name(ch, "").startswith(name))


def words(t):
    return [w for w in re.findall(r"[^\W\d_]+", t.lower()) if len(w) >= 2]


def specific(ws, lang):
    return [w for w in ws if zipf_frequency(w, lang) >= 3 and zipf_frequency(w, lang) >= zipf_frequency(w, "en") + 0.5]


def english(ws):
    common = [w for w in ws if zipf_frequency(w, "en") >= 3]
    return len(common) >= 3 or sum(len(w) >= 3 for w in common) >= 2


def signal(cc, text):
    t = clean(text)
    if cc in SCRIPT:
        return script_letters(t, SCRIPT[cc]) >= (1 if cc == "KR" else 2)
    ws = words(t)
    if cc in LANG:
        code, lang = LANG[cc]
        sp = specific(ws, code)
        if len(sp) >= 2:
            return True
        return len(sp) == 1 and det.detect_language_of(t) in ((lang, Language.MALAY) if cc == "ID" else (lang,))
    if cc == "EN":
        return english(ws)
    if cc == "IN":
        return english(ws) or script_letters(t, "DEVANAGARI") >= 2 or len(specific(ws, "hi")) >= 2
    raise ValueError(cc)


if __name__ == "__main__":
    from PIL import Image, ImageDraw
    V4 = sys.argv[1]
    os.makedirs(V4, exist_ok=True)
    with open(f"{P}/v3/corpus_keep.csv", encoding="utf-8", newline="") as f:
        keep = {r["cid"]: r for r in csv.DictReader(f)}
    ocr = {}
    for path in glob.glob(f"{P}/v3/ocr/ocr_*.csv"):
        with open(path, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                ocr[r["cid"]] = r
    out, review = [], collections.defaultdict(list)
    for cc in ["KR", "IN", "EG", "ID", "RO", "RU"]:
        for line in open(f"{P}/corpus/corpus_{cc}.jsonl", encoding="utf-8"):
            it = json.loads(line)
            k = keep[it["cid"]]
            row = {"cid": it["cid"], "culture": cc, "field": "", "ocr": "", "lang": "", "reason": k["reason"]}
            if k["keep"] != "1":
                row["lang"] = "fail"
            else:
                o = ocr.get(it["cid"])
                if o is None or o["error"]:
                    sys.exit(f"missing OCR for {it['cid']}")
                F, O = signal(cc, it["text"]), signal(cc, o["ocr_text"])
                row["field"], row["ocr"] = int(F), int(O)
                wordy = cc in ("ID", "RO", "IN") and sum(len(x) >= 3 for x in words(clean(it["text"]))) >= 2
                row["lang"] = "pass" if F else "review" if (O or wordy) else "fail"
                row["reason"] = "" if F else "ocr_target_language" if O else "unsure" if wordy else "not_target_language"
                if row["lang"] == "review":
                    review[cc].append((it, o["ocr_text"], row["reason"]))
            out.append(row)
    with open(f"{V4}/lang_check.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["cid", "culture", "field", "ocr", "lang", "reason"])
        w.writeheader()
        w.writerows(out)
    cnt = collections.Counter((r["culture"], r["lang"]) for r in out if r["reason"] not in ("empty_text", "no_letters", "kr_gif"))
    for cc in ["KR", "IN", "EG", "ID", "RO", "RU"]:
        print(cc, {d: cnt[(cc, d)] for d in ("pass", "review", "fail")})
    CELL, COLS, ROWS = 300, 6, 5
    for cc, items in review.items():
        with open(f"{V4}/lang_review_{cc}.tsv", "w", encoding="utf-8") as tf:
            for k, (it, o, why) in enumerate(items):
                tf.write(f"{k}\t{it['cid']}\t{why}\tFIELD: {clean(it['text'])[:110]}\tOCR: {clean(o)[:110]}\n")
        per = COLS * ROWS
        for p in range(0, len(items), per):
            sheet = Image.new("RGB", (COLS * CELL, ROWS * CELL), "white")
            d = ImageDraw.Draw(sheet)
            for k, (it, o, why) in enumerate(items[p:p + per]):
                with Image.open(it["path"]) as im:
                    im.seek(0)
                    im = im.convert("RGB")
                    im.thumbnail((CELL - 6, CELL - 22))
                    sheet.paste(im, (k % COLS * CELL + 3, k // COLS * CELL + 19))
                d.text((k % COLS * CELL + 3, k // COLS * CELL + 4), f"{p + k} {cc}", fill="red")
            sheet.save(f"{V4}/lang_review_{cc}_{p // per:02d}.jpg", quality=90)
        print(cc, "language review", len(items))
