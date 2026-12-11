"""후보 코퍼스 전체(6개 문화권)에서 풀링·평가에 쓸 밈을 정한다.
제외 기준
  empty_text  문구 칸이 비어 있음
  no_letters  문구에 글자가 하나도 없음 (문장부호·숫자·기호뿐)
  kr_gif      KR 의 GIF 형식 이미지 (확장자가 아니라 실제 형식으로 판단)
출력: <v3>/corpus_keep.csv (cid, culture, keep, reason)
사용: python -I corpus_keep.py <v3 폴더>
"""
import collections
import csv
import json
import sys

from PIL import Image

P = "/data/project/smjeon/multimodal/pooling"
V3 = sys.argv[1]
out, cnt = [], collections.Counter()
for cc in ["KR", "IN", "EG", "ID", "RO", "RU"]:
    for line in open(f"{P}/corpus/corpus_{cc}.jsonl", encoding="utf-8"):
        it = json.loads(line)
        t = it["text"].strip()
        reason = "empty_text" if not t else "no_letters" if not any(ch.isalpha() for ch in t) else ""
        if not reason and cc == "KR":
            with Image.open(it["path"]) as im:
                if im.format == "GIF":
                    reason = "kr_gif"
        out.append({"cid": it["cid"], "culture": cc, "keep": int(not reason), "reason": reason})
        cnt[(cc, reason or "keep")] += 1
with open(f"{V3}/corpus_keep.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["cid", "culture", "keep", "reason"])
    w.writeheader()
    w.writerows(out)
for cc in ["KR", "IN", "EG", "ID", "RO", "RU"]:
    tot = sum(v for (c, _), v in cnt.items() if c == cc)
    print(cc, "total", tot, "keep", cnt[(cc, "keep")], {r: v for (c, r), v in cnt.items() if c == cc and r != "keep"})
print("all keep", sum(o["keep"] for o in out), "/", len(out))
