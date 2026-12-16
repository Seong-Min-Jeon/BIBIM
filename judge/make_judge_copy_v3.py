"""pooling_v3_text 로 판정자용 사본(judge_opus_v3)을 만들고, judge_opus 의 Opus 판정 중 새 풀에 남은 쌍을 옮겨 넣는다.
- judge/ : pairs_blind.csv, pilot_pair_ids.txt (풀의 것 그대로), image_map.csv, converted/ (형식이 다르거나 움직이거나 너무 큰 이미지의 PNG 사본)
- jt.py, subagent_brief.md, AGENT.md, .claude/settings.json : judge_opus 의 것에서 경로(pooling_v2/ → pooling_v3_text/)만 바꿈
- labels/opus/parts : judge_opus 기록 중 pair_id 가 새 pairs_blind 에 있는 것만, 내용 그대로
사용: python -I make_judge_copy_v3.py <작업 폴더>   (풀 폴더와 판정 폴더가 들어 있는 폴더)
"""
import collections
import csv
import glob
import json
import os
import shutil
import sys

from PIL import Image

BASE = sys.argv[1]
SRC = os.path.join(BASE, "pooling_v3_text")
OLDJ = os.path.join(BASE, "judge_opus")
DSTJ = os.path.join(BASE, "judge_opus_v3")
DST = os.path.join(DSTJ, "pooling_v3_text")
assert not os.path.exists(DSTJ)
FMT = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG"}

os.makedirs(os.path.join(DST, "judge", "tools"))
os.makedirs(os.path.join(DST, "docs"))
os.makedirs(os.path.join(DSTJ, ".claude"))
for f in ("pairs_blind.csv", "pilot_pair_ids.txt"):
    shutil.copy2(os.path.join(SRC, "judge", f), os.path.join(DST, "judge", f))
for sub in ("queries", "candidates"):
    shutil.copytree(os.path.join(SRC, sub), os.path.join(DST, sub))


def swap(src, dst):
    with open(src, encoding="utf-8") as f:
        t = f.read()
    with open(dst, "w", encoding="utf-8", newline="\n") as f:
        f.write(t.replace("pooling_v2/", "pooling_v3_text/").replace("pooling_v2\\\\", "pooling_v3_text\\\\"))


swap(os.path.join(OLDJ, "pooling_v2", "judge", "tools", "jt.py"), os.path.join(DST, "judge", "tools", "jt.py"))
swap(os.path.join(OLDJ, "pooling_v2", "judge", "subagent_brief.md"), os.path.join(DST, "judge", "subagent_brief.md"))
swap(os.path.join(OLDJ, "pooling_v2", "docs", "AGENT.md"), os.path.join(DST, "docs", "AGENT.md"))
swap(os.path.join(OLDJ, ".claude", "settings.json"), os.path.join(DSTJ, ".claude", "settings.json"))

with open(os.path.join(DST, "judge", "pairs_blind.csv"), encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))
by_id = {r["pair_id"]: r for r in rows}

# 이미지 사본
files = sorted({r["query_file"] for r in rows} | {r["cand_file"] for r in rows})
conv = collections.Counter()
with open(os.path.join(DST, "judge", "image_map.csv"), "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["file", "view_file", "reason"])
    for rel in files:
        src = os.path.join(DST, rel)
        ext = os.path.splitext(rel)[1].lower()
        with Image.open(src) as im:
            reason = []
            if FMT.get(ext) != im.format:
                reason.append(f"{ext[1:]}_is_{im.format.lower()}")
            n = getattr(im, "n_frames", 1)
            if n > 1:
                reason.append("animated_4frames")
            if max(im.size) > 4000:
                reason.append("too_large")
            if not reason:
                continue
            if n > 1:
                frames = []
                for i in sorted({0, n // 3, 2 * n // 3, n - 1}):
                    im.seek(i)
                    frames.append(im.convert("RGB"))
                fw, fh = frames[0].size
                out = Image.new("RGB", (fw * 2 + 8, fh * 2 + 8), "white")
                for k, fr in enumerate(frames):
                    out.paste(fr.resize((fw, fh)), ((k % 2) * (fw + 8), (k // 2) * (fh + 8)))
            else:
                im.seek(0)
                out = im.convert("RGBA" if im.mode in ("RGBA", "LA", "P") else "RGB")
            if max(out.size) > 2000:
                out.thumbnail((2000, 2000))
            view = "judge/converted/" + os.path.splitext(rel)[0] + ".png"
            os.makedirs(os.path.dirname(os.path.join(DST, view)), exist_ok=True)
            out.save(os.path.join(DST, view))
        w.writerow([rel, view, "+".join(reason)])
        conv["+".join(reason)] += 1

# 기존 Opus 판정 옮기기
moved, skipped = 0, 0
parts = os.path.join(DST, "labels", "opus", "parts")
os.makedirs(parts)
out = collections.defaultdict(list)
for path in sorted(glob.glob(os.path.join(OLDJ, "pooling_v2", "labels", "opus", "parts", "*.jsonl"))):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            r = by_id.get(d["pair_id"])
            if r is None:
                skipped += 1
                continue
            out[f"{r['query_id']}__{r['culture']}.jsonl"].append(line.rstrip("\n"))
            moved += 1
for name, lines in out.items():
    with open(os.path.join(parts, name), "w", encoding="utf-8", newline="\n") as f:
        f.write("".join(l + "\n" for l in lines))
print("pairs_blind", len(rows), "| imported records", moved, "| not in new pool", skipped, "| part files", len(out))
print("converted", sum(conv.values()), dict(conv))
