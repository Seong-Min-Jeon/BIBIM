"""pooling_v4_lang 으로 판정자용 사본(judge_opus_v4)을 만들고, 앞선 Opus 판정 중 새 풀에 남은 쌍을 옮겨 넣는다.
- judge/ : pairs_blind.csv, pilot_pair_ids.txt (풀의 것 그대로), image_map.csv, converted/ (형식이 다르거나 너무 큰 이미지의 PNG 사본)
- jt.py, subagent_brief.md, AGENT.md, .claude/settings.json : judge_opus_v3 의 것에서 경로(pooling_v3_text → pooling_v4_lang)만 바꿈
- labels/opus/parts : judge_opus_v3 와 judge_opus 의 기록 중 pair_id 가 새 pairs_blind 에 있는 것. 이미 있는 pair_id 는 건너뛰므로
  --import-only 로 다시 돌려 그 사이 judge_opus_v3 에 새로 쌓인 판정을 더 옮길 수 있다 (judge_opus_v4 판정을 시작하기 전에만).
사용: python -I make_judge_copy_v4.py <작업 폴더> [--import-only]   (작업 폴더: 풀 폴더와 판정 폴더가 들어 있는 폴더)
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
IMPORT_ONLY = "--import-only" in sys.argv
SRC = os.path.join(BASE, "pooling_v4_lang")
J3 = os.path.join(BASE, "judge_opus_v3")
J2 = os.path.join(BASE, "judge_opus")
DSTJ = os.path.join(BASE, "judge_opus_v4")
DST = os.path.join(DSTJ, "pooling_v4_lang")
FMT = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG"}


def swap(src, dst):
    with open(src, encoding="utf-8") as f:
        t = f.read()
    with open(dst, "w", encoding="utf-8", newline="\n") as f:
        f.write(t.replace("pooling_v3_text", "pooling_v4_lang"))


if not IMPORT_ONLY:
    assert not os.path.exists(DSTJ)
    os.makedirs(os.path.join(DST, "judge", "tools"))
    os.makedirs(os.path.join(DST, "docs"))
    os.makedirs(os.path.join(DSTJ, ".claude"))
    for f in ("pairs_blind.csv", "pilot_pair_ids.txt"):
        shutil.copy2(os.path.join(SRC, "judge", f), os.path.join(DST, "judge", f))
    for sub in ("queries", "candidates"):
        shutil.copytree(os.path.join(SRC, sub), os.path.join(DST, sub))
    swap(os.path.join(J3, "pooling_v3_text", "judge", "tools", "jt.py"), os.path.join(DST, "judge", "tools", "jt.py"))
    swap(os.path.join(J3, "pooling_v3_text", "judge", "subagent_brief.md"), os.path.join(DST, "judge", "subagent_brief.md"))
    swap(os.path.join(J3, "pooling_v3_text", "docs", "AGENT.md"), os.path.join(DST, "docs", "AGENT.md"))
    swap(os.path.join(J3, ".claude", "settings.json"), os.path.join(DSTJ, ".claude", "settings.json"))

with open(os.path.join(DST, "judge", "pairs_blind.csv"), encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))
by_id = {r["pair_id"]: r for r in rows}

if not IMPORT_ONLY:
    files = sorted({r["query_file"] for r in rows} | {r["cand_file"] for r in rows})
    conv = collections.Counter()
    with open(os.path.join(DST, "judge", "image_map.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "view_file", "reason"])
        for rel in files:
            ext = os.path.splitext(rel)[1].lower()
            with Image.open(os.path.join(DST, rel)) as im:
                reason = []
                if FMT.get(ext) != im.format:
                    reason.append(f"{ext[1:]}_is_{im.format.lower()}")
                assert getattr(im, "n_frames", 1) == 1, rel
                if max(im.size) > 4000:
                    reason.append("too_large")
                if not reason:
                    continue
                im.seek(0)
                out = im.convert("RGBA" if im.mode in ("RGBA", "LA", "P") else "RGB")
                if max(out.size) > 2000:
                    out.thumbnail((2000, 2000))
                view = "judge/converted/" + os.path.splitext(rel)[0] + ".png"
                os.makedirs(os.path.dirname(os.path.join(DST, view)), exist_ok=True)
                out.save(os.path.join(DST, view))
            w.writerow([rel, view, "+".join(reason)])
            conv["+".join(reason)] += 1
    print("converted", sum(conv.values()), dict(conv))

# 판정 옮기기 (이미 있는 pair_id 는 건너뜀)
parts = os.path.join(DST, "labels", "opus", "parts")
os.makedirs(parts, exist_ok=True)
have = set()
for path in glob.glob(os.path.join(parts, "*.jsonl")):
    with open(path, encoding="utf-8") as f:
        have |= {json.loads(l)["pair_id"] for l in f if l.strip()}
add = collections.defaultdict(list)
src_count = collections.Counter()
for name, root in (("judge_opus_v3", os.path.join(J3, "pooling_v3_text")), ("judge_opus", os.path.join(J2, "pooling_v2"))):
    for path in sorted(glob.glob(os.path.join(root, "labels", "opus", "parts", "*.jsonl"))):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    d = json.loads(line)
                except ValueError:
                    continue  # 끊겨서 깨진 마지막 줄
                r = by_id.get(d["pair_id"])
                if r is None or d["pair_id"] in have:
                    continue
                have.add(d["pair_id"])
                add[f"{r['query_id']}__{r['culture']}.jsonl"].append(line.rstrip("\n"))
                src_count[name] += 1
for name, lines in add.items():
    path = os.path.join(parts, name)
    lead = ""
    if os.path.exists(path) and os.path.getsize(path):
        with open(path, "rb") as f:
            f.seek(-1, 2)
            lead = "" if f.read(1) == b"\n" else "\n"
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(lead + "".join(l + "\n" for l in lines))
print("pairs_blind", len(rows), "| imported now", dict(src_count), "| labeled pairs in copy", len(have),
      "| left to judge", len(rows) - len(have))
