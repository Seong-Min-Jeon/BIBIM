"""팀원이 만든 문구 필터 풀(pooling_v2_ocr_clean)을 pooling_v2와 대조한다.
사용: python -I check_teammate_pool.py <pooling_v2> <pooling_v2_ocr_clean>
"""
import collections
import csv
import hashlib
import os
import re
import sys

V2, T = sys.argv[1], sys.argv[2]


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


vp = {p["pair_id"]: p for p in read(f"{V2}/pairs.csv")}
vq = {r["query_id"]: r for r in read(f"{V2}/queries.csv")}
vc = {r["cand_id"]: r for r in read(f"{V2}/candidates.csv")}
tp = read(f"{T}/pairs.csv")
tm = read(f"{T}/memes_ocr.csv")
tmi = {r["meme_id"]: r for r in tm}

print("== pairs")
print("teammate pairs:", len(tp), "unique ids:", len({p["pair_id"] for p in tp}), "v2:", len(vp))
bad = [p for p in tp if p["pair_id"] not in vp or vp[p["pair_id"]]["query_id"] != p["query_id"]
       or vp[p["pair_id"]]["cand_id"] != p["candidate_id"]]
print("pairs not matching v2 (id/query/cand):", len(bad), bad[:3])
kept = {p["pair_id"] for p in tp}
rem = [p for pid, p in vp.items() if pid not in kept]
print("removed pairs:", len(rem))
for key in ("culture", "kind"):
    a = collections.Counter(p[key] for p in vp.values())
    b = collections.Counter(vp[i][key] for i in kept)
    print(f"  by {key}:", {k: f"{a[k]}->{b[k]}" for k in sorted(a)})

print("== memes_ocr.csv")
print("rows:", len(tm), "unique ids:", len(tmi))
print("role x culture:", dict(collections.Counter((r["role"], r["culture"]) for r in tm)))
print("text_source:", dict(collections.Counter((r["role"], r["text_source"]) for r in tm)))
print("source_dataset:", dict(collections.Counter(r["source_dataset"] for r in tm)))
tq = {p["query_id"] for p in tp}
tcands = {p["candidate_id"] for p in tp}
print("queries in pairs:", len(tq), "cands in pairs:", len(tcands))
print("pair memes missing from memes_ocr:", len((tq | tcands) - set(tmi)))
print("memes_ocr rows not used by pairs:", len(set(tmi) - tq - tcands))
vcands = {p["cand_id"] for p in vp.values()}
remc = vcands - tcands
print("removed candidates:", len(remc), dict(collections.Counter(vc[c]["culture"] for c in remc)))
print("removed queries:", len(set(vq) - tq))

print("== text vs v2")
cmp = collections.Counter()
empty = collections.Counter()
for mid, r in tmi.items():
    if r["role"] == "query":
        old = vq[mid]["text(OCR+제목)"] if mid in vq else None
    else:
        old = vc[mid]["text(OCR)"] if mid in vc else None
    new = r["text"]
    if not new.strip():
        empty[r["culture"]] += 1
    cmp[(r["culture"], "same" if old == new else ("old_missing" if old is None else ("old_empty" if not old.strip() else "changed")))] += 1
print("text comparison:", dict(sorted(cmp.items())))
print("empty text in teammate file:", dict(empty))
ex = [(m, vc[m]["text(OCR)"][:60], tmi[m]["text"][:60]) for m in tmi if m in vc and vc[m]["text(OCR)"] != tmi[m]["text"]][:6]
for e in ex:
    print("  changed:", e)

print("== images")
missing, diff, same, extmis = [], [], 0, []
for mid, r in tmi.items():
    tpath = os.path.join(T, r["image_path"])
    if not os.path.exists(tpath):
        missing.append(r["image_path"])
        continue
    vfile = vq[mid]["file"] if r["role"] == "query" else vc[mid]["file"]
    if os.path.basename(vfile) != os.path.basename(r["image_path"]):
        extmis.append((vfile, r["image_path"]))
    if md5(tpath) == md5(os.path.join(V2, vfile)):
        same += 1
    else:
        diff.append(r["image_path"])
print("image files missing:", len(missing), missing[:3])
print("file name differs from v2:", len(extmis), extmis[:3])
print("identical bytes to v2:", same, "different:", len(diff), diff[:3])
on_disk = set()
for root, _, fs in os.walk(T):
    for f in fs:
        rel = os.path.relpath(os.path.join(root, f), T).replace(os.sep, "/")
        if rel.startswith(("candidates/", "queries/")):
            on_disk.add(rel)
print("image files on disk not in memes_ocr:", len(on_disk - {r["image_path"] for r in tm}))

print("== removed candidates: v2 text state and extension")
st = collections.Counter()
for c in remc:
    t = vc[c]["text(OCR)"]
    st[(vc[c]["culture"], "empty" if not t.strip() else "has_text", os.path.splitext(vc[c]["file"])[1].lower())] += 1
print(dict(sorted(st.items())))
kept_empty_v2 = collections.Counter(vc[c]["culture"] for c in tcands if not vc[c]["text(OCR)"].strip())
print("kept candidates whose v2 text was empty:", dict(kept_empty_v2))
gif_kept = collections.Counter(vc[c]["culture"] for c in tcands if vc[c]["file"].lower().endswith(".gif"))
print("kept GIF candidates:", dict(gif_kept))

print("== blocks")
blk = collections.Counter((vp[i]["query_id"], vp[i]["culture"]) for i in kept)
n = sorted(blk.values())
print("blocks:", len(blk), "min/mean/max:", n[0], round(sum(n) / len(n), 1), n[-1])
print("blocks lost entirely:", 280 * 6 - len(blk))
r8 = sum(1 for i in kept if int(vq[vp[i]["query_id"]]["round"]) <= 8)
print("pairs in rounds 1-8:", r8)

print("== top-5 slots lost per system")
slots = collections.Counter()
lost = collections.Counter()
for pid, p in vp.items():
    if p["kind"] != "top":
        continue
    for name, rank in re.findall(r"(S\d):(\d+)", p["systems"]):
        if int(rank) <= 5:
            slots[(name, p["culture"])] += 1
            if pid not in kept:
                lost[(name, p["culture"])] += 1
for name in sorted({k[0] for k in slots}):
    row = {cc: f"{100 * lost[(name, cc)] / slots[(name, cc)]:.1f}%" for cc in ["KR", "IN", "EG", "ID", "RO", "RU"]}
    tot = sum(lost[(name, cc)] for cc in row) / sum(slots[(name, cc)] for cc in row)
    print(" ", name, row, f"all {100 * tot:.1f}%")
