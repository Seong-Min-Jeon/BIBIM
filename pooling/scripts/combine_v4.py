"""후보별 최종 사용 여부(v4/corpus_keep.csv)를 정한다.
keep=1 조건: v3 규칙 통과(문구 칸 있음, 글자 있음, KR GIF 아님) + 그 문화권 언어(lang_check, 확인 대기는 눈으로 본 결정)
             + 이미지에 글자가 있음(presence_check, 확인 대기는 눈으로 본 결정)
눈으로 본 결정: <v4>/lang_manual.csv, <v4>/presence_manual.csv (cid, keep=0|1, note). 확인 대기인데 결정이 없으면 멈춘다.
추가 제외: <v4>/override_manual.csv (cid, keep=0, note). 자동 기준은 통과했지만 무작위 검수와 2차 검수(근거가 약한 후보)에서 뺀 후보.
사용: python -I combine_v4.py <v3 폴더> <v4 폴더>
"""
import collections
import csv
import sys

V3, V4 = sys.argv[1:3]


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


v3 = {r["cid"]: r for r in read(f"{V3}/corpus_keep.csv")}
lang = {r["cid"]: r for r in read(f"{V4}/lang_check.csv")}
pres = {r["cid"]: r for r in read(f"{V4}/presence.csv")}
lman = {r["cid"]: r for r in read(f"{V4}/lang_manual.csv")}
pman = {r["cid"]: r for r in read(f"{V4}/presence_manual.csv")}
oman = {r["cid"]: r for r in read(f"{V4}/override_manual.csv")}
out, missing = [], []
for cid, r in v3.items():
    keep, reason = 0, r["reason"]
    if r["keep"] == "1":
        L = lang[cid]["lang"]
        if L == "fail":
            reason = "not_target_language"
        elif L == "review" and cid not in lman:
            missing.append(("lang", cid))
        elif L == "review" and lman[cid]["keep"] == "0":
            reason = "not_target_language:manual"
        else:
            p = pres[cid]["presence"]
            if p == "review" and cid not in pman:
                missing.append(("presence", cid))
            elif p == "review" and pman[cid]["keep"] == "0":
                reason = "no_text_in_image:manual"
            elif cid in oman and oman[cid]["keep"] == "0":
                reason = "not_target_language:audit"
            else:
                keep, reason = 1, ""
    out.append({"cid": cid, "culture": r["culture"], "keep": keep, "reason": reason})
if missing:
    sys.exit(f"missing manual decisions: {len(missing)} e.g. {missing[:5]}")
with open(f"{V4}/corpus_keep.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["cid", "culture", "keep", "reason"])
    w.writeheader()
    w.writerows(out)
cnt = collections.Counter((o["culture"], o["reason"] or "keep") for o in out)
for cc in ["KR", "IN", "EG", "ID", "RO", "RU"]:
    print(cc, {k[1]: v for k, v in sorted(cnt.items()) if k[0] == cc})
print("keep", sum(o["keep"] for o in out), "/", len(out))
