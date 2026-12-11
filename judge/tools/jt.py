"""판정 보조 도구. 점수는 매기지 않는다. 출력은 영문(ASCII)만 쓴다.

python -I pooling_v4_lang/judge/tools/jt.py verify  <JUDGE>
python -I pooling_v4_lang/judge/tools/jt.py status  <JUDGE> [--rows N]
python -I pooling_v4_lang/judge/tools/jt.py next    <JUDGE> <pilot|main> <K> [--rows N]
python -I pooling_v4_lang/judge/tools/jt.py append  <JUDGE> <out_name>
python -I pooling_v4_lang/judge/tools/jt.py check   <JUDGE> <task_id> [<task_id> ...]   (읽기만)
python -I pooling_v4_lang/judge/tools/jt.py close   <JUDGE> <task_id> [<task_id> ...]   (done 또는 released로 닫음)
python -I pooling_v4_lang/judge/tools/jt.py release <JUDGE> <task_id|open>
python -I pooling_v4_lang/judge/tools/jt.py stats   <JUDGE> <pilot|main> [--rows N]
python -I pooling_v4_lang/judge/tools/jt.py merge   <JUDGE> [--rows N]
python -I pooling_v4_lang/judge/tools/jt.py repair  <JUDGE>

--rows N : pairs_blind.csv 앞쪽 N행만 대상으로 한다 (예: 28x8 = 33569). 한 번 주면
           labels/<JUDGE>/config.json 에 저장되어 이후 명령에도 적용된다.
"""
import collections
import csv
import datetime
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROMPT_VERSION = "judge-v1"
FLAGS = {"query_image_unreadable", "cand_image_unreadable", "not_a_meme", "needs_cultural_knowledge"}
KEYS = ["pair_id", "judge", "model", "prompt_version", "status", "score", "low_confidence", "flags",
        "query_meaning", "cand_meaning", "relation", "ts"]
CULTURE = {
    "KR": "한국 (한국어)",
    "IN": "인도 (영어·힌디어 혼용)",
    "EG": "이집트 (이집트 방언 아랍어)",
    "ID": "인도네시아 (인도네시아어)",
    "RO": "루마니아 (루마니아어)",
    "RU": "러시아 (러시아어)",
}
CULTURE_NOTE = {
    "RU": "이 문화권의 후보 문구는 사람이 검수하지 않은 자동 OCR이라 라틴·키릴 글자 혼동 등 오류가 많다. 이미지 속 글자를 직접 읽는다.",
}
PILOT_MAX_PAIRS, PILOT_MAX_BLOCKS = 30, 10
KST = datetime.timezone(datetime.timedelta(hours=9))


def now():
    return datetime.datetime.now(KST).isoformat(timespec="seconds")


def die(msg):
    print("ERROR: " + msg)
    sys.exit(1)


def load_pairs():
    with open(os.path.join(ROOT, "judge", "pairs_blind.csv"), encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    blocks, order = {}, []
    for i, r in enumerate(rows):
        r["row"] = i + 1
        key = (r["query_id"], r["culture"])
        if key not in blocks:
            blocks[key] = f"B{len(order) + 1:04d}"
            order.append(key)
        r["block"] = blocks[key]
    return rows


def load_pilot():
    with open(os.path.join(ROOT, "judge", "pilot_pair_ids.txt"), encoding="utf-8") as f:
        return {l.strip() for l in f if l.strip()}


def load_view():
    with open(os.path.join(ROOT, "judge", "image_map.csv"), encoding="utf-8", newline="") as f:
        return {r["file"]: r["view_file"] for r in csv.DictReader(f)}


def absp(view, rel):
    """판정 때 열 이미지의 절대 경로 (변환본이 있으면 변환본)."""
    return os.path.normpath(os.path.join(ROOT, view.get(rel, rel)))


def show(path):
    """화면에 찍을 경로. 작업 폴더(pooling_v4_lang의 상위) 기준 상대 경로라 영문만 나온다."""
    return os.path.relpath(path, os.path.dirname(ROOT)).replace(os.sep, "/")


def jdir(judge, *p):
    return os.path.join(ROOT, "labels", judge, *p)


def part_path(judge, r):
    return jdir(judge, "parts", f"{r['query_id']}__{r['culture']}.jsonl")


def load_records(judge):
    """parts의 기록을 모은다. 깨진 줄은 (파일, 줄 번호, 마지막 줄 여부)로 따로 돌려준다."""
    recs, broken = {}, []
    for path in sorted(glob.glob(jdir(judge, "parts", "*.jsonl"))):
        with open(path, encoding="utf-8") as f:
            lines = f.read().split("\n")
        if lines and lines[-1] == "":
            lines.pop()
        for n, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                d = json.loads(line)
                recs[d["pair_id"]] = d
            except (ValueError, KeyError, TypeError):
                broken.append((os.path.basename(path), n, n == len(lines)))
    return recs, broken


def targets(rows, phase, nrows, pilot):
    if phase == "pilot":
        return [r for r in rows if r["pair_id"] in pilot]
    return [r for r in rows if r["row"] <= nrows]


def load_tasks(judge):
    tasks = {}
    for path in sorted(glob.glob(jdir(judge, "tasks", "*.json"))):
        with open(path, encoding="utf-8") as f:
            t = json.load(f)
        tasks[t["task_id"]] = t
    return tasks


def save_task(judge, t):
    with open(jdir(judge, "tasks", t["task_id"] + ".json"), "w", encoding="utf-8") as f:
        json.dump(t, f, ensure_ascii=False, indent=1)


def one_line(s):
    return " ".join(s.split())


def write_task_md(judge, t, rows_by_id, view):
    out_dir = jdir(judge, "tmp", "out")
    lines = [
        f"# 과제 {t['task_id']} (판정자 {judge})",
        "",
        f"- 판정할 pair: {len(t['pair_ids'])}개, 블록 {len(t['blocks'])}개",
        f"- 기록 파일: {os.path.join(out_dir, t['task_id'])}_<k>.jsonl   (k = 1, 2, 3 ... 묶음마다 새 번호)",
        f"- 기록 명령: python -I pooling_v4_lang/judge/tools/jt.py append {judge} {t['task_id']}_<k>",
        f"- 확인 명령: python -I pooling_v4_lang/judge/tools/jt.py check {judge} {t['task_id']}",
        "",
    ]
    by_block = collections.defaultdict(list)
    for pid in t["pair_ids"]:
        by_block[rows_by_id[pid]["block"]].append(rows_by_id[pid])
    for b in t["blocks"]:
        rs = by_block[b]
        q = rs[0]
        cc = q["culture"]
        lines += [f"## 블록 {b}: 후보 {len(rs)}개", ""]
        if cc in CULTURE_NOTE:
            lines += [f"참고: {CULTURE_NOTE[cc]}", ""]
        qt = one_line(q["query_text"]) or "(제공되지 않음. 이미지 속 글자를 직접 읽으세요)"
        lines += ["[질의 밈: 영어권]", f"문구(OCR + 게시물 제목): {qt}", f"이미지: {absp(view, q['query_file'])}", ""]
        for r in rs:
            ct = one_line(r["cand_text"]) or "(제공되지 않음. 이미지 속 글자를 직접 읽으세요)"
            lines += [f"[후보 밈: {CULTURE[cc]}]", f"pair_id: {r['pair_id']}", f"문구(OCR): {ct}",
                      f"이미지: {absp(view, r['cand_file'])}", ""]
    path = jdir(judge, "tasks", t["task_id"] + ".md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path


def cmd_verify(judge, rows, nrows, pilot):
    view = load_view()
    files = sorted({r["query_file"] for r in rows} | {r["cand_file"] for r in rows})
    missing = [f for f in files if not os.path.exists(os.path.join(ROOT, f))]
    vmissing = [v for v in view.values() if not os.path.exists(os.path.join(ROOT, v))]
    blocks = collections.Counter(r["block"] for r in rows)
    print("time:", now())
    print("pairs_blind rows:", len(rows), dict(sorted(collections.Counter(r["culture"] for r in rows).items())))
    print("blocks:", len(blocks), "pairs per block min/max:", min(blocks.values()), max(blocks.values()))
    print("pilot pairs:", len(pilot), "in pairs_blind:", sum(1 for r in rows if r["pair_id"] in pilot))
    print("image files:", len(files), "missing:", len(missing), missing[:5])
    print("converted view files:", len(view), "missing:", len(vmissing), vmissing[:5])
    samples = {}
    for r in rows:
        ext = os.path.splitext(r["cand_file"])[1].lower()
        key = "converted" if r["cand_file"] in view else ext
        samples.setdefault(key, show(absp(view, r["cand_file"])))
    print("one query image to open:", show(absp(view, rows[0]["query_file"])))
    for k, v in sorted(samples.items()):
        print(f"sample candidate ({k}):", v)


def cmd_status(judge, rows, nrows, pilot):
    recs, broken = load_records(judge)
    tasks = load_tasks(judge)
    print("time:", now(), " judge:", judge, " rows:", nrows)
    for phase in ("pilot", "main"):
        tg = targets(rows, phase, nrows, pilot)
        done = sum(1 for r in tg if r["pair_id"] in recs)
        blk = collections.defaultdict(lambda: [0, 0])
        for r in tg:
            blk[r["block"]][0] += 1
            blk[r["block"]][1] += r["pair_id"] in recs
        full = sum(1 for a, b in blk.values() if a == b)
        part = sum(1 for a, b in blk.values() if 0 < b < a)
        print(f"{phase}: pairs {done}/{len(tg)}  blocks complete {full}/{len(blk)}  partial {part}")
    st = collections.Counter(t["status"] for t in tasks.values())
    print("tasks:", dict(st), " open:", [t for t, v in tasks.items() if v["status"] == "open"][:30])
    print("records:", len(recs), " status:", dict(collections.Counter(d.get("status") for d in recs.values())))
    print("models in records:", dict(collections.Counter(str(d.get("model")) for d in recs.values())))
    print("broken lines:", len(broken), broken[:5])


def cmd_next(judge, rows, nrows, pilot, phase, k):
    recs, broken = load_records(judge)
    if broken:
        die(f"broken lines in parts {broken[:5]}. Run repair first.")
    os.makedirs(jdir(judge, "tasks"), exist_ok=True)
    os.makedirs(jdir(judge, "tmp", "out"), exist_ok=True)
    tasks = load_tasks(judge)
    claimed = {b for t in tasks.values() if t["status"] == "open" for b in t["blocks"]}
    remain = collections.OrderedDict()
    for r in targets(rows, phase, nrows, pilot):
        if r["pair_id"] not in recs and r["block"] not in claimed:
            remain.setdefault(r["block"], []).append(r["pair_id"])
    seq = 1 + sum(1 for t in tasks if t.startswith(phase + "-"))
    rows_by_id = {r["pair_id"]: r for r in rows}
    view = load_view()
    made = 0
    items = list(remain.items())
    i = 0
    while made < k and i < len(items):
        blocks, pids = [], []
        while i < len(items):
            b, ps = items[i]
            if blocks and (phase == "main" or len(blocks) >= PILOT_MAX_BLOCKS
                           or len(pids) + len(ps) > PILOT_MAX_PAIRS):
                break
            blocks.append(b)
            pids += ps
            i += 1
        t = {"task_id": f"{phase}-{seq:04d}", "phase": phase, "blocks": blocks, "pair_ids": pids,
             "status": "open", "created": now()}
        save_task(judge, t)
        path = write_task_md(judge, t, rows_by_id, view)
        print(f"{t['task_id']} blocks={len(blocks)} pairs={len(pids)} file={show(path)}")
        seq += 1
        made += 1
    if made == 0:
        print(f"no remaining {phase} pairs to hand out (open tasks hold {len(claimed)} blocks)")


def validate(judge, d, rows_by_id):
    if not isinstance(d, dict):
        return "not a JSON object"
    extra = set(d) - set(KEYS)
    if extra:
        return f"unknown keys {sorted(extra)}"
    need = ["pair_id", "model", "status", "score", "low_confidence", "flags", "query_meaning", "cand_meaning",
            "relation"]
    miss = [x for x in need if x not in d]
    if miss:
        return f"missing keys {miss}"
    if d["pair_id"] not in rows_by_id:
        return "pair_id not in pairs_blind.csv"
    if d.get("judge", judge) != judge:
        return f"judge must be {judge}"
    if d.get("prompt_version", PROMPT_VERSION) != PROMPT_VERSION:
        return f"prompt_version must be {PROMPT_VERSION}"
    if d["status"] not in ("ok", "refused"):
        return "status must be ok or refused"
    if d["status"] == "ok" and (type(d["score"]) is not int or d["score"] not in (0, 1, 2, 3)):
        return "score must be 0, 1, 2 or 3"
    if d["status"] == "refused" and d["score"] is not None:
        return "score must be null when refused"
    if type(d["low_confidence"]) is not bool:
        return "low_confidence must be true or false"
    if not isinstance(d["flags"], list) or not set(d["flags"]) <= FLAGS:
        return f"flags must be a list of {sorted(FLAGS)}"
    if d["model"] is not None and not isinstance(d["model"], str):
        return "model must be a string or null"
    for x in ("query_meaning", "cand_meaning", "relation"):
        if not isinstance(d[x], str):
            return f"{x} must be a string"
    if d["status"] == "ok" and not all(d[x].strip() for x in ("query_meaning", "cand_meaning", "relation")):
        return "query_meaning, cand_meaning, relation must not be empty"
    if not d["relation"].strip():
        return "relation must not be empty"
    return None


def cmd_append(judge, rows, name):
    name = os.path.basename(name)
    if not name.endswith(".jsonl"):
        name += ".jsonl"
    src = jdir(judge, "tmp", "out", name)
    if not os.path.exists(src):
        die(f"file not found: {show(src)}")
    rows_by_id = {r["pair_id"]: r for r in rows}
    recs, broken = load_records(judge)
    if broken:
        die(f"broken lines in parts {broken[:5]}. Run repair first.")
    with open(src, encoding="utf-8-sig") as f:
        raw = [l for l in f.read().split("\n") if l.strip()]
    if not raw:
        die("file is empty")
    out, errs, seen = [], [], set()
    for n, line in enumerate(raw, 1):
        try:
            d = json.loads(line)
        except ValueError as e:
            errs.append(f"line {n}: invalid JSON ({e.msg})")
            continue
        e = validate(judge, d, rows_by_id)
        if e:
            errs.append(f"line {n} ({d.get('pair_id') if isinstance(d, dict) else '?'}): {e}")
            continue
        if d["pair_id"] in recs:
            errs.append(f"line {n} ({d['pair_id']}): already recorded. Remove this line; do not judge it again.")
            continue
        if d["pair_id"] in seen:
            errs.append(f"line {n} ({d['pair_id']}): duplicated in this file")
            continue
        seen.add(d["pair_id"])
        d.setdefault("judge", judge)
        d.setdefault("prompt_version", PROMPT_VERSION)
        d.setdefault("ts", now())
        out.append({key: d[key] for key in KEYS})
    if errs:
        print("REJECTED: nothing was appended. Fix the file and run append again.")
        for e in errs:
            print("  " + e)
        sys.exit(1)
    os.makedirs(jdir(judge, "parts"), exist_ok=True)
    for d in out:
        path = part_path(judge, rows_by_id[d["pair_id"]])
        lead = ""
        if os.path.exists(path) and os.path.getsize(path):
            with open(path, "rb") as f:
                f.seek(-1, 2)
                lead = "" if f.read(1) == b"\n" else "\n"
        with open(path, "a", encoding="utf-8", newline="\n") as f:
            f.write(lead + json.dumps(d, ensure_ascii=False) + "\n")
    print(f"appended {len(out)} records: {', '.join(d['pair_id'] for d in out)}")


def cmd_check(judge, ids, close):
    """check 는 읽기만 한다. close 는 지휘 에이전트가 하위 에이전트가 끝난 뒤 과제를 닫을 때 쓴다."""
    recs, broken = load_records(judge)
    tasks = load_tasks(judge)
    for tid in ids:
        if tid not in tasks:
            print(f"{tid}: unknown task")
            continue
        t = tasks[tid]
        missing = [p for p in t["pair_ids"] if p not in recs]
        models = collections.Counter(str(recs[p].get("model")) for p in t["pair_ids"] if p in recs)
        scores = collections.Counter(recs[p].get("score") for p in t["pair_ids"] if p in recs)
        if missing:
            msg = f"{tid}: INCOMPLETE {len(t['pair_ids']) - len(missing)}/{len(t['pair_ids'])} missing={missing[:10]}"
            if close:
                t["status"] = "released"
                msg += f"  -> released; next will hand out the {len(missing)} missing pairs again"
            print(msg)
        else:
            if close:
                t["status"] = "done"
            print(f"{tid}: complete {len(t['pair_ids'])} pairs  scores={dict(sorted(scores.items(), key=str))}  "
                  f"models={dict(models)}" + ("  -> done" if close else ""))
        if close:
            t["closed"] = now()
            save_task(judge, t)
    if broken:
        print("broken lines:", broken[:5])


def cmd_release(judge, what):
    tasks = load_tasks(judge)
    sel = [t for t in tasks.values() if t["status"] == "open" and (what == "open" or t["task_id"] == what)]
    for t in sel:
        t["status"] = "released"
        t["released"] = now()
        save_task(judge, t)
    print("released:", [t["task_id"] for t in sel])


def dist(recs, rs):
    c = collections.Counter(recs[r["pair_id"]]["score"] for r in rs if r["pair_id"] in recs)
    n = sum(c.values())
    if not n:
        return "n=0"
    return f"n={n} " + " ".join(f"{s}:{c[s]}({100 * c[s] / n:.1f}%)" for s in (0, 1, 2, 3)) + f" refused:{c[None]}"


def cmd_stats(judge, rows, nrows, pilot, phase):
    recs, _ = load_records(judge)
    tg = targets(rows, phase, nrows, pilot)
    done = [r for r in tg if r["pair_id"] in recs]
    print(f"{phase}: recorded {len(done)}/{len(tg)}")
    print("all:", dist(recs, tg))
    for cc in CULTURE:
        print(f"{cc}:", dist(recs, [r for r in tg if r["culture"] == cc]))
    lc = sum(1 for r in done if recs[r["pair_id"]]["low_confidence"])
    print(f"low_confidence: {lc} ({100 * lc / max(1, len(done)):.1f}%)")
    print("flags:", dict(collections.Counter(f for r in done for f in recs[r["pair_id"]]["flags"])))
    ts = sorted(recs[r["pair_id"]]["ts"] for r in done)
    if ts:
        print("first ts:", ts[0], " last ts:", ts[-1])


def cmd_merge(judge, rows, nrows):
    recs, broken = load_records(judge)
    if broken:
        die(f"broken lines in parts {broken[:5]}. Run repair first.")
    rows_by_id = {r["pair_id"]: r for r in rows}
    bad = [p for p, d in recs.items() if validate(judge, d, rows_by_id)]
    tg = [r["pair_id"] for r in rows if r["row"] <= nrows]
    missing = [p for p in tg if p not in recs]
    out = os.path.join(ROOT, "labels", f"labels_{judge}.jsonl")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for p in sorted(recs):
            f.write(json.dumps(recs[p], ensure_ascii=False) + "\n")
    print(f"wrote {len(recs)} records to {show(out)}")
    print(f"target rows {nrows}: missing {len(missing)} {missing[:10]}")
    print(f"invalid records: {len(bad)} {bad[:10]}")
    print("records outside target rows:", len(set(recs) - set(tg)))


def cmd_repair(judge):
    _, broken = load_records(judge)
    fixed = []
    for name, n, last in broken:
        if not last:
            print(f"{name} line {n}: broken line in the middle. Not touched. Report it to the user.")
            continue
        path = jdir(judge, "parts", name)
        with open(path, encoding="utf-8") as f:
            lines = f.read().split("\n")
        if lines and lines[-1] == "":
            lines.pop()
        lines.pop()
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write("".join(l + "\n" for l in lines))
        fixed.append(f"{name}:{n}")
    print("removed broken last lines:", fixed, " Judge those pairs again (next will hand them out).")


def main():
    sys.stdout.reconfigure(encoding="ascii", errors="backslashreplace")
    a = sys.argv[1:]
    nrows = None
    if "--rows" in a:
        i = a.index("--rows")
        nrows = int(a[i + 1])
        del a[i:i + 2]
    if len(a) < 2:
        print(__doc__)
        sys.exit(1)
    cmd, judge = a[0], a[1]
    if not judge.isascii() or not judge.isalnum() or judge != judge.lower():
        die("JUDGE must be one lowercase word (letters/digits)")
    rows = load_pairs()
    cfg_path = jdir(judge, "config.json")
    if nrows:  # --rows 는 한 번 주면 저장되어 이후 명령에도 쓰인다
        os.makedirs(jdir(judge), exist_ok=True)
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump({"rows": nrows}, f)
    elif os.path.exists(cfg_path):
        with open(cfg_path, encoding="utf-8") as f:
            nrows = json.load(f)["rows"]
    nrows = nrows or len(rows)
    pilot = load_pilot()
    if cmd == "verify":
        cmd_verify(judge, rows, nrows, pilot)
    elif cmd == "status":
        cmd_status(judge, rows, nrows, pilot)
    elif cmd == "next" and len(a) == 4 and a[2] in ("pilot", "main"):
        cmd_next(judge, rows, nrows, pilot, a[2], int(a[3]))
    elif cmd == "append" and len(a) == 3:
        cmd_append(judge, rows, a[2])
    elif cmd in ("check", "close") and len(a) >= 3:
        cmd_check(judge, a[2:], cmd == "close")
    elif cmd == "release" and len(a) == 3:
        cmd_release(judge, a[2])
    elif cmd == "stats" and len(a) == 3 and a[2] in ("pilot", "main"):
        cmd_stats(judge, rows, nrows, pilot, a[2])
    elif cmd == "merge":
        cmd_merge(judge, rows, nrows)
    elif cmd == "repair":
        cmd_repair(judge)
    else:
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()
