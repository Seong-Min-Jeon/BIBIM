#!/usr/bin/env python3
"""Progress of the LLM re-ranker runs, read from the runner's logs.

    python -I status.py
"""
import datetime
import glob
import json
import os
import sys

BASE = os.path.dirname(os.path.abspath(__file__))
TOTAL = 336


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass
    now = datetime.datetime.now().astimezone()
    print(f"{now:%Y-%m-%d %H:%M}   blocks of {TOTAL} | failed sessions | limit waits | blocks with every image opened | "
          f"min/block (last 20) | est. hours left")
    for path in sorted(glob.glob(os.path.join(BASE, "_logs", "*", "tasks.jsonl"))):
        run = os.path.basename(os.path.dirname(path))
        rows = [json.loads(line) for line in open(path, encoding="utf-8")]
        ok = [d for d in rows if d.get("ok")]
        fail = len(rows) - len(ok)
        lim = sum(1 for d in rows if d.get("limited"))
        aud = [d for d in ok if ("img_shown" in d and d.get("rollout_found")) or ("img_shown" not in d and "img_viewed" in d)]
        full = sum(1 for d in aud if d.get("img_shown", d.get("img_viewed")) >= d.get("img_expected", 0))
        cost = sum(d.get("cost") or 0 for d in rows)
        last = ok[-20:]
        left = ""
        rate = ""
        if len(last) >= 2:
            t0 = datetime.datetime.fromisoformat(last[0]["start"])
            t1 = datetime.datetime.fromisoformat(last[-1]["start"]) + datetime.timedelta(seconds=last[-1]["seconds"])
            per = (t1 - t0).total_seconds() / len(last)          # wall-clock seconds per finished block
            rate = f"{per / 60:.1f}"
            idle = (now - t1).total_seconds() / 60
            left = f"{per * (TOTAL - len(ok)) / 3600:.1f}" + (f"  (no block for {idle:.0f} min)" if idle > 20 and len(ok) < TOTAL else "")
        print(f"{run:14s} {len(ok):3d} | {fail:2d} | {lim:2d} | {full}/{len(aud)} | {rate:>4s} | {left}"
              + (f" | notional ${cost:.0f}" if cost else ""))
    sup = os.path.join(BASE, "_logs", "supervisor.log")
    if os.path.exists(sup):
        tail = open(sup, encoding="utf-8").read().splitlines()[-3:]
        print("supervisor log (last lines):")
        for line in tail:
            print("  " + line[:160])
    if os.path.exists(os.path.join(BASE, "STOP")):
        print("STOP file present: no new blocks are started")


if __name__ == "__main__":
    main()
