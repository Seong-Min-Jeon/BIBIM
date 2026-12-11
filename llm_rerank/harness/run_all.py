#!/usr/bin/env python3
"""Supervisor: keeps one run_llm.py process alive per run until every block of that run is complete.

    python -I run_all.py [--per-cli 4] [--workers 2] [run ...]

A run starts only when its folder holds a file named READY. At most --per-cli runs of each CLI go at once;
the others wait for a free slot. A run_llm.py process that exits early is started again after ten minutes.
Stop everything: create a file named STOP in this folder. Log: _logs/supervisor.log
"""
import argparse
import datetime
import os
import re
import subprocess
import sys
import time

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)      # needed under python -I, which leaves the script folder off the path
import run_llm  # noqa: E402

LOG = os.path.join(BASE, "_logs", "supervisor.log")


def log(msg):
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"{datetime.datetime.now().astimezone().isoformat(timespec='seconds')} {msg}\n")


def progress(run):
    r = subprocess.run([sys.executable, "-I", "pooling_v4_lang/judge/tools/jt.py", "status", run], cwd=os.path.join(BASE, run),
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    m = re.search(r"^main:.*?blocks complete (\d+)/(\d+)", r.stdout or "", re.M)   # the pilot line comes first and must not match
    return (int(m.group(1)), int(m.group(2))) if m else (0, -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--per-cli", type=int, default=4)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    runs = a.runs or list(run_llm.RUNS)
    procs, last_exit, restarts, finished = {}, {}, {}, set()
    log(f"supervisor start pid={os.getpid()} runs={runs} per_cli={a.per_cli} workers={a.workers}")
    while True:
        stop = os.path.exists(os.path.join(BASE, "STOP"))
        for r in runs:
            pr = procs.get(r)
            if pr is not None and pr.poll() is not None:
                done, total = progress(r)
                log(f"{r} process ended (code {pr.returncode}) blocks {done}/{total}")
                last_exit[r] = time.time()
                procs.pop(r)
                if done == total:
                    finished.add(r)
        for r in runs:
            if stop or r in finished or r in procs:
                continue
            if not os.path.exists(os.path.join(BASE, r, "READY")):
                continue
            if r not in last_exit:
                done, total = progress(r)
                if done == total:
                    finished.add(r)
                    log(f"{r} already complete {done}/{total}")
                    continue
            cli = run_llm.RUNS[r][0]
            if sum(1 for q in procs if run_llm.RUNS[q][0] == cli) >= a.per_cli:
                continue
            if r in last_exit and time.time() - last_exit[r] < 600:
                continue
            restarts[r] = restarts.get(r, -1) + 1
            if restarts[r] > 40:
                continue
            procs[r] = subprocess.Popen([sys.executable, "-I", "run_llm.py", r, "--workers", str(a.workers)], cwd=BASE,
                                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
            log(f"{r} started pid={procs[r].pid} (start #{restarts[r] + 1})")
        if not procs and (stop or all(r in finished for r in runs)):
            log("supervisor end: " + ("STOP file" if stop else "all runs complete"))
            return
        time.sleep(60)


if __name__ == "__main__":
    main()
