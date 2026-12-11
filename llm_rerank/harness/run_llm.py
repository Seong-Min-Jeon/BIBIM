#!/usr/bin/env python3
"""Run one LLM as a re-ranker with the judging kit: one fresh CLI session per block.

This script plays the role of the coordinating agent of AGENT.md section 5.3. It asks jt.py for the next
task (one block), starts a non-interactive CLI session with the four-line sub-agent message, and closes the
task when the session ends. It never scores anything itself.

For every task it also writes an audit line to _logs/<run>/tasks.jsonl: which of the task's images the
session opened, and every tool call that was not part of the protocol.

Usage (from this folder):
    python -I run_llm.py <run> [--workers 2] [--max-tasks N]
    python -I run_llm.py --list

Stop: create a file named STOP in this folder (all runs) or in the run folder (that run). Running tasks
finish first.
"""
import argparse
import datetime
import glob
import json
import os
import re
import subprocess
import sys
import threading
import time

BASE = os.path.dirname(os.path.abspath(__file__))
def _first(patterns):
    for pat in patterns:
        hits = glob.glob(pat)
        if hits:
            return sorted(hits)[-1]
    return patterns[0]


_LOCAL, _ROAM = os.environ.get("LOCALAPPDATA", ""), os.environ.get("APPDATA", "")
CODEX_JS = _first([os.path.join(_ROAM, "npm", "node_modules", "@openai", "codex", "bin", "codex.js"),
                   os.path.join(_LOCAL, "Packages", "Claude_*", "LocalCache", "Roaming", "npm", "node_modules", "@openai",
                                "codex", "bin", "codex.js")])
CODEX_SESSIONS = os.path.join(os.path.expanduser("~"), ".codex", "sessions")
ROWS = 8641            # first 56 queries x 6 cultures
TASK_TIMEOUT = 45 * 60

# run name -> (cli, model, reasoning effort)
RUNS = {
    "haiku55low": ("claude", "claude-haiku-5-5", "low"),
    "haiku55med": ("claude", "claude-haiku-5-5", "medium"),
    "haiku55high": ("claude", "claude-haiku-5-5", "high"),
    "sonnet55med": ("claude", "claude-sonnet-5-5", "medium"),
    "gpt6lunalow": ("codex", "gpt-6-luna", "low"),
    "gpt6lunamed": ("codex", "gpt-6-luna", "medium"),
    "gpt6lunahigh": ("codex", "gpt-6-luna", "high"),
    "gpt61terramed": ("codex", "gpt-6.1-terra", "medium"),
    # second wave: the previous generation of each tier
    "haiku45med": ("claude", "claude-haiku-4-5", "medium"),
    "sonnet46med": ("claude", "claude-sonnet-4-6", "medium"),
    "gpt56lunamed": ("codex", "gpt-5.6-luna", "medium"),
    "gpt56terramed": ("codex", "gpt-5.6-terra", "medium"),
}

# Codex features that could reach outside the folder or start other agents
CODEX_OFF = ["apps", "plugins", "remote_plugin", "plugin_sharing", "browser_use", "browser_use_external",
             "browser_use_full_cdp_access", "computer_use", "in_app_browser", "multi_agent", "image_generation",
             "tool_suggest", "skill_search", "hooks", "goals"]

# Told to Claude sessions only: it describes the tool restriction of this harness, nothing about judging.
CLAUDE_NOTE = ("이 세션에서 PowerShell 도구는 `python -I pooling_v4_lang/judge/tools/jt.py ...` 형태의 명령만 실행할 수 있다. "
               "다른 명령은 모두 거부된다. 파일은 Read와 Write 도구로만 읽고 쓴다.")

PROMPT = ("너는 밈 관련도 판정자 {j}의 하위 에이전트다.\n"
          "먼저 pooling_v4_lang/judge/subagent_brief.md 를 처음부터 끝까지 읽고 그대로 따른다.\n"
          "판정자 이름: {j}\n"
          "과제 파일: {f}\n")

LIMIT_RE = re.compile(r"usage limit|rate.?limit|limit reached|hit your limit|too many requests|\b429\b|overloaded|quota|"
                      r"try again (at|in|later)|resets? (at|in)", re.I)
JT_RE = re.compile(r"python(\.exe)?\s+-I\s+pooling_v4_lang[/\\]judge[/\\]tools[/\\]jt\.py\s+(append|check)\s", re.I)


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def norm(p):
    return os.path.normcase(os.path.normpath(p.strip().strip('"')))


def claude_exe():
    cands = glob.glob(os.path.join(_LOCAL, "Claude-Data", "*", "claude-code", "*", "*", "claude.exe")) + glob.glob(
        os.path.join(_LOCAL, "Packages", "Claude_*", "LocalCache", "Local", "Claude-Data", "*", "claude-code", "*", "*", "claude.exe"))
    if not cands:
        sys.exit("claude.exe not found under %LOCALAPPDATA%\\Claude-Data")

    def ver(p):
        v = os.path.basename(os.path.dirname(os.path.dirname(p)))
        return tuple(int(x) for x in re.findall(r"\d+", v))
    return max(cands, key=ver)


def json_lines(text):
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                yield json.loads(line)
            except ValueError:
                pass


class Run:
    def __init__(self, name):
        self.name = name
        self.cli, self.model, self.effort = RUNS[name]
        self.dir = os.path.join(BASE, name)
        self.kit = os.path.join(self.dir, "pooling_v4_lang")
        self.logdir = os.path.join(BASE, "_logs", name)
        os.makedirs(self.logdir, exist_ok=True)
        self.lock = threading.Lock()
        self.stop = False
        self.done = self.failed = self.given = 0
        self.backoff = 0
        self.exe = claude_exe() if self.cli == "claude" else None
        self.brief = norm(os.path.join(self.kit, "judge", "subagent_brief.md"))
        self.outdir = norm(os.path.join(self.kit, "labels", name, "tmp", "out"))

    def jt(self, *args):
        r = subprocess.run([sys.executable, "-I", "pooling_v4_lang/judge/tools/jt.py", *args], cwd=self.dir,
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        return (r.stdout or "") + (r.stderr or "")

    def log(self, msg):
        line = f"{now()} {self.name} {msg}"
        try:
            print(line, flush=True)
        except (UnicodeError, OSError):
            pass
        with open(os.path.join(self.logdir, "driver.log"), "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def stop_requested(self):
        return self.stop or os.path.exists(os.path.join(BASE, "STOP")) or os.path.exists(os.path.join(self.dir, "STOP"))

    def next_task(self):
        out = self.jt("next", self.name, "main", "1", "--rows", str(ROWS))
        m = re.search(r"^(main-\d+) blocks=(\d+) pairs=(\d+) file=(\S+)", out, re.M)
        if m:
            return m.group(1), int(m.group(3)), m.group(4)
        if "no remaining" in out:
            return None
        raise RuntimeError("unexpected jt.py next output: " + out[:300])

    # ---------- command lines ----------
    def command(self, lastmsg):
        if self.cli == "claude":
            return [self.exe, "-p", "--model", self.model, "--effort", self.effort,
                    "--output-format", "stream-json", "--verbose",
                    "--no-session-persistence", "--strict-mcp-config", "--setting-sources", "project",
                    "--tools", "Read,Write,PowerShell", "--permission-mode", "dontAsk",
                    "--allowedTools", "Read(./pooling_v4_lang/**)", "Edit(./pooling_v4_lang/labels/**)",
                    "Write(./pooling_v4_lang/labels/**)", "PowerShell(python -I pooling_v4_lang/judge/tools/jt.py *)",
                    "--disallowedTools", "WebFetch", "WebSearch", "Agent",
                    "--append-system-prompt", CLAUDE_NOTE]
        sq = os.path.join(self.logdir, "codex_state").replace("\\", "/")
        os.makedirs(sq, exist_ok=True)
        cmd = ["node", CODEX_JS, "exec", "--json", "-m", self.model, "-c", f'model_reasoning_effort="{self.effort}"',
               "-c", 'web_search="disabled"', "-c", 'windows.sandbox="elevated"', "-c", f'sqlite_home="{sq}"',
               "--ignore-user-config", "-s", "workspace-write", "--skip-git-repo-check", "-C", self.dir, "-o", lastmsg]
        for f in CODEX_OFF:
            cmd += ["--disable", f]
        return cmd + ["-"]

    def environ(self):
        env = dict(os.environ)
        if self.cli == "codex":
            # the sandbox account cannot start the user's own Python; a standard-library copy sits in the run folder
            env["PATH"] = os.path.join(self.dir, "_py") + os.pathsep + env.get("PATH", "")
        return env

    # ---------- audit ----------
    def task_images(self, path):
        text = open(os.path.join(self.dir, path), encoding="utf-8").read()
        return {norm(m) for m in re.findall(r"^이미지:\s*(.+)$", text, re.M)}

    def classify_file(self, p, task_file, images):
        p = norm(p if os.path.isabs(p) else os.path.join(self.dir, p))
        if p in images:
            return "image", p
        if p == self.brief or p == task_file or p.startswith(self.outdir):
            return "ok", p
        return "other", p

    def shell_kind(self, c, task_file, images):
        """protocol = the record or check command; read = reads only the brief, the task file or own batch files."""
        if JT_RE.search(c + " ") and not re.search(r"[;|&]", c.split("jt.py", 1)[1]):
            return "protocol"
        paths = re.findall(r"(pooling_v4_lang[/\\][^\s'\";|)]+)", c)
        if paths and all(self.classify_file(q, task_file, images)[0] == "ok" for q in paths) \
                and ".." not in c and not re.search(r"https?:|Invoke-|curl|wget|Start-Process|Remove-Item|jt\.py", c, re.I):
            return "read"
        return "other"

    def audit_claude(self, out, task_file, images, rec, trace):
        viewed, other, calls = set(), [], 0
        for d in json_lines(out):
            if d.get("type") == "assistant":
                for b in (d.get("message") or {}).get("content") or []:
                    if b.get("type") == "text":
                        trace.append({"text": b.get("text", "")[:1500]})
                    if b.get("type") != "tool_use":
                        continue
                    calls += 1
                    name, inp = b.get("name"), b.get("input") or {}
                    trace.append({"tool": name, "input": {k: str(v)[:1500] for k, v in inp.items() if k != "content"}})
                    if name in ("Read", "Write", "Edit"):
                        kind, p = self.classify_file(inp.get("file_path") or "", task_file, images)
                        if kind == "image" and name == "Read":
                            viewed.add(p)
                        elif kind != "ok":
                            other.append(f"{name} {p}"[:200])
                    elif name == "PowerShell":
                        c = inp.get("command") or ""
                        if self.shell_kind(c, task_file, images) != "protocol":
                            other.append(("PowerShell " + c)[:200])
                    else:
                        other.append(f"{name} {json.dumps(inp, ensure_ascii=False)}"[:200])
            elif d.get("type") == "result":
                rec.update(cost=d.get("total_cost_usd"), turns=d.get("num_turns"), is_error=d.get("is_error"),
                           models=list((d.get("modelUsage") or {}).keys()), result=(d.get("result") or "")[:300],
                           denials=len(d.get("permission_denials") or []))
        rec.update(tool_calls=calls)
        return viewed, other

    def audit_codex(self, out, task_file, images, rec, lastmsg, trace):
        viewed, other, calls, thread, errors = set(), [], 0, None, []
        names = {os.path.basename(q): q for q in images}
        for d in json_lines(out):
            t, it = d.get("type"), d.get("item") or {}
            if t == "thread.started":
                thread = d.get("thread_id")
            elif t == "turn.completed":
                u = d.get("usage") or {}
                rec["tokens_in"] = rec.get("tokens_in", 0) + (u.get("input_tokens") or 0)
                rec["tokens_out"] = rec.get("tokens_out", 0) + (u.get("output_tokens") or 0)
            elif t in ("error", "turn.failed"):
                errors.append(json.dumps(d, ensure_ascii=False)[:300])
            elif t == "item.completed":
                calls += it.get("type") not in ("agent_message", "reasoning")
                if it.get("type") == "command_execution":
                    c = it.get("command") or ""
                    c = c[c.find("-Command") + 9:] if "-Command" in c else c
                    trace.append({"tool": "shell", "input": c[:1500], "exit": it.get("exit_code")})
                    if self.shell_kind(c, task_file, images) == "other":
                        other.append(("shell " + c)[:200])
                elif it.get("type") == "agent_message":
                    trace.append({"text": (it.get("text") or "")[:1500]})
                elif it.get("type") == "file_change":
                    trace.append({"tool": "file_change", "input": [ch.get("path") for ch in it.get("changes") or []]})
                    for ch in it.get("changes") or []:
                        kind, p = self.classify_file(ch.get("path") or "", task_file, images)
                        if kind != "ok":
                            other.append(f"file_change {p}"[:200])
                elif it.get("type") not in ("agent_message", "reasoning", "todo_list"):
                    other.append(f"{it.get('type')} {json.dumps(it, ensure_ascii=False)}"[:200])
        rec.update(tool_calls=calls, thread=thread)
        if errors:
            rec["errors"] = errors[:3]
        # image views are only visible in the session record; read it, then remove it (it holds the images as base64)
        rollouts = glob.glob(os.path.join(CODEX_SESSIONS, "*", "*", "*", f"rollout-*{thread}.jsonl")) if thread else []
        rec["rollout_found"] = bool(rollouts)
        shown = 0          # images actually returned to the model by tool calls
        for rp in rollouts:
            with open(rp, encoding="utf-8", errors="replace") as f:
                for line in f:
                    if '"custom_tool_call' not in line and '"function_call' not in line:
                        continue
                    try:
                        p = (json.loads(line).get("payload") or {})
                    except ValueError:
                        continue
                    kind = p.get("type") or ""
                    if kind.endswith("_output"):
                        o = p.get("output")
                        shown += json.dumps(o).count('"input_image"') if not isinstance(o, str) else o.count("input_image")
                        continue
                    src = p.get("input") or p.get("arguments") or ""
                    if not isinstance(src, str):
                        src = json.dumps(src, ensure_ascii=False)
                    if p.get("name") != "exec" or "view_image" in src:
                        trace.append({"tool": p.get("name"), "input": src[:6000]})
                    if "view_image" in src:
                        low = src.lower()
                        for base, q in names.items():
                            if base in low:
                                viewed.add(q)
            try:
                os.remove(rp)
            except OSError:
                pass
        rec["img_shown"] = shown
        try:
            rec["result"] = open(lastmsg, encoding="utf-8", errors="replace").read()[:300]
        except OSError:
            rec["result"] = ""
        return viewed, other

    # ---------- one task ----------
    def run_task(self, task_id, pairs, path):
        t0 = time.time()
        lastmsg = os.path.join(self.logdir, task_id + ".last.txt")
        prompt = PROMPT.format(j=self.name, f=path)
        task_file = norm(os.path.join(self.dir, path))
        images = self.task_images(path)
        note, out = "", ""
        try:
            p = subprocess.Popen(self.command(lastmsg), cwd=self.dir, env=self.environ(), stdin=subprocess.PIPE,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            try:
                raw, _ = p.communicate(prompt.encode("utf-8"), timeout=TASK_TIMEOUT)
                out = raw.decode("utf-8", errors="replace")
            except subprocess.TimeoutExpired:
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
                note = "timeout"
        except OSError as e:
            note = f"spawn error: {e}"
        rec = {"task": task_id, "pairs": pairs, "seconds": round(time.time() - t0, 1), "note": note,
               "start": datetime.datetime.fromtimestamp(t0).astimezone().isoformat(timespec="seconds")}
        trace = []
        try:
            if self.cli == "claude":
                viewed, other = self.audit_claude(out, task_file, images, rec, trace)
            else:
                viewed, other = self.audit_codex(out, task_file, images, rec, lastmsg, trace)
        except Exception as e:  # the audit must never stop a run
            viewed, other = set(), [f"audit error: {e!r}"]
        os.makedirs(os.path.join(self.logdir, "trace"), exist_ok=True)
        with open(os.path.join(self.logdir, "trace", task_id + ".jsonl"), "w", encoding="utf-8") as f:
            for t in trace:
                f.write(json.dumps(t, ensure_ascii=False) + "\n")
        rec.update(img_expected=len(images), img_viewed=len(viewed), other_calls=other[:20])
        if os.path.exists(lastmsg):
            os.remove(lastmsg)
        with self.lock:
            closed = self.jt("close", self.name, task_id)
        ok = bool(re.search(r"\bdone\b", closed)) and "INCOMPLETE" not in closed
        rec["closed"] = closed.strip()[:160]
        rec["ok"] = ok
        tail = " ".join(str(rec.get(k, "")) for k in ("result", "errors"))
        if not rec.get("result") and not rec.get("errors"):
            tail += " " + out[-1500:]
        limited = (not ok) and bool(LIMIT_RE.search(tail))
        rec["limited"] = limited
        if not ok:   # keep the raw tail of failed sessions for diagnosis (text only, no image data)
            with open(os.path.join(self.logdir, task_id + ".fail.txt"), "w", encoding="utf-8") as f:
                f.write(re.sub(r'[A-Za-z0-9+/=]{400,}', "<data>", out)[-30000:])
        with self.lock:
            with open(os.path.join(self.logdir, "tasks.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if ok:
                self.done += 1
                self.backoff = 0
            else:
                self.failed += 1
        self.log(f"{task_id} {'ok' if ok else 'INCOMPLETE'} {rec['seconds']}s pairs={pairs} images={len(viewed)}/{len(images)}{'' if self.cli == 'claude' else ' shown=' + str(rec.get('img_shown'))} "
                 f"other={len(other)} {'LIMIT ' if limited else ''}{note}")
        return ok, limited

    def worker(self, max_tasks):
        fails = 0
        while True:
            with self.lock:
                if self.stop_requested() or (max_tasks and self.given >= max_tasks):
                    return
                task = self.next_task()
                if task is None:
                    return
                self.given += 1
            ok, limited = self.run_task(*task)
            if ok:
                fails = 0
                continue
            fails += 1
            if limited:
                with self.lock:
                    self.backoff = min(60 * 60, max(10 * 60, int(self.backoff * 1.5)))
                    wait = self.backoff
                self.log(f"usage limit suspected; sleeping {wait // 60} min")
                for _ in range(wait // 10):
                    if self.stop_requested():
                        return
                    time.sleep(10)
                fails = 0
            elif fails >= 4:
                self.log("four tasks in a row did not finish without a limit message; this worker stops")
                with self.lock:
                    self.stop = True
                return
            else:
                time.sleep(20)

    def go(self, workers, max_tasks):
        self.log(f"start cli={self.cli} model={self.model} effort={self.effort} workers={workers} max_tasks={max_tasks}")
        self.jt("status", self.name, "--rows", str(ROWS))
        rel = self.jt("release", self.name, "open")
        self.log("release open tasks: " + rel.strip()[:120])
        ts = [threading.Thread(target=self.worker, args=(max_tasks,), daemon=True) for _ in range(workers)]
        for t in ts:
            t.start()
            time.sleep(3)
        for t in ts:
            t.join()
        st = self.jt("status", self.name)
        m = re.search(r"main: pairs (\d+)/(\d+)\s+blocks complete (\d+)/(\d+)", st)
        self.log(f"end done={self.done} failed={self.failed} | " + (m.group(0) if m else st.strip()[:200]))
        if m and m.group(3) == m.group(4):
            self.log("all blocks complete; merge: " + self.jt("merge", self.name).strip()[:200])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-tasks", type=int, default=0)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list or not a.run:
        for k, v in RUNS.items():
            print(k, v)
        return
    if a.run not in RUNS:
        sys.exit(f"unknown run {a.run}")
    Run(a.run).go(a.workers, a.max_tasks)


if __name__ == "__main__":
    main()
