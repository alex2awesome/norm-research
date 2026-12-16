#!/usr/bin/env python3
"""Batched, resumable Codex calls for the pool extension (2026-11-11).

Input : JSONL, one job per line: {"id": str, "input": str}
Output: JSONL, one line per finished job: {"id": str, "output": str}
Each Codex call carries --batch jobs under one shared instruction file and must return a JSON
object {"<id>": "<text>", ...}. Missing or unparsable ids stay undone and are retried on the
next run. Stops (exit 75) when the subscription reports a usage limit.

  python3 codex_batch.py --jobs J.jsonl --out O.jsonl --instruction I.txt --batch 6 --workers 2
"""
import argparse, json, os, re, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

QUOTA = re.compile(r"usage limit|rate limit reached|try again at", re.I)
LOCK = Lock()


def call(prompt, model, effort, timeout):
    with tempfile.TemporaryDirectory() as td:
        last = Path(td) / "last.txt"
        cmd = ["codex", "exec", "--model", model, "-c", f'model_reasoning_effort="{effort}"', "-c", 'web_search="disabled"',
               "--sandbox", "read-only", "--skip-git-repo-check", "--ephemeral", "-C", td, "-o", str(last), "-"]
        try:
            p = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return None, "timeout"
        log = (p.stdout or "") + (p.stderr or "")
        if QUOTA.search(log) and not last.exists():
            return None, "quota"
        return (last.read_text() if last.exists() else None), ("ok" if last.exists() else f"rc={p.returncode}: {log[-300:]}")


def parse(txt):
    if not txt:
        return {}
    m = re.search(r"\{.*\}", txt, re.S)
    if not m:
        return {}
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        # LaTeX in a JSON string: a lone backslash before a non-escape letter (\alpha, \(, \{) is invalid JSON; double it and retry
        # (scan escapes left to right so an already-escaped "\\ge" stays one unit; "\u" counts only with four hex digits)
        fix = lambda e: e.group(0) if re.fullmatch(r'\\(u[0-9a-fA-F]{4}|["\\/bfnrt])', e.group(0)) else "\\" + e.group(0)
        try:
            d = json.loads(re.sub(r'\\(u[0-9a-fA-F]{4}|.)', fix, m.group(0), flags=re.S))
        except json.JSONDecodeError:
            return {}
    return {str(k): v for k, v in d.items() if isinstance(v, str) and v.strip()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True); ap.add_argument("--out", required=True); ap.add_argument("--instruction", required=True)
    ap.add_argument("--batch", type=int, default=6); ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--model", default="gpt-5.6-sol"); ap.add_argument("--effort", default="low")
    ap.add_argument("--timeout", type=int, default=900); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    jobs = [json.loads(l) for l in open(a.jobs) if l.strip()]
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["id"] for l in open(a.out) if l.strip()}
    todo = [j for j in jobs if j["id"] not in done]
    if a.limit:
        todo = todo[:a.limit]
    instr = Path(a.instruction).read_text().strip()
    batches = [todo[i:i + a.batch] for i in range(0, len(todo), a.batch)]
    print(f"{len(jobs)} jobs, {len(done)} done, {len(todo)} to run in {len(batches)} calls", flush=True)
    stop = {"quota": False}; t0 = time.time(); n_ok = [0]

    def run(b):
        if stop["quota"]:
            return
        body = "\n\n".join(f"<item id=\"{j['id']}\">\n{j['input']}\n</item>" for j in b)
        prompt = (f"{instr}\n\nReturn ONLY one JSON object that maps each item id to your text for that item, "
                  f"with exactly these keys: {json.dumps([j['id'] for j in b])}. No commentary, no code fence.\n\n{body}\n")
        txt, status = call(prompt, a.model, a.effort, a.timeout)
        if status == "quota":
            stop["quota"] = True; print("QUOTA_HIT", flush=True); return
        got = parse(txt); ids = {j["id"] for j in b}
        with LOCK:
            with open(a.out, "a") as f:
                for k, v in got.items():
                    if k in ids:
                        f.write(json.dumps({"id": k, "output": v.strip()}) + "\n"); n_ok[0] += 1
            print(f"call {status}: {len(set(got) & ids)}/{len(b)} items; total {n_ok[0]}/{len(todo)} in {time.time() - t0:.0f}s", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(run, batches))
    if stop["quota"]:
        sys.exit(75)
    print("CODEX_BATCH_DONE" if n_ok[0] == len(todo) else f"CODEX_BATCH_PARTIAL {n_ok[0]}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
