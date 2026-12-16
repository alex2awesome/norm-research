#!/usr/bin/env python3
"""Batched, resumable generation with a closed-weight model through its subscription command-line client (2026-11-17).

Same job files, instruction files and reply format as codex_batch.py (one call carries --batch jobs and returns one JSON
object {"<id>": "<text>"}); two backends:
  claude   `claude -p` with the client's own system prompt replaced, no tools, no settings, no session files, low effort.
           Accounts are OAuth token files given in preference order (--tokens name=path,name=path). A usage-limit reply
           retires that account for this run and the same call is retried on the next one; when none is left the run
           stops with exit 75 and can be resumed later. The token is passed in the environment, never on the command line.
  codex    `codex exec` exactly as codex_batch.py (the account is the client's own login, or CODEX_HOME).
Output: JSONL, one line per finished job {"id", "output", "account"}; ids already present are skipped.

  python3 closed_batch.py --backend claude --model claude-haiku-5-5 --tokens account1=~/.claude-account1-token.txt \\
      --jobs codex_jobs_bbc.jsonl --out closed_out_bbc__haiku55.jsonl --instruction codex_instruction_generate.txt --batch 6 --workers 2
"""
import argparse, json, os, re, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from codex_batch import parse, call as codex_call

# 2026-11-18: the per-model wording is "You've hit your Fable limit · resets Nov 21 at 3am (America/Los_Angeles)", which the first pattern missed
# (the lane then spent every remaining call on the same error instead of stopping); any "hit your ... limit" or "resets ... <time>am|pm" counts.
LIMIT = re.compile(r"hit your (\w+ )?limit|out of (extra )?usage|usage limit|resets [^.\n]{0,24}?\d{1,2}(:\d\d)?\s?(am|pm)|out of usage credits", re.I)
SYSTEM = "You are a writer. Carry out the writing tasks in the user's message exactly as instructed and reply in the format it asks for."
LOCK = Lock()
FABLE_ONLY_ACCOUNTS = {"account2"}


def claude_call(prompt, model, token, timeout, effort):
    env = {k: v for k, v in os.environ.items() if not (k.startswith("CLAUDE") or k.startswith("ANTHROPIC"))}
    with tempfile.TemporaryDirectory() as td:
        env["CLAUDE_CODE_OAUTH_TOKEN"] = token; env["CLAUDE_CONFIG_DIR"] = str(Path(td) / "cfg"); out = Path(td) / "out.json"
        cmd = ["claude", "-p", "--model", model, "--system-prompt", SYSTEM, "--tools", "", "--output-format", "json", "--no-session-persistence",
               "--strict-mcp-config", "--setting-sources", "", "--effort", effort]
        try:
            with open(out, "w") as fo:                                   # the client's piped stdout can truncate: write to a file
                p = subprocess.run(cmd, input=prompt, stdout=fo, stderr=subprocess.PIPE, text=True, timeout=timeout, cwd=td, env=env)
        except subprocess.TimeoutExpired:
            return None, "timeout"
        raw = out.read_text() if out.exists() else ""
    try:
        j = json.loads(raw)
    except json.JSONDecodeError:
        return None, ("limit" if LIMIT.search(raw + (p.stderr or "")) else f"rc={p.returncode}: {(raw + (p.stderr or ''))[-200:]}")
    res = j.get("result") or ""
    if j.get("is_error") or p.returncode != 0:
        return None, ("limit" if LIMIT.search(res) else f"error: {res[:200]}")
    return res, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required=True, choices=["claude", "codex"]); ap.add_argument("--model", required=True)
    ap.add_argument("--jobs", required=True); ap.add_argument("--out", required=True); ap.add_argument("--instruction", required=True)
    ap.add_argument("--batch", type=int, default=6); ap.add_argument("--workers", type=int, default=2); ap.add_argument("--effort", default="low")
    ap.add_argument("--timeout", type=int, default=900); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--tokens", default="")
    a = ap.parse_args()
    accounts = []
    for spec in filter(None, a.tokens.split(",")):
        name, path = spec.split("=", 1); tok = "".join(Path(os.path.expanduser(path)).read_text().split())
        assert len(tok) > 50, f"token file for {name} looks empty"; accounts.append((name, tok))
    # 2026-11-18: Claude models other than Fable use only the account1 account (it has much more non-Fable usage).
    # So the second account is drawn on for Fable only; every other Claude model stops at a limit on account1 and waits.
    if a.backend == "claude" and "fable" not in a.model:
        accounts = [x for x in accounts if x[0] not in FABLE_ONLY_ACCOUNTS]
    assert a.backend == "codex" or accounts, "--tokens is required for the claude backend"
    retired = set()
    jobs = [json.loads(l) for l in open(a.jobs) if l.strip()]
    done = {json.loads(l)["id"] for l in open(a.out) if l.strip()} if os.path.exists(a.out) else set()
    todo = [j for j in jobs if j["id"] not in done][: a.limit or None]
    instr = Path(a.instruction).read_text().strip(); batches = [todo[i:i + a.batch] for i in range(0, len(todo), a.batch)]
    print(f"{a.backend} {a.model}: {len(jobs)} jobs, {len(done)} done, {len(todo)} to run in {len(batches)} calls; accounts {[n for n, _ in accounts] or ['client login']}", flush=True)
    stop = {"quota": False}; t0 = time.time(); n_ok = [0]; fails = [0]

    def one(prompt):
        if a.backend == "codex":
            txt, status = codex_call(prompt, a.model, a.effort, a.timeout); return txt, ("limit" if status == "quota" else status), "codex"
        while True:
            live = [(n, t) for n, t in accounts if n not in retired]
            if not live: return None, "limit", None
            name, tok = live[0]; txt, status = claude_call(prompt, a.model, tok, a.timeout, a.effort)
            if status != "limit": return txt, status, name
            with LOCK:
                if name not in retired: retired.add(name); print(f"ACCOUNT_LIMIT {name} on {a.model} at {time.strftime('%H:%M:%S')}: moving to the next account", flush=True)

    def run(b):
        if stop["quota"]: return
        body = "\n\n".join(f"<item id=\"{j['id']}\">\n{j['input']}\n</item>" for j in b)
        prompt = (f"{instr}\n\nReturn ONLY one JSON object that maps each item id to your text for that item, "
                  f"with exactly these keys: {json.dumps([j['id'] for j in b])}. No commentary, no code fence.\n\n{body}\n")
        txt, status, account = one(prompt)
        if status == "limit":
            stop["quota"] = True; print("QUOTA_HIT every account is at its limit", flush=True); return
        got = parse(txt); ids = {j["id"] for j in b}
        with LOCK:
            with open(a.out, "a") as f:
                for k, v in got.items():
                    if k in ids: f.write(json.dumps({"id": k, "output": v.strip(), "account": account}) + "\n"); n_ok[0] += 1
            if status != "ok": fails[0] += 1
            print(f"call {status[:120]}: {len(set(got) & ids)}/{len(b)} items via {account}; total {n_ok[0]}/{len(todo)} in {time.time() - t0:.0f}s", flush=True)
            if fails[0] >= 12 and n_ok[0] == 0: stop["quota"] = True; print("STOPPED twelve failed calls and nothing written: check the client", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(run, batches))
    if stop["quota"]: sys.exit(75)
    print("CLOSED_BATCH_DONE" if n_ok[0] == len(todo) else f"CLOSED_BATCH_PARTIAL {n_ok[0]}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
