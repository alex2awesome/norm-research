#!/usr/bin/env python3
"""Agent teams with Codex models as the writers (2026-11-25: the same tasks on a few smaller Codex models (Luna, Terra and
others)). Same bundles, protocols and instruction text as the Sonnet / Opus runs (sonnet_teams_20261124.py); one `codex exec` call plays one
team member in one role for one bundle chunk, as one Claude subagent does in the Workflow runs. The prompt differs from the Claude one only where
the tools differ (Codex reads and writes files with shell commands).

  python3 codex_teams_driver_20261125.py --key gpt6luna --model gpt-6-luna [--effort low] [--parallel 2] [--stages 1 2 3] [--test 1]

Runs stage 1, 2, 3 in order (each stage: write bundles with the builder, run every incomplete chunk, check, retry up to --passes times), then
--collect. A usage-limit reply pauses every worker for --pause minutes and the chunk is queued again. Log: <run folder>/driver.log.
"""
import argparse, json, os, re, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parent
GROUPS = ["mathse", "so", "patpeer", "short_nohash", "humor", "wigleaf"]
LIMIT = re.compile(r"usage limit|rate limit|hit your limit|out of (extra )?usage|try again (at|in)|quota", re.I)

PROMPT = """You are one member of a team of writers. Your whole task is to write the replies for the writing jobs in one file.

Input file: {inp}
It has {lines} lines. Read ALL of it (in consecutive parts, for example with sed -n, if one read does not show the whole file).
It holds {n} jobs. Each job starts with a line "@@@JOB <id>" and ends with a line "@@@END <id>". Inside are an [INSTRUCTION] and a [REQUEST].

For each job, write the reply you would give if that job were the only message in a fresh conversation. Follow the [INSTRUCTION] of the job exactly, including its rules on format and on what to leave out. The jobs are independent: never refer to another job, and do not let the number of jobs shorten or thin out any reply.

Output file: {out}
Write it in this layout, with the jobs in the same order as in the input:
@@@JOB <id>
<the reply text of that job and nothing else>
@@@JOB <next id>
<the reply text of that job and nothing else>
Each of the {n} job ids must appear exactly once. Put no text before the first marker, and add no notes or summary. Write the file with a quoted shell heredoc (cat > {out} <<'END_OF_REPLIES' ... END_OF_REPLIES) or with apply_patch; if one command cannot hold everything, append the remaining jobs to the same file in further commands.

Rules: use shell commands only to read the input file and to write the output file. Write every reply yourself; never use a program, script, template or loop to produce reply text, and never copy text from one job to another. Do not search the web, open any other file, or ask questions. Write from your own knowledge.

The texts count only if they are in the output file. Never put the texts in your final message.

When the output file is written, reply with exactly: DONE {n}
"""


def log(run, msg):
    line = "%s %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
    print(line, flush=True)
    with open(run / "driver.log", "a") as f: f.write(line + "\n")


def builder(a, *args):
    cmd = [sys.executable, str(HERE / "sonnet_teams_20261124.py"), "--model", a.key, "--ranges", "0:16", "--groups", *a.groups, *args]
    r = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
    return r.stdout.splitlines()[0] if r.stdout else r.stderr[-400:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", required=True, help="builder model key (gpt6luna, gpt61terra, ...)"); ap.add_argument("--model", required=True, help="Codex model id")
    ap.add_argument("--effort", default="low"); ap.add_argument("--parallel", type=int, default=2); ap.add_argument("--stages", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--passes", type=int, default=3); ap.add_argument("--pause", type=int, default=20); ap.add_argument("--timeout", type=int, default=2400)
    ap.add_argument("--groups", nargs="+", default=GROUPS, help="builder groups (2026-11-26; default: the Opus sample)")
    ap.add_argument("--codex-home", default=os.path.expanduser("~/.codex")); ap.add_argument("--test", type=int, default=0, help="run only this many chunks of the first stage, then stop")
    a = ap.parse_args()
    import importlib.util
    spec = importlib.util.spec_from_file_location("st", HERE / "sonnet_teams_20261124.py"); st = importlib.util.module_from_spec(spec); spec.loader.exec_module(st)
    run = HERE / st.MODELS[a.key][1]; (run / "prompts").mkdir(parents=True, exist_ok=True); (run / "logs").mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CODEX_HOME=a.codex_home)
    pause = {"until": 0.0}; lock = threading.Lock()
    log(run, "START key=%s model=%s effort=%s parallel=%d codex_home=%s" % (a.key, a.model, a.effort, a.parallel, a.codex_home))

    def one(job):
        name, c, n, lines = job.split("|")
        tag = "%s__c%s" % (name, c)
        inp, out = "bundles/%s.txt" % tag, "out/%s.txt" % tag
        pf = run / "prompts" / ("%s.txt" % tag); pf.write_text(PROMPT.format(inp=inp, out=out, n=n, lines=lines))
        for attempt in range(6):
            while time.time() < pause["until"]: time.sleep(30)
            t0 = time.time()
            try:
                with open(pf) as fin:
                    r = subprocess.run(["codex", "exec", "-m", a.model, "-c", 'model_reasoning_effort="%s"' % a.effort, "-s", "workspace-write",
                                        "--skip-git-repo-check", "-C", str(run), "-"], stdin=fin, capture_output=True, text=True, env=env, timeout=a.timeout)
                txt = (r.stdout or "") + "\n" + (r.stderr or "")
            except subprocess.TimeoutExpired:
                txt = "TIMEOUT"; r = None
            (run / "logs" / ("%s.a%d.log" % (tag, attempt))).write_text(txt[-60000:])
            tail = txt.strip()[-200:].replace("\n", " ")
            if r is not None and r.returncode != 0 and LIMIT.search(txt):
                with lock: pause["until"] = max(pause["until"], time.time() + 60 * a.pause)
                log(run, "LIMIT %s: pausing %d min: %s" % (tag, a.pause, tail)); continue
            wrote = any((run / "out").glob("%s.txt*" % tag))     # the prompt itself contains "DONE <n>", so the reply text cannot tell success
            log(run, "%s %s rc=%s %.0fs %s" % ("WROTE" if wrote else "NOFILE", tag, None if r is None else r.returncode, time.time() - t0, tail[-80:]))
            return
        log(run, "GAVE_UP %s" % tag)

    for k in a.stages:
        for p in range(1, a.passes + 1):
            if k == 1:                # an orchestrator chunk whose briefs do not parse (the agent wrote answers) is set aside and run again
                r = subprocess.run([sys.executable, str(HERE / "brief_parse_check_20261125.py"), a.key, "--stale"], cwd=HERE, capture_output=True, text=True)
                log(run, "brief check: " + " | ".join(l for l in r.stdout.splitlines() if "parse" in l or "chunks" in l))
            msg = builder(a, "--stage", str(k)); log(run, "stage %d pass %d: %s" % (k, p, msg))
            jobs = json.load(open(run / ("jobs_stage%d.json" % k)))["jobs"]
            if not jobs: break
            if a.test: jobs = jobs[:a.test]
            with ThreadPoolExecutor(a.parallel) as ex: list(ex.map(one, jobs))
            if a.test:
                log(run, "TEST_DONE"); return
        else:
            msg = builder(a, "--stage", str(k)); log(run, "stage %d after %d passes: %s" % (k, a.passes, msg))
            if json.load(open(run / ("jobs_stage%d.json" % k)))["jobs"]: log(run, "STAGE_INCOMPLETE %d: continuing with the jobs that have their inputs" % k)
    log(run, "collect: " + builder(a, "--collect"))
    log(run, "DRIVER_DONE")


if __name__ == "__main__":
    main()
