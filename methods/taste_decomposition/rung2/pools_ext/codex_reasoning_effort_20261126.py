#!/usr/bin/env python3
"""Reasoning-effort ladder for Codex models (2026-11-26): the closed-model counterpart of generate_think_budget_20261124.py (Qwen 3 with
thinking capped at B tokens). Same prompts and instruction conditions as gen_spec; the model writes at Codex reasoning effort e.

  jobs     the first --n-prompts prompts of each prompt set (the prompts of the team runs: sonnet_teams_20261124.index, DEDUP for si)
           x the conditions; condition "plain_b" stands in for "hightemp", as in build_codex_jobs_ext.py (Codex has no temperature control;
           the instruction text of hightemp and plain_b is the same base instruction)
  bundles  --jobs-per-call jobs per `codex exec` call, one prompt set and one condition per bundle (prompts 1-4, 5-8, ...), in the
           @@@JOB / @@@END format and with the PROMPT text of codex_teams_driver_20261125.py, word for word
  efforts  one reply per job at every effort; each effort has its own folder (<run>/cx<effort>/bundles, out, logs, prompts), so a call never
           sees the replies of another effort in its own folder
  usage    `codex exec --json`: turn.completed usage (input, cached, output, reasoning_output tokens) per call, plus the session rollout's applied
           effort, per-response usage and the rate-limit percentage -> <run>/usage.jsonl (one line per attempt; status "valid" marks the
           attempt whose reply file is used)

  python3 codex_reasoning_effort_20261126.py --model gpt-6.2-sol --key gpt62solrsn --groups mathse so ... [--efforts low medium high xhigh]
          [--sets tweets ...] [--n-prompts 16] [--conditions ...] [--jobs-per-call 4] [--parallel 2] [--pilot] [--report] [--collect]

Output (written by --collect and at the end of a run), source cx<effort>__<key>:
  candidates_<prompt set>_cx<effort>__<key>.csv    cand_id, pool_id, family, condition, text, n_chars (the candidate format of generate_ext.py)
  think_trace_<prompt set>_cx<effort>__<key>.csv   cand_id, reasoning_tokens (the call's reasoning tokens / jobs in the call), call_* usage
A (prompt set, effort) whose jobs are all valid goes to this folder; an incomplete one goes to <run>/partial/; --pilot writes to <run>/pilot/.
On a usage limit every worker pauses --pause minutes and the chunk is queued again. A chunk with no reply file, or with a reply file that fails
the check (a job id missing, an empty reply, a reply copied across jobs), is retried; a failed file is moved to out/_stale, never deleted.
"""
import argparse, csv, datetime, glob, json, os, re, shutil, statistics, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import gen_spec as G
import sonnet_teams_20261124 as ST
import codex_teams_driver_20261125 as CT                                  # PROMPT and LIMIT of the team runs
HERE = Path(__file__).resolve().parent
CONDS = ["plain", "human", "veryhuman", "casual", "literary", "plain_b"]
EFFORTS = ["low", "medium", "high", "xhigh"]
ORDER = ["minimal", "low", "medium", "high", "xhigh", "max"]               # sort order of effort levels in the report
PILOT = dict(sets=["tweets", "mathse_accepted", "wigleaf"], n_prompts=4, conditions=["plain", "veryhuman"])
MARK = ST.MARK
JOB = "@@@JOB %s\n[INSTRUCTION]\n%s\n[REQUEST]\n%s\n@@@END %s\n\n"     # the bundle format of sonnet_teams_20261124.emit
LOCK = threading.Lock()


def prompts_of(ps, n):
    """the first n prompts of one prompt set, as sonnet_teams_20261124.index selects them"""
    P = G.load_pools(ps)
    if ps in ST.DEDUP:
        seen = set(); P = [p for p in P if not (G.user_msg(ps, p) in seen or seen.add(G.user_msg(ps, p)))]
    return P[:n]


def plan(sets, n, conds, per):
    """-> [chunk dict(tag, ps, cond, jobs=[(jid, pool_id, instruction, request)])], bundles within one prompt set and one condition"""
    chunks = []
    for ps in sets:
        P = prompts_of(ps, n)
        for c in conds:
            sysm = G.cond(ps, c)[0]
            for k in range(0, len(P), per):
                jobs = [("J%03d" % (i + 1), P[i]["pool_id"], sysm, G.user_msg(ps, P[i])) for i in range(k, min(k + per, len(P)))]
                chunks.append(dict(tag="%s__%s__b%d" % (ps, c, k // per + 1), ps=ps, cond=c, jobs=jobs))
    return chunks


def parse_reply(files):
    """reply files of one chunk -> ({job id: first non-empty body}, {job id: times the marker appears}, text before the first marker)"""
    out, count, pre = {}, {}, ""
    for f in files:
        parts = MARK.split(Path(f).read_text(errors="replace"))
        pre += parts[0].strip()
        for jid, body in zip(parts[1::2], parts[2::2]):
            body = re.sub(r"(?m)^@@@END.*$", "", body).strip(); count[jid] = count.get(jid, 0) + 1
            if body and jid not in out: out[jid] = body
    return out, count, pre


def ngrams(t, k):
    w = re.findall(r"\w+", t.lower())
    return {tuple(w[i:i + k]) for i in range(max(0, len(w) - k + 1))}


def jaccard(a, b, k=3):
    A, B = ngrams(a, k), ngrams(b, k)
    return len(A & B) / len(A | B) if A and B else float(a.strip().lower() == b.strip().lower())


def check(files, jids):
    """-> (replies, problems, warnings). Problems: a job id missing, an empty reply, a reply copied across jobs (same text, or word 5-gram
    Jaccard >= 0.5; 3-grams when a reply has fewer than 30 words)."""
    rep, count, pre = parse_reply(files); probs, warn = [], []
    for j in jids:
        if j not in count: probs.append("missing %s" % j)
        elif not rep.get(j, "").strip(): probs.append("empty %s" % j)
        elif count[j] > 1: warn.append("%s appears %d times" % (j, count[j]))
    extra = sorted(set(count) - set(jids))
    if extra: warn.append("unknown ids " + " ".join(extra))
    if pre: warn.append("%d chars before the first marker" % len(pre))
    have = [j for j in jids if rep.get(j)]
    for i, a in enumerate(have):
        for b in have[i + 1:]:
            ta, tb = rep[a], rep[b]; k = 5 if min(len(ta.split()), len(tb.split())) >= 30 else 3
            if " ".join(ta.split()).lower() == " ".join(tb.split()).lower() or jaccard(ta, tb, k) >= 0.5:
                probs.append("copied %s~%s (%d-gram Jaccard %.2f)" % (a, b, k, jaccard(ta, tb, k)))
    return rep, probs, warn


def rollout(codex_home, tid, t0):
    """applied effort, per-response usage, function calls and rate-limit percentage from the session file of thread tid"""
    days = {datetime.date.fromtimestamp(t0), datetime.date.today()}
    fs = [f for d in days for f in glob.glob(str(Path(codex_home) / "sessions" / d.strftime("%Y/%m/%d") / ("rollout-*%s.jsonl" % tid)))]
    if not fs: return dict(rollout=None)
    eff, resp, calls, pct = None, [], {}, None
    for l in open(fs[0]):
        try: d = json.loads(l)
        except ValueError: continue
        p = d.get("payload") or {}; t = d.get("type")
        if t == "turn_context": eff = p.get("effort")
        elif t == "token_usage_record":
            u = p.get("usage") or {}; resp.append([u.get("input_tokens"), u.get("cached_input_tokens"), u.get("output_tokens"), u.get("reasoning_output_tokens")])
        elif t == "response_item" and p.get("type") in ("function_call", "custom_tool_call"):
            calls[p.get("name")] = calls.get(p.get("name"), 0) + 1
        elif t == "event_msg" and p.get("type") == "token_count" and p.get("rate_limits"):
            pct = ((p["rate_limits"].get("primary") or {}).get("used_percent"))
    return dict(rollout=fs[0], applied_effort=eff, responses=resp, tool_calls=calls, rate_used_percent=pct)


def slim(line):
    """an event line for the log, with long command outputs cut"""
    try: d = json.loads(line)
    except ValueError: return line
    it = d.get("item") or {}
    for k in ("aggregated_output", "output"):
        if isinstance(it.get(k), str) and len(it[k]) > 4000: it[k] = it[k][:2000] + " ...[%d chars cut]... " % (len(it[k]) - 4000) + it[k][-2000:]
    return json.dumps(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Codex model id (gpt-6.2-sol, gpt-6.2-astra, gpt-6-luna)")
    ap.add_argument("--key", required=True, help="source key: candidates_<set>_cx<effort>__<key>.csv (gpt62solrsn, gpt62astrarsn, gpt6lunarsn)")
    ap.add_argument("--run", help="run folder (default <key without 'rsn'>_reasoning_20261126)")
    ap.add_argument("--efforts", nargs="+", default=EFFORTS); ap.add_argument("--groups", nargs="+", default=[], help="builder groups of sonnet_teams_20261124")
    ap.add_argument("--sets", nargs="+", default=[], help="prompt sets (added after the groups' sets)")
    ap.add_argument("--n-prompts", type=int, help="default 16 (4 with --pilot)"); ap.add_argument("--conditions", nargs="+", choices=CONDS + ["hightemp"], help="default all six")
    ap.add_argument("--jobs-per-call", type=int, default=4); ap.add_argument("--parallel", type=int, default=2)
    ap.add_argument("--pilot", action="store_true", help="tweets, mathse_accepted, wigleaf; 4 prompts; plain and veryhuman (bundle 1 of the full run), "
                                                         "unless --sets, --n-prompts or --conditions say otherwise; output to <run>/pilot")
    ap.add_argument("--attempts", type=int, default=4, help="tries per chunk that end without a valid reply file (usage-limit pauses not counted)")
    ap.add_argument("--max-limit-waits", type=int, default=72, help="usage-limit pauses per chunk before it is given up")
    ap.add_argument("--pause", type=int, default=20); ap.add_argument("--timeout", type=int, default=2400)
    ap.add_argument("--codex-home", default=os.path.expanduser("~/.codex"))
    ap.add_argument("--collect", action="store_true", help="only write the candidate files from the replies so far")
    ap.add_argument("--report", action="store_true", help="only print the per-effort table of usage.jsonl (and the projection with --project)")
    ap.add_argument("--project", action="store_true", help="with --report: project calls, tokens and hours of the full runs from this run's valid calls")
    a = ap.parse_args()
    if a.pilot:
        a.sets = a.sets or ([] if a.groups else PILOT["sets"]); a.n_prompts = a.n_prompts or PILOT["n_prompts"]; a.conditions = a.conditions or PILOT["conditions"]
    a.n_prompts = a.n_prompts or 16; a.conditions = a.conditions or CONDS
    a.conditions = ["plain_b" if c == "hightemp" else c for c in a.conditions]
    sets = list(dict.fromkeys([ps for g in a.groups for ps in ST.GROUPS[g]] + a.sets))
    if not sets: ap.error("give --groups, --sets or --pilot")
    run = HERE / (a.run or ("%s_reasoning_20261126" % (a.key[:-3] if a.key.endswith("rsn") else a.key))); run.mkdir(exist_ok=True)
    chunks = plan(sets, a.n_prompts, a.conditions, a.jobs_per_call)
    if a.report: return report(run, a, chunks)
    if a.collect: return collect(run, a, sets, chunks)
    env = dict(os.environ, CODEX_HOME=a.codex_home); pause = {"until": 0.0}

    def log(msg):
        line = "%s %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg); print(line, flush=True)
        with LOCK, open(run / "driver.log", "a") as f: f.write(line + "\n")

    def files(e, tag): return sorted((run / ("cx" + e) / "out").glob("%s.txt*" % tag))

    def stale(e, tag):
        st = run / ("cx" + e) / "out" / "_stale"; st.mkdir(parents=True, exist_ok=True)
        for f in files(e, tag): shutil.move(str(f), str(st / ("%s.%s" % (f.name, time.strftime("%Y%m%d%H%M%S")))))

    todo = []
    for ch in chunks:                                    # set-major, effort innermost: a prompt set finishes at every effort before the next
        txt = "".join(JOB % (j, s, u, j) for j, _, s, u in ch["jobs"]); jids = [j for j, *_ in ch["jobs"]]
        for e in a.efforts:
            d = run / ("cx" + e)
            for sub in ("bundles", "out", "logs", "prompts"): (d / sub).mkdir(parents=True, exist_ok=True)
            b = d / "bundles" / ("%s.txt" % ch["tag"])
            if b.exists() and b.read_text() != txt: stale(e, ch["tag"])         # the replies were written for another bundle text
            if not b.exists() or b.read_text() != txt: b.write_text(txt)
            fs = files(e, ch["tag"])
            if fs and not check(fs, jids)[1]: continue
            if fs: stale(e, ch["tag"])
            todo.append((e, ch, txt.count("\n"), jids))
    log("START model=%s key=%s run=%s efforts=%s sets=%d n_prompts=%d conditions=%s jobs_per_call=%d parallel=%d: %d of %d calls to run" % (
        a.model, a.key, run.name, ",".join(a.efforts), len(sets), a.n_prompts, ",".join(a.conditions), a.jobs_per_call, a.parallel, len(todo), len(chunks) * len(a.efforts)))

    def one(item):
        e, ch, lines, jids = item; tag = ch["tag"]; d = run / ("cx" + e)
        pf = d / "prompts" / ("%s.txt" % tag)
        pf.write_text(CT.PROMPT.format(inp="bundles/%s.txt" % tag, out="out/%s.txt" % tag, n=len(jids), lines=lines))
        tries, waits, k = 0, 0, 0
        while tries < a.attempts and waits <= a.max_limit_waits:
            while time.time() < pause["until"]: time.sleep(30)
            t0 = time.time(); k = len(list((d / "logs").glob("%s.a*.jsonl" % tag)))
            cmd = ["codex", "exec", "--json", "-m", a.model, "-c", 'model_reasoning_effort="%s"' % e, "-c", 'web_search="disabled"',
                   "-s", "workspace-write", "--skip-git-repo-check", "-C", str(d), "-"]
            try:
                with open(pf) as fin: r = subprocess.run(cmd, stdin=fin, capture_output=True, text=True, env=env, timeout=a.timeout)
                out, err, rc = r.stdout or "", r.stderr or "", r.returncode
            except subprocess.TimeoutExpired as x:
                out = x.stdout.decode(errors="replace") if isinstance(x.stdout, bytes) else (x.stdout or ""); err, rc = "TIMEOUT", None
            wall = time.time() - t0
            (d / "logs" / ("%s.a%d.jsonl" % (tag, k))).write_text("\n".join(slim(l) for l in out.splitlines()) + "\n")
            (d / "logs" / ("%s.a%d.err" % (tag, k))).write_text(err[-20000:])
            ev = []
            for l in out.splitlines():
                try: ev.append(json.loads(l))
                except ValueError: pass
            tid = next((x.get("thread_id") for x in ev if x.get("type") == "thread.started"), None)
            us = [x.get("usage") or {} for x in ev if x.get("type") == "turn.completed"]
            usage = {f: sum(u.get(f) or 0 for u in us) for f in ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_output_tokens")} if us else None
            errs = " | ".join(str((x.get("item") or {}).get("message") or x.get("message") or x.get("error") or "") for x in ev
                              if x.get("type") in ("error", "turn.failed") or (x.get("item") or {}).get("type") == "error")
            errs = " | ".join(s for s in errs.split(" | ") if "windows.sandbox" not in s)
            items = {}
            for x in ev:
                if x.get("type") == "item.completed": t = (x.get("item") or {}).get("type"); items[t] = items.get(t, 0) + 1
            rec = dict(time=time.strftime("%Y-%m-%dT%H:%M:%S"), model=a.model, key=a.key, effort=e, tag=tag, prompt_set=ch["ps"], condition=ch["cond"],
                       jobs=jids, pool_ids=[p for _, p, _, _ in ch["jobs"]], attempt=k, rc=rc, wall_s=round(wall, 1), thread_id=tid, usage=usage, items=items)
            if tid: rec.update(rollout(a.codex_home, tid, t0))
            fs = files(e, tag)
            limit = (rc != 0 or not fs) and bool(CT.LIMIT.search(err + " " + errs))     # never the reply text: a request may contain "quota"
            if limit: rec["status"] = "limit"
            elif not fs: rec["status"] = "timeout" if rc is None else "nofile"
            else:
                _, probs, warn = check(fs, jids); rec["status"] = "invalid" if probs else "valid"; rec["problems"], rec["warnings"] = probs, warn
            if rec.get("applied_effort") not in (None, e): rec.setdefault("warnings", []).append("applied effort %s" % rec["applied_effort"])
            with LOCK, open(run / "usage.jsonl", "a") as f: f.write(json.dumps(rec) + "\n")
            u = usage or {}
            msg = "%s %s/%s rc=%s %.0fs in=%s out=%s rsn=%s" % (rec["status"].upper(), e, tag, rc, wall, u.get("input_tokens"), u.get("output_tokens"), u.get("reasoning_output_tokens"))
            if limit:
                with LOCK: pause["until"] = max(pause["until"], time.time() + 60 * a.pause)
                waits += 1; log("%s: pausing %d min: %s" % (msg, a.pause, (err + " " + errs).strip()[-200:].replace("\n", " "))); continue
            if rec["status"] == "valid":
                log(msg + ("  warn: " + "; ".join(rec["warnings"]) if rec.get("warnings") else "")); return
            tries += 1
            log(msg + "  " + "; ".join(rec.get("problems") or [errs[-160:] or err.strip()[-160:].replace("\n", " ")]))
            if fs: stale(e, tag)
        log("GAVE_UP %s/%s" % (e, tag))

    with ThreadPoolExecutor(a.parallel) as ex: list(ex.map(one, todo))
    collect(run, a, sets, chunks, log)
    log("DRIVER_DONE")


def valid_usage(run):
    """the latest valid attempt of every (effort, tag) in usage.jsonl"""
    U = {}
    if (run / "usage.jsonl").exists():
        for l in open(run / "usage.jsonl"):
            r = json.loads(l)
            if r.get("status") == "valid": U[(r["effort"], r["tag"])] = r
    return U


def collect(run, a, sets, chunks, log=print):
    U = valid_usage(run); hdr = ["cand_id", "pool_id", "family", "condition", "text", "n_chars"]
    for ps in sets:
        for e in a.efforts:
            src = "cx%s__%s" % (e, a.key); rows, trace, need = [], [], 0
            for ch in (c for c in chunks if c["ps"] == ps):
                jids = [j for j, *_ in ch["jobs"]]; need += len(jids)
                fs = sorted((run / ("cx" + e) / "out").glob("%s.txt*" % ch["tag"]))
                if not fs: continue
                rep, probs, _ = check(fs, jids)
                if probs: continue
                u = (U.get((e, ch["tag"])) or {}).get("usage") or {}; r = u.get("reasoning_output_tokens")
                for j, pid, _, _ in ch["jobs"]:
                    cid = "%s_%s_%s" % (pid, src, ch["cond"]); t = rep[j]
                    rows.append([cid, pid, src, ch["cond"], t, len(t)])
                    trace.append([cid, None if r is None else round(r / len(jids), 1), r, len(jids), u.get("output_tokens"), u.get("input_tokens"),
                                  u.get("cached_input_tokens"), (U.get((e, ch["tag"])) or {}).get("wall_s"), ch["tag"]])
            if not rows: continue
            dest = run / "pilot" if a.pilot else (HERE if len(rows) == need else run / "partial"); dest.mkdir(exist_ok=True)
            with open(dest / ("candidates_%s_%s.csv" % (ps, src)), "w", newline="") as f: w = csv.writer(f); w.writerow(hdr); w.writerows(rows)
            with open(dest / ("think_trace_%s_%s.csv" % (ps, src)), "w", newline="") as f:
                w = csv.writer(f); w.writerow(["cand_id", "reasoning_tokens", "call_reasoning_tokens", "jobs_in_call", "call_output_tokens", "call_input_tokens",
                                               "call_cached_input_tokens", "call_wall_s", "call_tag"]); w.writerows(trace)
            log("COLLECT %s %s: %d of %d replies -> %s" % (ps, src, len(rows), need, dest.name if dest != HERE else "."))


def q(xs, p):
    xs = sorted(xs); i = (len(xs) - 1) * p; lo = int(i)
    return xs[lo] + (xs[min(lo + 1, len(xs) - 1)] - xs[lo]) * (i - lo) if xs else float("nan")


CLASS = {"short": ["bbc", "homepage", "chandra_humor", "tweets", "si", "chandra_cw", "hashtagwars_verdict"],
         "technical": ["mathse_bounty", "so", "mathse_accepted", "aops_curation", "so_bounty", "compet_editorial", "code_v3", "law_se"]}
cls = lambda ps: next((k for k, v in CLASS.items() if ps in v), "long")


def report(run, a, chunks):
    tags = {c["tag"]: c for c in chunks}; U = {k: v for k, v in valid_usage(run).items() if k[1] in tags and k[0] in a.efforts}
    allr = [json.loads(l) for l in open(run / "usage.jsonl")] if (run / "usage.jsonl").exists() else []
    allr = [r for r in allr if r["tag"] in tags and r["effort"] in a.efforts]
    texts = {}
    for (e, tag), r in U.items():
        rep, _, _ = check(sorted((run / ("cx" + e) / "out").glob("%s.txt*" % tag)), r["jobs"])
        for j, pid in zip(r["jobs"], r["pool_ids"]): texts[(e, tags[tag]["ps"], pid, tags[tag]["cond"])] = rep.get(j, "")
    print("Per effort (valid calls; reasoning per reply = the call's reasoning tokens / jobs in the call; total = input + output, output includes reasoning)")
    print("%-7s %5s %6s | %-22s | %-26s | %-18s | %-16s | %s" % ("effort", "calls", "tries", "reasoning/reply med [IQR]", "total tok/call med [IQR]",
                                                              "input/call (cached)", "wall s/call med [IQR]", "reply chars med | applied effort"))
    for e in a.efforts:
        R = [r for (ee, _), r in U.items() if ee == e]
        if not R: continue
        rr = [r["usage"]["reasoning_output_tokens"] / len(r["jobs"]) for r in R for _ in r["jobs"]]
        tot = [r["usage"]["input_tokens"] + r["usage"]["output_tokens"] for r in R]; inp = [r["usage"]["input_tokens"] for r in R]
        cac = [r["usage"]["cached_input_tokens"] for r in R]; wall = [r["wall_s"] for r in R]
        ch = [len(t) for (ee, *_), t in texts.items() if ee == e]; ap_ = sorted({str(r.get("applied_effort")) for r in R})
        print("%-7s %5d %6d | %6.0f [%6.0f-%6.0f] | %7.0f [%7.0f-%7.0f] | %7.0f (%4.0f%%) | %4.0f [%4.0f-%4.0f] | %6.0f | %s" % (
            e, len(R), sum(1 for r in allr if r["effort"] == e), statistics.median(rr), q(rr, .25), q(rr, .75), statistics.median(tot), q(tot, .25), q(tot, .75),
            statistics.median(inp), 100 * sum(cac) / max(1, sum(inp)), statistics.median(wall), q(wall, .25), q(wall, .75), statistics.median(ch), ",".join(ap_)))
    sets = list(dict.fromkeys(c["ps"] for c in chunks))
    print("\nPer prompt set and effort: reasoning tokens per reply (median) | output tokens per call (median) | wall s per call (median) | reply chars (median)")
    for ps in sets:
        cells = []
        for e in a.efforts:
            R = [r for (ee, t), r in U.items() if ee == e and tags[t]["ps"] == ps]
            ch = [len(t) for (ee, p, *_), t in texts.items() if ee == e and p == ps]
            cells.append("%s %s|%s|%s|%s" % (e, *(("%.0f" % statistics.median(v)) if v else "-" for v in (
                [r["usage"]["reasoning_output_tokens"] / len(r["jobs"]) for r in R], [r["usage"]["output_tokens"] for r in R], [r["wall_s"] for r in R], ch))))
        print("  %-16s %s" % (ps, "   ".join(cells)))
    print("\nDo the texts differ across efforts? word-trigram Jaccard of the replies to the same prompt and condition (median over replies; n)")
    keys = sorted({k[1:] for k in texts})
    for i, e1 in enumerate(a.efforts):
        for e2 in a.efforts[i + 1:]:
            J = [jaccard(texts[(e1, *k)], texts[(e2, *k)]) for k in keys if (e1, *k) in texts and (e2, *k) in texts]
            same = sum(1 for k in keys if (e1, *k) in texts and (e2, *k) in texts and texts[(e1, *k)].strip() == texts[(e2, *k)].strip())
            if J: print("  %-6s vs %-6s %.3f (n %d; identical %d)" % (e1, e2, statistics.median(J), len(J), same))
    conds = list(dict.fromkeys(c["cond"] for c in chunks))
    if len(conds) > 1:
        J = [jaccard(texts[(e, ps, p, conds[0])], texts[(e, ps, p, conds[1])]) for (e, ps, p, c) in texts if c == conds[0] and (e, ps, p, conds[1]) in texts]
        print("  reference: %s vs %s at the same effort %.3f (n %d)" % (conds[0], conds[1], statistics.median(J), len(J)) if J else "")
    for ps in sets:
        line = []
        for e in a.efforts[1:]:
            J = [jaccard(texts[(a.efforts[0], *k)], texts[(e, *k)]) for k in keys if k[0] == ps and (a.efforts[0], *k) in texts and (e, *k) in texts]
            if J: line.append("%s %.3f" % (e, statistics.median(J)))
        print("  %-16s vs %s: %s" % (ps, a.efforts[0], "  ".join(line)))
    bad = [r for r in allr if r["status"] != "valid"]
    print("\nAttempts that did not give a valid file: %d %s" % (len(bad), "; ".join("%s/%s %s %s" % (r["effort"], r["tag"], r["status"], ",".join(r.get("problems") or [])) for r in bad)))
    spawn = [r for r in allr if any(n in (r.get("tool_calls") or {}) for n in ("spawn_agent", "followup_task"))]
    print("Calls that spawned a subagent: %d; tool calls per valid call (median): %s" % (len(spawn), statistics.median([sum((r.get("tool_calls") or {}).values()) for r in U.values()]) if U else "-"))
    pct = [(r["time"], r.get("rate_used_percent")) for r in allr if r.get("rate_used_percent") is not None]
    if pct: print("Weekly usage window (shared with every Codex run of this account): %s%% at %s -> %s%% at %s" % (pct[0][1], pct[0][0], pct[-1][1], pct[-1][0]))
    if a.project: project(U, tags)


def project(U, tags):
    """calls, tokens and hours of the full runs, from the mean per call of each class (short: tweets, technical: mathse_accepted, long: wigleaf)"""
    M = {}
    for (e, t), r in U.items():
        c = cls(tags[t]["ps"]); u = r["usage"]
        M.setdefault((e, c), []).append((u["input_tokens"], u["cached_input_tokens"], u["output_tokens"], u["reasoning_output_tokens"], r["wall_s"], len(r["jobs"])))
    mean = lambda e, c, i: statistics.mean(x[i] for x in M[(e, c)])
    full = "mathse so patpeer short_nohash humor wigleaf mathacc code2 law press peer2 reedsy short3 kindle".split()
    # 2026-11-26 (all tasks): every model on every prompt set; Astra on the first 8 prompts of each set
    runs = [("GPT-6 Luna (gpt-6-luna)", full, 16), ("GPT-6.2 Sol (gpt-6.2-sol)", full, 16), ("GPT-6.2 Astra (gpt-6.2-astra)", full, 8)]
    efforts = sorted({e for e, _ in M}, key=ORDER.index)
    print("\nProjection (4 jobs per call, efforts %s; per-call means of the pilot class: short = tweets, technical = mathse_accepted, long = wigleaf)" % ",".join(efforts))
    for name, gs, n in runs:
        sets = list(dict.fromkeys(ps for g in gs for ps in ST.GROUPS[g])); nc = {k: sum(1 for ps in sets if cls(ps) == k) for k in ("short", "technical", "long")}
        for C in (6, 2):
            per = n * C // 4; calls = len(sets) * per * len(efforts); name_ = "%s, %d prompts" % (name, n)
            tok = {i: sum(nc[c] * per * mean(e, c, i) for e in efforts for c in nc if nc[c]) for i in range(5)}
            bye = {e: sum(nc[c] * per * (mean(e, c, 0) + mean(e, c, 2)) for c in nc if nc[c]) for e in efforts}
            print("  %-42s %2d sets (short %d, technical %d, long %d), %d conditions: %5d calls | input %6.1fM (cached %4.1fM) output %5.1fM (reasoning %5.1fM) | "
                  "total %6.1fM | wall %5.1f h at parallel 2 | total by effort %s" % (
                      name_, len(sets), nc["short"], nc["technical"], nc["long"], C, calls, tok[0] / 1e6, tok[1] / 1e6, tok[2] / 1e6, tok[3] / 1e6,
                      (tok[0] + tok[2]) / 1e6, tok[4] / 2 / 3600, " ".join("%s %.1fM" % (e, v / 1e6) for e, v in bye.items())))


if __name__ == "__main__":
    main()
