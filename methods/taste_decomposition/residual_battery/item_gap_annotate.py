#!/usr/bin/env python3
"""Item-level articulability gap: ANNOTATION passes (2026-09-24).

Reads the matched sets written by item_gap_select.py and asks a strong model to explain them.
Two passes, each also run on the placebo split so the readout has a control:

  peritem      one call per item in the high-tacit set (and the negative-gap set): "what about
               this text would make a reader prefer / not prefer it in ways a stated criterion
               would miss?" -> free-text explanation + 3 candidate criteria per item
  contrastive  batches of matched items from two groups shown as A and B (blind labels): "what
               distinguishes A from B?" -> a list of stated, scorable differences (candidate
               criteria). Run on (high vs articulable) and on (placebo_A vs placebo_B); several
               batches per task with disjoint items so the statements can be compared across
               batches.

Backends: claude (claude -p, Stanford token from the file, stdout to a FILE -- piped stdout is
truncated at ~8 KB) or codex (codex exec ... -o last.txt - < prompt.txt). <= 2 concurrent.
Quota exhaustion is detected and the pass stops with exit 75 (resume later; calls are skipped
when their output file already exists).

Usage: python item_gap_annotate.py --cell cw_community --pass peritem --backend claude
       python item_gap_annotate.py --cell cw_community --pass contrastive --backend codex
Output: outputs/item_gaps/<cell>/annot/<pass>_<backend>/{...}.json and a merged .jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(os.environ.get("NR_REPO", Path(__file__).resolve().parents[3]))
OUT = REPO / "outputs" / os.environ.get("ITEM_GAPS_OUT", "item_gaps")  # ITEM_GAPS_OUT=item_gaps_v2 for the 200-item design
HOME = Path(os.environ.get("HOME", "/lfs/skampere3/0/alexspan"))
LIMIT_RE = re.compile(r"hit your limit|out of (extra )?usage|resets \d{1,2}(:\d\d)?\s*(am|pm)|usage limit|refresh token was already used|\b401 unauthorized|please (sign|log) in", re.I)

TASK_BLURB = {
    "cw_community": "short stories written to a prompt on r/WritingPrompts; the label is whether the story reached a vote score of 10 or more (a global threshold, not a within-prompt ranking)",
    "jokes_community": "jokes posted to r/Jokes; the label is whether the joke was in the top quarter by vote score within its length, format and topic stratum",
    "peer_revealed": "machine-learning paper abstracts; the label is whether the paper's later citation count was in the top half of its venue and year",
    "peer_verdict": "machine-learning paper abstracts submitted to ICLR; the label is whether the paper was accepted",
    "nc_responded": "public comments on proposed federal regulations; the label is whether the agency responded to the comment in the final rule",
    "hashtagwars_verdict": "one-line entries to a @midnight #HashtagWars game; the label is whether the show's staff picked the entry",
    # stage 3 (2026-09-24 evening): broadened tasks
    "press_verdict": "press releases; the label is whether a tracked news outlet picked the release up and covered it",
    "peer_curation": "abstracts of papers accepted to ICLR; the label is whether the paper was picked for a spotlight or oral presentation",
    "bbc_mostread": "BBC News articles; the label is whether the article reached the BBC most-read list",
    "mathse_vote_score": "answers posted on Math Stack Exchange; the label is whether the answer's net vote score was in the upper half",
    "mathse_accepted_verdict": "answers posted on Math Stack Exchange; the label is whether the asker accepted the answer",
    "nc_outcome": "public comments on proposed federal regulations that the agency responded to; the label is whether the final rule made the change the comment asked for",
    "nc_agree": "public comments on proposed federal regulations that the agency responded to; the label is whether the agency's response agreed with the comment",
    # stage 4 (2026-09-25): the three ledger-only tasks
    "aops_curation": "solutions to competition mathematics problems posted on the Art of Problem Solving forum; the label is whether the solution takes the same approach as the official editorial solution",
    "code_v3": "GitHub pull requests (title, description and diff); the label is whether the pull request was merged",
    "homepage_curation_storygrouped": "news articles published by an outlet; the label is whether the article was placed on the outlet's homepage",
}

PERITEM = """You are helping analyse why a text-reading model predicts a human preference label that a checklist of stated criteria does not.

TASK: {blurb}.
This item was {outcome}. A model that reads the whole text gave the true label probability {p_T}; a model that only sees scores on {n_crit} stated quality criteria (rubric items scored by an LLM judge, e.g. "{crit_examples}") gave it {p_VA}, well below what it gives typical items of this class.

ITEM:
<<<
{text}
>>>

Answer in JSON with these keys:
- "why_reader": 2-4 sentences: what about this text would make its readers {prefer_or_not} it, in terms a reader would recognise? Be concrete and quote or point to specifics.
- "why_checklist_misses": 1-3 sentences: why stated criteria would fail to capture that.
- "candidate_criteria": a list of exactly 3 short, scorable statements (each a property a judge could score 0/0.5/1 on any item of this task) that, if they were in the checklist, would have caught this item. Write them as criteria, not as descriptions of this item.
- "genre_or_register": 1-5 words.
Output only the JSON."""

CONTRAST = """You are helping analyse a human preference label. TASK: {blurb}.

Below are two sets of items, A and B. Both sets contain the same number of preferred and non-preferred items, matched on length and on the surface variables we already know about ({nuis}), so none of those can be the answer. The two sets differ in a property of the items that we have NOT been able to state as a criterion. Your job is to state it.

SET A:
{set_a}

SET B:
{set_b}

Answer in JSON with these keys:
- "differences": a list of 3-6 entries, each {{"statement": <one scorable criterion, phrased so a judge could score any item of this task 0/0.5/1 on it>, "direction": "A" or "B" (which set scores higher), "confidence": 0-1, "evidence": <one sentence pointing at items>}}. Order by confidence.
- "no_real_difference": true if, having looked, you believe the sets do not differ systematically beyond chance; false otherwise.
- "summary": 2-3 sentences on what, if anything, separates the sets.
Output only the JSON."""


def call_claude(prompt, out_txt, model="claude-opus-5", timeout=600):
    tok = (HOME / ".claude-stanford-token.txt").read_text().strip().replace("\n", "")
    env = {**os.environ, "HOME": str(HOME), "CLAUDE_CODE_OAUTH_TOKEN": tok}
    with open(out_txt, "w") as fh:
        p = subprocess.run(["claude", "-p", "--model", model, prompt], stdout=fh, stderr=subprocess.STDOUT, env=env, timeout=timeout, cwd=str(HOME))
    return p.returncode, Path(out_txt).read_text()


def call_codex(prompt, out_txt, model="gpt-5.6-sol", timeout=900):
    env = {**os.environ, "HOME": str(HOME), "PATH": f"{HOME}/.npm-global/bin:" + os.environ.get("PATH", "")}
    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        pf = Path(td) / "prompt.txt"; pf.write_text(prompt)
        p = subprocess.run(["codex", "exec", "--model", model, "-c", 'model_reasoning_effort="medium"', "-c", 'web_search="disabled"',
                            "--sandbox", "read-only", "--skip-git-repo-check", "--ephemeral", "-C", td, "-o", out_txt, "-"],
                           stdin=open(pf), capture_output=True, text=True, env=env, timeout=timeout)
        Path(out_txt + ".stdout.txt").write_text((p.stdout or "") + "\n--- stderr ---\n" + (p.stderr or ""))
        txt = Path(out_txt).read_text() if Path(out_txt).exists() else ""
        # a quota / login failure = a FAILED call whose console output carries the exhaustion wording;
        # a successful reply is never treated as a limit, whatever its text contains
        if (p.returncode != 0 or not txt.strip()) and LIMIT_RE.search(p.stdout + p.stderr):
            txt = "LIMIT:" + (p.stdout + p.stderr)[-300:]
    return p.returncode, txt


def parse_json(txt):
    m = re.search(r"\{.*\}", txt, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def load(p):
    return [json.loads(l) for l in open(p)] if Path(p).exists() else []


def fmt_item(r, maxc):
    t = r["text"].replace("\n", " ").strip()
    return t[:maxc] + (" [...]" if len(t) > maxc else "")


def run_peritem(cell, backend, model, workers, maxc):
    od = OUT / cell; ad = od / "annot" / f"peritem_{backend}"; ad.mkdir(parents=True, exist_ok=True)
    summ = json.loads((od / "summary.json").read_text())
    nuis = summ.get("top3_nuisance_channels", [])
    items = [("high", r) for r in load(od / "high.jsonl")] + [("neggap", r) for r in load(od / "neggap.jsonl")]
    call = call_claude if backend == "claude" else call_codex
    blurb = TASK_BLURB.get(cell, cell)

    def one(kind, r):
        f = ad / f"{kind}__{re.sub(r'[^A-Za-z0-9_.-]', '_', r['id'])}.json"
        if f.exists():
            return "skip"
        outcome = "PREFERRED (positive label)" if r["y"] == 1 else "NOT preferred (negative label)"
        prefer = "prefer" if r["y"] == 1 else "pass over"
        if kind == "neggap":
            outcome += ". NOTE: on this item the roles are reversed: the checklist model got it right and the text model got it wrong; explain what the text model may have over-read"
        prompt = PERITEM.format(blurb=blurb, outcome=outcome, n_crit="a few dozen", crit_examples="; ".join(nuis[:0]) or "deliberate contrasts of image and tone", text=fmt_item(r, maxc), prefer_or_not=prefer, p_T=f"{(float(r['p_T']) if int(r.get('y',1))==1 else 1-float(r['p_T'])) if r.get('p_T') is not None else float('nan'):.2f}", p_VA=f"{(float(r['p_VA']) if int(r.get('y',1))==1 else 1-float(r['p_VA'])) if r.get('p_VA') is not None else float('nan'):.2f}")
        rc, txt = call(prompt, str(f) + ".raw.txt", model)
        if txt.startswith("LIMIT:") or LIMIT_RE.search(txt[:400]):
            return "limit"
        js = parse_json(txt)
        f.write_text(json.dumps({"id": r["id"], "kind": kind, "y": r["y"], "gap_bits": r["gap_bits"], "backend": backend, "model": model, "rc": rc, "parsed": js, "raw": txt[:6000]}))
        return "ok" if js else "unparsed"

    n = {"ok": 0, "skip": 0, "unparsed": 0, "limit": 0}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(lambda kr: one(*kr), items):
            n[res] += 1
            if res == "limit":
                print("[annot] QUOTA/LOGIN limit hit; stopping (resume later)", flush=True); ex.shutdown(cancel_futures=True); sys.exit(75)
    merged = [json.loads(f.read_text()) for f in sorted(ad.glob("*.json"))]
    with open(od / "annot" / f"peritem_{backend}.jsonl", "w") as fh:
        for m in merged:
            fh.write(json.dumps(m) + "\n")
    print(f"[annot] peritem {cell} {backend}: {n}, merged {len(merged)}", flush=True)


def run_contrastive(cell, backend, model, workers, maxc, per_set, n_batches):
    od = OUT / cell; ad = od / "annot" / f"contrastive_{backend}"; ad.mkdir(parents=True, exist_ok=True)
    summ = json.loads((od / "summary.json").read_text())
    nuis = ", ".join(summ.get("top3_nuisance_channels", [])) or "length and format"
    pairs = {"real": (load(od / "high.jsonl"), load(od / "articulable.jsonl")), "placebo": (load(od / "placebo_A.jsonl"), load(od / "placebo_B.jsonl"))}
    call = call_claude if backend == "claude" else call_codex
    blurb = TASK_BLURB.get(cell, cell)
    def interleave_by_class(rows):
        """Round-robin over the classes so every contiguous batch carries the group's class mix. Without this
        the selection order (positives first, then negatives) made batch 0 all-positive and batch 1 all-negative,
        so the held-out batch was the OTHER class and a property that marks tacitness in opposite directions
        per class read as AUC < .5 (v2 first run, 2026-09-24 17:19)."""
        by = {}
        for r in rows:
            by.setdefault(int(r.get("y", 0)), []).append(r)
        # proportional allocation: every class is spread evenly along the sequence, so each contiguous
        # batch carries the group's class mix even when the classes are unequal (2026-09-25: alternating
        # classes exhausted the minority class in batch 0 and left batch 1 nearly single-class)
        n = len(rows); out = [None] * n; slots = []
        for k in sorted(by):
            m = len(by[k]); slots += [(int((j + 0.5) * n / m), k, j) for j in range(m)]
        slots.sort()
        for pos, (_, k, j) in enumerate(slots):
            out[pos] = by[k][j]
        return out

    pairs = {k: (interleave_by_class(A), interleave_by_class(B)) for k, (A, B) in pairs.items()}
    jobs = []
    for split, (A, B) in pairs.items():
        for b in range(n_batches):
            a_items = A[b * per_set:(b + 1) * per_set]; b_items = B[b * per_set:(b + 1) * per_set]
            if len(a_items) < per_set // 2 or len(b_items) < per_set // 2:
                continue
            jobs.append((split, b, a_items, b_items))

    def one(job):
        split, b, a_items, b_items = job
        f = ad / f"{split}__batch{b}.json"
        if f.exists():
            return "skip"
        # keep class balance identical within the batch and hide it: shuffle deterministically
        set_a = "\n".join(f"A{i+1}. {fmt_item(r, maxc)}" for i, r in enumerate(a_items))
        set_b = "\n".join(f"B{i+1}. {fmt_item(r, maxc)}" for i, r in enumerate(b_items))
        prompt = CONTRAST.format(blurb=blurb, nuis=nuis, set_a=set_a, set_b=set_b)
        rc, txt = call(prompt, str(f) + ".raw.txt", model)
        if txt.startswith("LIMIT:") or LIMIT_RE.search(txt[:400]):
            return "limit"
        js = parse_json(txt)
        f.write_text(json.dumps({"cell": cell, "split": split, "batch": b, "ids_A": [r["id"] for r in a_items], "ids_B": [r["id"] for r in b_items],
                                 "backend": backend, "model": model, "rc": rc, "parsed": js, "raw": txt[:8000]}))
        return "ok" if js else "unparsed"

    n = {"ok": 0, "skip": 0, "unparsed": 0, "limit": 0}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(one, jobs):
            n[res] += 1
            if res == "limit":
                print("[annot] QUOTA/LOGIN limit hit; stopping (resume later)", flush=True); ex.shutdown(cancel_futures=True); sys.exit(75)
    merged = [json.loads(f.read_text()) for f in sorted(ad.glob("*.json"))]
    with open(od / "annot" / f"contrastive_{backend}.jsonl", "w") as fh:
        for m in merged:
            fh.write(json.dumps(m) + "\n")
    print(f"[annot] contrastive {cell} {backend}: {n}, merged {len(merged)}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", action="append", required=True)
    ap.add_argument("--pass", dest="which", choices=["peritem", "contrastive"], required=True)
    ap.add_argument("--backend", choices=["claude", "codex"], default="claude")
    ap.add_argument("--model", default=None)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-chars", type=int, default=2500, help="per-item text cap in prompts")
    ap.add_argument("--per-set", type=int, default=20, help="contrastive: items per set per batch")
    ap.add_argument("--n-batches", type=int, default=5)
    a = ap.parse_args()
    model = a.model or ("claude-opus-5" if a.backend == "claude" else "gpt-5.6-sol")
    for c in a.cell:
        t0 = time.time()
        if a.which == "peritem":
            run_peritem(c, a.backend, model, a.workers, a.max_chars)
        else:
            run_contrastive(c, a.backend, model, a.workers, a.max_chars, a.per_set, a.n_batches)
        print(f"[annot] {c} {a.which} {a.backend} done in {time.time()-t0:.0f}s", flush=True)
