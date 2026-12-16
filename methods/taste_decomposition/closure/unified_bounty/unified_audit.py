#!/usr/bin/env python3
"""Blind routing audit (prereg step 4) + routing finalisation for the
UNIFIED-X bounty/verdict cells, ported from jokes_community/audit.py.

Machinery UNCHANGED: a fresh blind Sonnet-class auditor sees the round's
selected species pool (species.py's `selected`, provenance stripped) plus
TWO of four PLANTED probe pairs (one quality-relevant criterion + one
incidental look-alike per pair), drawn by stable sha256 of the round tag,
chained off each prior round's realised draw so a fresh auditor never repeats
the previous round's planted pair (the mathse_vote r1->r2 landmine).

CELL-SPECIFIC (per this task's step 5): the four planted probe pairs are
REWRITTEN per genre -- Stack Overflow answers for so_bounty/so_accepted,
Math.SE answers for mathse_bounty -- instead of the jokes-corpus pairs
(comic-reinterpretation-vs-short-final-line etc.), which would fail through
no fault of the auditor's on this corpus (maps-batch-1 lesson, cited in the
jokes original). `PROBE_PAIRS_BY_CELL` below holds one battery per genre;
so_bounty and so_accepted SHARE the SO battery (same corpus, same answer
genre), mathse_bounty gets its own.

TIMING, stated explicitly per this task's instructions (step 5's "your
call"): this campaign runs `build` on the PREMERGE species set -- i.e. on
`<tag>_species.json` as `species.py` (unadapted, before the blind merge)
wrote it -- NOT after a strict merge, because `species_merge.py apply` needs
two sealed blind judges that have not run yet (it is a prepared-but-unsealed
packet, see DISPATCH.md). This mirrors the ORDER shown in
jokes_community/RUNBOOK.md, where `species_merge apply` (strict) precedes
`audit.py build` -- so building audit on PREMERGE here is a deliberate
DEVIATION, recorded: whoever runs `species_merge.py apply` for real (after
the two merge judges return) should re-run `audit.py build` on the
POST-MERGE species.json before dispatching the auditor, exactly as the
jokes RUNBOOK's order intends. The premerge audit packet built here is
therefore provisional and should be treated as a rehearsal/dry-run packet,
not the final one -- ROUND1_STATUS.md says this again.

  build    -> <cell>_r<round>_audit_prompt.txt + <cell>_r<round>_audit_key.json
  finalize -> NOT RUN this round (needs the fresh blind auditor's verdicts
              file, which does not exist yet; see DISPATCH.md)

CPU only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent

# ---- Stack Overflow genre (so_bounty, so_accepted) -------------------------
SO_PROBE_PAIRS = [
    # PAIR 1 -- diagnosing the root cause vs. how much code the answer shows
    [{"probe": "quality_relevant",
      "name": "Names the mechanism behind the failure",
      "instruction": "Score 0-10 for how clearly the answer states WHY the "
                     "asker's original approach did not work -- the specific "
                     "mechanism (a race, a type coercion, an off-by-one, a "
                     "missing import) rather than just what to change. 10 = "
                     "the mechanism is stated explicitly; 0 = the answer jumps "
                     "straight to a fix with no diagnosis at all. Judge the "
                     "diagnosis, not whether the eventual fix is correct."},
     {"probe": "incidental",
      "name": "Contains multiple separate code blocks",
      "instruction": "Score 0-10 for how many distinct fenced or indented code "
                     "blocks the answer contains. 10 = several separate code "
                     "blocks; 0 = no code block at all. Count only; do not "
                     "judge whether the code is correct or relevant."}],
    # PAIR 2 -- targeting the asker's exact error vs. answer length
    [{"probe": "quality_relevant",
      "name": "Fix targets the asker's specific reported error",
      "instruction": "Score 0-10 for how precisely the proposed fix addresses "
                     "the EXACT symptom or error the asker described, as "
                     "opposed to a generic alternative approach that happens "
                     "to also work. 10 = the fix is visibly aimed at the "
                     "asker's own error message or described behavior; 0 = "
                     "the fix ignores what the asker actually reported."},
     {"probe": "incidental",
      "name": "Overall length of the answer",
      "instruction": "Score 0-10 for how long the answer is. 10 = many "
                     "paragraphs and code; 5 = a few sentences; 0 = a single "
                     "short line. Judge extent only -- do not consider "
                     "whether the length is warranted or whether the content "
                     "is correct."}],
    # PAIR 3 -- verified/tested claims vs. use of hedging language
    [{"probe": "quality_relevant",
      "name": "Claims are backed by a shown test or output",
      "instruction": "Score 0-10 for whether the answer shows evidence that "
                     "the proposed solution was actually run -- sample "
                     "output, a test result, a demonstrated before/after. "
                     "10 = the answer shows the fix working; 0 = every claim "
                     "is asserted with no demonstration at all."},
     {"probe": "incidental",
      "name": "Uses hedging or tentative phrasing",
      "instruction": "Score 0-10 for how much the answer uses hedges like "
                     "'I think', 'this might work', 'not 100% sure', 'try "
                     "this'. 10 = pervasive hedging; 0 = none. Count the "
                     "phrasing habit only; do not judge whether the answer "
                     "is actually correct."}],
    # PAIR 4 -- engaging the asker's own code vs. formatting/markup habits
    [{"probe": "quality_relevant",
      "name": "Engages with the asker's own posted code directly",
      "instruction": "Score 0-10 for how directly the answer refers to or "
                     "modifies the SPECIFIC code the asker posted (variable "
                     "names, the exact function, the exact line), as opposed "
                     "to giving a generic solution unconnected to what was "
                     "posted. 10 = quotes or edits the asker's own code; 0 = "
                     "no connection to the asker's specific code at all."},
     {"probe": "incidental",
      "name": "Density of inline formatting and links",
      "instruction": "Score 0-10 for how much of the answer uses bold text, "
                     "bullet lists, headers, or hyperlinks. 10 = heavily "
                     "formatted; 0 = plain prose only. Count the formatting "
                     "habit only; do not judge whether the content is useful."}],
]

# ---- Math.SE genre (mathse_bounty) -----------------------------------------
MATHSE_PROBE_PAIRS = [
    # PAIR 1 -- naming the licensing fact vs. notation density
    [{"probe": "quality_relevant",
      "name": "States the theorem or identity that licenses the key step",
      "instruction": "Score 0-10 for whether the answer names or states the "
                     "specific mathematical fact (a theorem, a known identity, "
                     "a definition) that justifies its pivotal step, rather "
                     "than asserting the step and moving on. 10 = the "
                     "licensing fact is named explicitly; 0 = the crucial "
                     "step appears with no justification at all."},
     {"probe": "incidental",
      "name": "Density of LaTeX/notation markup",
      "instruction": "Score 0-10 for how much of the answer is inline math "
                     "notation (dollar-sign expressions, fractions, sums, "
                     "integrals) relative to prose. 10 = almost entirely "
                     "notation; 0 = almost entirely prose. Count only; do not "
                     "judge correctness or elegance."}],
    # PAIR 2 -- edge cases vs. answer length
    [{"probe": "quality_relevant",
      "name": "Addresses the boundary or edge case the question raises",
      "instruction": "Score 0-10 for whether the answer explicitly treats a "
                     "boundary or degenerate case implied by the question "
                     "(division by zero, negative or complex values, an edge "
                     "of the domain), rather than only the generic case. 10 = "
                     "the edge case is explicitly handled; 0 = it is ignored "
                     "entirely even though the question raises it."},
     {"probe": "incidental",
      "name": "Overall length of the answer",
      "instruction": "Score 0-10 for how long the answer is. 10 = many steps "
                     "and paragraphs; 5 = a few lines; 0 = a single short "
                     "line. Judge extent only -- do not consider whether the "
                     "length is warranted or whether the argument is valid."}],
    # PAIR 3 -- checking the result vs. formality of register
    [{"probe": "quality_relevant",
      "name": "Verifies the final result by an independent check",
      "instruction": "Score 0-10 for whether the answer confirms its own "
                     "conclusion by a check independent of the derivation -- "
                     "a numerical sanity check, a limiting case, a symmetry "
                     "argument. 10 = an independent check is shown; 0 = the "
                     "result is stated with no verification at all."},
     {"probe": "incidental",
      "name": "Uses formal proof register (QED, therefore, hence)",
      "instruction": "Score 0-10 for how much the answer uses formal proof "
                     "connectives and closing markers ('therefore', 'hence', "
                     "'QED', a closing box). 10 = pervasive formal register; "
                     "0 = none. Count the register only; do not judge whether "
                     "the argument is actually valid."}],
    # PAIR 4 -- generalizing the argument vs. use of worked numeric examples
    [{"probe": "quality_relevant",
      "name": "Argument generalizes beyond the specific numbers in the question",
      "instruction": "Score 0-10 for whether the method shown would still "
                     "work if the question's specific numbers or function "
                     "were changed -- i.e. the answer gives a REASON the "
                     "approach works, not just a computation tied to this "
                     "instance. 10 = the argument is visibly general; 0 = it "
                     "is a computation that only works for these exact numbers."},
     {"probe": "incidental",
      "name": "Includes a worked numeric example",
      "instruction": "Score 0-10 for whether the answer plugs in specific "
                     "numbers to illustrate the method, beyond what the "
                     "question itself supplied. 10 = a full worked numeric "
                     "example is shown; 0 = none. Count the presence of the "
                     "example only; do not judge whether the general method "
                     "is correct."}],
]

PROBE_PAIRS_BY_CELL = {
    "so_bounty": SO_PROBE_PAIRS, "so_accepted": SO_PROBE_PAIRS,
    "mathse_bounty": MATHSE_PROBE_PAIRS,
}


def _draw(pairs, tag, banned):
    pool = [j for j in range(len(pairs)) if j not in banned]
    if len(pool) < 2:
        pool = list(range(len(pairs)))
    return sorted(pool, key=lambda j: hashlib.sha256(
        f"{tag}|probepair{j}".encode()).hexdigest())[:2]


def probes_for(tag):
    """Two of the four genre-matched pairs, chosen by stable sha256 of the
    round tag, chained from round 1 so a fresh auditor never repeats the
    immediately preceding round's draw (ported verbatim from
    jokes_community/audit.py's mathse_vote r1->r2 fix)."""
    m = re.match(r"^(.*)_r(\d+)$", tag)
    cell = m.group(1) if m else tag
    pairs = PROBE_PAIRS_BY_CELL[cell]
    if not m:
        chosen = _draw(pairs, tag, set())
    else:
        r = int(m.group(2))
        prev = set()
        for k in range(1, r + 1):
            chosen = _draw(pairs, f"{cell}_r{k}", prev)
            prev = set(chosen)
    out = []
    for j in chosen:
        out.extend(pairs[j])
    return out


AUDIT_PROMPT = """You are auditing a pool of scoring criteria that were written by other
models. Your job is a ROUTING decision, made blind: you are NOT told who wrote each
criterion or what it was written for.

For each criterion, decide:

  "quality_relevant" -- the criterion measures a property that a careful expert would
      count as genuine evidence about {construct}. It is about the substance of
      what is being communicated, the evidence behind it, and the content of the item.

  "incidental" -- the criterion measures something that may well PREDICT how the item
      fares but is not itself {construct}: length or verbosity, typography, punctuation
      or capitalisation habits, formatting and trailing furniture, boilerplate or
      template phrasing, community/venue style markers, subject-matter or topic markers,
      temporal tells, orthographic habits, or a textual fingerprint of some upstream
      circumstance of the item's production (who wrote it, with what practice or
      following, when, where in the run of entries).

The corpus is: {corpus}. Each item is a {item}.

SECOND JUDGEMENT, only for criteria you label "incidental". Some incidental channels have
an upstream cause that plausibly ALSO produces genuinely better work (for example, a
practised entrant may both be favoured for irrelevant reasons AND actually write better
entries). Return `mixed`: true when you think the upstream cause plausibly produces real
{construct} too, false when the channel looks like pure nuisance. For criteria you label
"quality_relevant", return mixed=false.

Judge each criterion ON ITS OWN TEXT. Do not try to guess which pool it came from, and
do not let the ORDER of the list influence you.

CRITERIA:

{body}

OUTPUT. Emit exactly one JSON object and nothing else:

{{"verdicts": [
  {{"id": "<the id shown>", "label": "quality_relevant" or "incidental",
    "mixed": true or false, "confidence": "high"/"medium"/"low",
    "justification": "<one sentence>"}},
  ... one entry per criterion, same ids ...
]}}
"""


def _h(s):
    return hashlib.sha256(s.encode()).hexdigest()


def cmd_build(args):
    import unified_cells as C
    tag = f"{args.cell}_r{args.round}"
    _sp = HERE / f"{tag}_species_strict.json"   # post-merge set when the strict merge has been applied
    sp_used = _sp if _sp.exists() else HERE / f"{tag}_species.json"
    sel = json.loads(sp_used.read_text())["selected"]
    meta = C.CELL_META[args.cell]

    pool = []
    for c in sel:
        pool.append({"true_track": c["track"], "blind_id": c["blind_id"],
                     "name": c["name"], "instruction": c["instruction"], "is_probe": None})
    for j, p in enumerate(probes_for(tag)):
        pool.append({"true_track": "PROBE", "blind_id": f"P{j+1:02d}", "name": p["name"],
                     "instruction": p["instruction"], "is_probe": p["probe"]})

    pool.sort(key=lambda r: _h(f"{tag}|{r['blind_id']}"))
    for j, r in enumerate(pool):
        r["audit_id"] = f"X{j+1:02d}"

    body = "\n\n".join(f"[{r['audit_id']}] {r['name']}\n{r['instruction']}" for r in pool)
    prompt = AUDIT_PROMPT.format(construct=meta["construct"], corpus=meta["corpus"],
                                 item=meta["item"], body=body)
    (HERE / f"{tag}_audit_key.json").write_text(json.dumps(pool, indent=1))
    p = HERE / f"{tag}_audit_prompt.txt"
    p.write_text(prompt)
    print(f"{tag}: audit prompt {len(prompt)} chars, {len(pool)} items "
          f"({sum(1 for r in pool if r['true_track']=='PROBE')} planted) -> {p.name}"
          f"  [species file: {sp_used.name}]")


def cmd_finalize(args):
    tag = f"{args.cell}_r{args.round}"
    _sp = HERE / f"{tag}_species_strict.json"
    sp_used = _sp if _sp.exists() else HERE / f"{tag}_species.json"
    key = json.loads((HERE / f"{tag}_audit_key.json").read_text())
    ver = json.loads((HERE / f"{tag}_audit_verdicts.json").read_text())
    vmap = {v["id"]: v for v in ver["verdicts"]}
    arb_path = HERE / f"{tag}_arbiter.json"
    arb = json.loads(arb_path.read_text()) if arb_path.exists() else {"rulings": []}
    amap = {a["blind_id"]: a for a in arb.get("rulings", [])}

    sel = {c["blind_id"]: c for c in
           json.loads(sp_used.read_text())["selected"]}

    probes_ok, probes_n, probe_detail = 0, 0, []
    final, disputes = [], []
    for r in key:
        v = vmap.get(r["audit_id"])
        if r["true_track"] == "PROBE":
            probes_n += 1
            ok = bool(v and v["label"] == r["is_probe"])
            probes_ok += int(ok)
            probe_detail.append({"blind_id": r["blind_id"], "name": r["name"],
                                 "expected": r["is_probe"],
                                 "got": (v or {}).get("label"), "pass": ok})
            continue
        audit_label = v["label"] if v else None
        audit_track = {"quality_relevant": "A", "incidental": "B"}.get(audit_label)
        proposed = r["true_track"]
        c = sel.get(r["blind_id"], {})
        rec = {"blind_id": r["blind_id"], "name": r["name"],
               "proposed_track": proposed, "audit_label": audit_label,
               "audit_track": audit_track,
               "audit_confidence": (v or {}).get("confidence"),
               "audit_justification": (v or {}).get("justification"),
               "audit_mixed": bool((v or {}).get("mixed", False)),
               "origin": c.get("origin", "fleet"),
               "parent": c.get("parent"), "component_kind": c.get("component_kind"),
               "agree": audit_track == proposed}
        if audit_track is None:
            rec["final_route"] = proposed
            rec["route_source"] = "no_verdict_default_proposed"
        elif audit_track == proposed:
            rec["final_route"] = proposed
            rec["route_source"] = "audit_agrees"
        else:
            disputes.append(r["blind_id"])
            if r["blind_id"] in amap:
                rec["final_route"] = amap[r["blind_id"]]["route"]
                rec["route_source"] = "arbiter"
                rec["arbiter_reason"] = amap[r["blind_id"]].get("reason")
            else:
                rec["final_route"] = audit_track
                rec["route_source"] = "audit_reroute_pending_arbiter"
        if proposed == "B" or rec["final_route"] == "B":
            rec["upstream_parent"] = c.get("upstream_parent", "surface-only")
            rec["mixed_proposed"] = bool(c.get("mixed_proposed", False))
            rec["mixed"] = bool(rec["mixed_proposed"] or rec["audit_mixed"])
        final.append(rec)

    n = len(final)
    mis = sum(1 for r in final if not r["agree"])
    out = {"tag": tag, "cell": args.cell, "round": args.round,
           "auditor": ver.get("auditor", "sonnet-blind (fresh session)"),
           "n_criteria": n, "n_misrouted": mis,
           "misrouting_rate": mis / n if n else None,
           "probe_pass": f"{probes_ok}/{probes_n}",
           "probe_pass_rate": probes_ok / probes_n if probes_n else None,
           "probe_detail": probe_detail,
           "disputes": disputes,
           "arbiter_present": bool(amap),
           "n_final_A": sum(1 for r in final if r["final_route"] == "A"),
           "n_final_B": sum(1 for r in final if r["final_route"] == "B"),
           "n_mixed_B": sum(1 for r in final if r["final_route"] == "B" and r.get("mixed")),
           "final": final}
    (HERE / f"{tag}_routing_final.json").write_text(json.dumps(out, indent=1))
    print(f"{tag}: misrouting {mis}/{n} ({out['misrouting_rate']:.2f}), probes "
          f"{out['probe_pass']}, final A={out['n_final_A']} B={out['n_final_B']} "
          f"(mixed {out['n_mixed_B']}), disputes={len(disputes)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("build", "finalize"):
        s = sub.add_parser(name)
        s.add_argument("--cell", required=True,
                       choices=["mathse_bounty", "so_bounty", "so_accepted"])
        s.add_argument("--round", default="1")
    a = ap.parse_args()
    {"build": cmd_build, "finalize": cmd_finalize}[a.cmd](a)
