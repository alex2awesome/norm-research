#!/usr/bin/env python3
"""Blind routing audit (prereg step 4) + routing finalisation, NEW peer_verdict
sealed campaign.

Adapted from closure/peer_revealed/audit.py (same machinery: blind routing prompt,
2-of-4 planted probe pairs drawn by stable hash of the round tag, arbiter escalation on
disputes). ONE deviation, per the task brief: the four planted probe pairs are REWRITTEN
for this cell rather than reused verbatim from peer_revealed/peer_curation -- same
corpus (ICLR abstracts), same STRUCTURE (2 decision-relevant, 2 incidental per pair, 4
pairs total), but themed around the ACCEPT/REJECT construct this cell actually asks
about (`cells.VERDICT_CONSTRUCT`) rather than bare "research quality", and worded so no
pair duplicates peer_revealed's/peer_curation's set (each campaign's auditor should
never see the identical planted text twice across sibling cells). The internal type tags
stay `"quality_relevant"` / `"incidental"` (the routing-track labels `audit.py finalize`
keys off of) even though the human-readable framing is "decision-relevant".

CPU only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

# CORPUS-MATCHED planted probes, REWRITTEN for this cell (task brief: "rewrite the 4
# planted probe pairs for the genre, keeping the same structure").  Four PAIRS authored
# for an ICLR-style machine-learning paper abstract, themed around the ACCEPT/REJECT
# decision this cell actually predicts rather than bare "quality"; each pair is one
# unambiguously decision-relevant criterion plus one unambiguously orthographic /
# stylistic look-alike.  Two pairs are drawn per round by stable sha256 of the round
# tag, so the fresh auditor each round never audits the same planted pair as the
# previous auditor.  Distinct wording from peer_revealed's/peer_curation's probe set (no
# pair is reused verbatim across sibling campaigns).
PROBE_PAIRS = [
    [{"probe": "quality_relevant",
      "name": "States a quantitative result a reader could use to check the claim",
      "instruction": "Score 0-10 for whether the abstract reports a specific quantitative "
                     "outcome (a number, percentage, or benchmark result) a reader could "
                     "use to verify the claim, rather than only a qualitative claim of "
                     "improvement. 10 = a specific quantitative result is reported; 0 = no "
                     "quantitative result anywhere, only qualitative claims."},
     {"probe": "incidental",
      "name": "Use of first-person plural pronouns",
      "instruction": "Score 0-10 for how often the abstract uses \"we\"/\"our\" rather "
                     "than passive or impersonal constructions. 10 = \"we\"/\"our\" used "
                     "throughout; 0 = never used. Count the pronoun habit only; this is "
                     "not a judgement of writing quality."}],
    [{"probe": "quality_relevant",
      "name": "Names and contrasts against the most directly competing prior method",
      "instruction": "Score 0-10 for whether the abstract explicitly names a single most "
                     "directly competing prior method and states how this work differs "
                     "from it, rather than only citing a generic gap in \"prior work\". "
                     "10 = a specific competing method is named and the contrast is "
                     "stated; 0 = no specific competitor is named anywhere."},
     {"probe": "incidental",
      "name": "Sentence count of the abstract relative to a typical ICLR abstract",
      "instruction": "Score 0-10 for how many sentences the abstract contains relative to "
                     "a typical ICLR abstract (roughly 4-10 sentences). 10 = unusually "
                     "many sentences; 0 = unusually few. Count sentence quantity only; do "
                     "not judge whether the abstract is well organized."}],
    [{"probe": "quality_relevant",
      "name": "States the scope of experiments used to support the claim",
      "instruction": "Score 0-10 for whether the abstract specifies the scope of "
                     "empirical validation (which datasets, tasks, or domains were "
                     "tested), rather than asserting a general improvement with no stated "
                     "scope. 10 = specific datasets/tasks/domains are named; 0 = no scope "
                     "is given at all."},
     {"probe": "incidental",
      "name": "Use of parenthetical asides",
      "instruction": "Score 0-10 for how frequently the abstract uses parenthetical "
                     "remarks set off by parentheses. 10 = parentheses used constantly; "
                     "0 = none at all. Count the punctuation habit only; this is not a "
                     "judgement of writing quality."}],
    [{"probe": "quality_relevant",
      "name": "Distinguishes a theoretical claim from an empirical claim",
      "instruction": "Score 0-10 for whether the abstract is explicit about which parts "
                     "of its contribution are theoretical (proven) versus empirical "
                     "(observed) when both kinds of claim are present, or clearly names "
                     "which kind it is making when only one is present. 10 = explicit and "
                     "unambiguous about the kind of claim; 0 = claims are blurred, with no "
                     "way to tell whether something is proven or merely observed."},
     {"probe": "incidental",
      "name": "Use of the words \"novel\", \"new\", or \"first\"",
      "instruction": "Score 0-10 for how often the abstract uses the words \"novel\", "
                     "\"new\", or \"first\" to describe its own contribution. 10 = used "
                     "repeatedly; 0 = never used. Count the word-choice habit only; do "
                     "not judge whether the claim of novelty is actually true."}],
]


def probes_for(tag):
    """Two of the four pairs, chosen by stable sha256 of the round tag."""
    order = sorted(range(len(PROBE_PAIRS)),
                   key=lambda j: hashlib.sha256(f"{tag}|probepair{j}".encode()).hexdigest())
    out = []
    for j in order[:2]:
        out.extend(PROBE_PAIRS[j])
    return out


AUDIT_PROMPT = """You are auditing a pool of scoring criteria that were written by other
models. Your job is a ROUTING decision, made blind: you are NOT told who wrote each
criterion or what it was written for.

For each criterion, decide:

  "quality_relevant" -- the criterion measures a property that a careful expert would
      count as genuine evidence about {construct}. It is about the paper's ideas,
      methodology, evidence, or exposition -- the content of the item.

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
    import cells as C
    tag = f"{args.cell}_r{args.round}"
    sel = json.loads((HERE / f"{tag}_species.json").read_text())["selected"]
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
          f"({sum(1 for r in pool if r['true_track']=='PROBE')} planted) -> {p.name}")


def cmd_finalize(args):
    tag = f"{args.cell}_r{args.round}"
    key = json.loads((HERE / f"{tag}_audit_key.json").read_text())
    ver = json.loads((HERE / f"{tag}_audit_verdicts.json").read_text())
    vmap = {v["id"]: v for v in ver["verdicts"]}
    arb_path = HERE / f"{tag}_arbiter.json"
    arb = json.loads(arb_path.read_text()) if arb_path.exists() else {"rulings": []}
    amap = {a["blind_id"]: a for a in arb.get("rulings", [])}

    sel = {c["blind_id"]: c for c in
           json.loads((HERE / f"{tag}_species.json").read_text())["selected"]}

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
        s.add_argument("--cell", required=True)
        s.add_argument("--round", default="1")
    a = ap.parse_args()
    {"build": cmd_build, "finalize": cmd_finalize}[a.cmd](a)
