#!/usr/bin/env python3
"""Self-contained HTML page for hand annotation of the high-gap items (2026-09-26).

Author: "set up an HTML page with the most tacit passages + your description labels so that I can do some annotation
myself". Per task (16 tasks of outputs/item_gaps_v2): every high-gap item (high.jsonl, sorted by the full model's minus the articulated model's probability of the true label),
the task's descriptions from item_gap_prevalence.P with each one's indicator on the item (fires / does not / no scores),
the hand-check verdict of the description (scratchpad verified_properties.json, copied to annotation/verified.json),
and the per-item Codex reading (annot/peritem_codex.jsonl). Annotations live in the browser (localStorage) and export
as JSON or long-format CSV.
Usage: python item_gap_annotation_page.py [--max-chars 12000]
Output: outputs/item_gaps_v2/annotation/tacit_passages.html
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
OUT = REPO / "outputs" / "item_gaps_v2"
DEST = OUT / "annotation"
TEMPLATE = HERE / "item_gap_annotation_template.html"

NAMES = {
    "cw_community": "Story upvotes", "jokes_community": "Joke upvotes", "hashtagwars_verdict": "HashtagWars pick",
    "bbc_mostread": "BBC most-read", "press_verdict": "Press pickup", "homepage_curation_storygrouped": "Homepage placement",
    "mathse_vote_score": "Math.SE answer votes", "mathse_accepted_verdict": "Math.SE accepted answer",
    "aops_curation": "AoPS editorial approach", "code_v3": "Pull request merged", "peer_verdict": "ICLR accept/reject",
    "peer_revealed": "Citation percentile", "peer_curation": "Spotlight/oral pick", "nc_responded": "N&C: received a response",
    "nc_outcome": "N&C: rule change made", "nc_agree": "N&C: agreement",
}
ORDER = list(NAMES)
# Author (2026-09-27): "the ones that you CAN measure, articulate and detect ... please just measure these and remove
# them. Please only leave the ones that feel more genuinely tacit for me to evaluate." Everything else in P is measured
# (item_gap_prevalence) and, when my flag fires on a passage, listed under the passage as detected, not asked about.
KEEP = {
    "cw_community": ["Payoff on a reference the reader must already know", "Withholds a key fact about its situation or narrator",
                     "Uses the prompt as a springboard and goes elsewhere", "Scenes of dialogue that do not change the situation",
                     "Rough mechanics tolerated when the concept carries"],
    "jokes_community": ["Pun by sound or spelling, including one the text does not spell out", "Punchline left out; the reader completes it from a template",
                        "Deadpan literal statement that refuses to be a joke", "A move regular readers would treat as cheap or overused", "Payoff is only the slur or shock"],
    "mathse_vote_score": ["Engages the asker's own attempt or wording (judge)", "A hint or pointer that leaves the rest to the asker (judge)", "Corrects a misconception in the question (judge)"],
    "mathse_accepted_verdict": ["Engages the asker's own attempt or wording (judge)", "A hint that leaves the rest to the asker (judge)", "Corrects a misconception in the question (judge)"],
    "peer_verdict": ["Finding about a class of methods or a widely held belief (judge)", "Overturns or qualifies an accepted explanation (judge)"],
    "bbc_mostread": ["Curiosity, oddity or explainer (judge)", "Famous person without a linked news event (judge)"],
    "press_verdict": ["Statement responding to an event (verdict, lawsuit, crash, controversy) (judge)", "Matter of public concern beyond customers (judge)"],
    "nc_responded": ["One discrete request the agency could answer (judge)"],
    "nc_outcome": ["Narrow, specific change (a definition, number, wording, deadline) (judge)"],
    "hashtagwars_verdict": ["An obvious pun many players would send (judge)"],
}


def _mod(path, alias):
    spec = importlib.util.spec_from_file_location(alias, str(path)); m = importlib.util.module_from_spec(spec)
    sys.modules[alias] = m; spec.loader.exec_module(m); return m


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--max-chars", type=int, default=12000); a = ap.parse_args()
    PV = _mod(HERE / "item_gap_prevalence.py", "item_gap_prevalence_mod")
    AN = _mod(HERE / "item_gap_annotate.py", "item_gap_annotate_mod")
    ver = json.loads((DEST / "verified.json").read_text())
    vmap = {}
    for status, rows in ver.items():
        for r in rows:
            for lab in {r["property"], (r.get("prev") or [None, None])[1]}:
                if lab:
                    vmap[(r["task"], lab)] = r
    tasks = []
    for cell in ORDER:
        if not (OUT / cell / "high.jsonl").exists():
            continue
        items, _g, feat = PV.load_task(cell)
        pos = {i: k for k, i in enumerate(items.id)}
        descs, cols = [], []
        for prop in PV.P.get(cell, []):
            label, bin_, method, spec = prop
            v = None if method == "none" else PV.indicator(cell, items, prop, feat)
            r = vmap.get((cell, label))
            status = ("not measured" if method == "none" else "no scores yet" if v is None
                      else (r["measurement"].lower() if r else "not hand-checked"))
            descs.append({
                "label": re.sub(r"\s*\(judge\)$", "", label), "ask": label in KEEP.get(cell, []), "bin": bin_.lower(), "method": {"judge": "judge", "judge_sp": "judge"}.get(method, "pattern" if method.startswith("rx") else "computed" if method == "fn" else "none" if method == "none" else "structure"),
                "status": status, "construct": (r or {}).get("construct", "").lower(), "scope": (r or {}).get("scope", "").lower(),
                "flag": (r or {}).get("flag", "none").lower(), "check": f"{r['present_ok']} flagged, {r['absent_ok']} unflagged" if r else "",
                "note": (r or {}).get("note", ""),
                "share": (r["prev"][0] if r and r.get("prev") else (f"{100 * np.nanmean(v):.1f}%" if v is not None and np.isfinite(np.nanmean(v)) else "")),
            })
            cols.append(v)
        codex = {}
        f = OUT / cell / "annot" / "peritem_codex.jsonl"
        if f.exists():
            for l in open(f):
                r = json.loads(l)
                if r.get("kind") == "high" and isinstance(r.get("parsed"), dict):
                    codex[str(r["id"])] = r["parsed"]
        its = []
        # high-gap items first, then the matched low-gap items (articulable.jsonl) the body compares them with
        srcs = [("high", OUT / cell / "high.jsonl"), ("matched", OUT / cell / "articulable.jsonl")]
        for kind, path in srcs:
          if not path.exists():
            continue
          for l in open(path):
              r = json.loads(l); i = str(r["id"]); y = int(r["y"])
              k = pos.get(i)
              t = r["text"]
              pT = r["p_T"] if y == 1 else 1 - r["p_T"]; pVA = r["p_VA"] if y == 1 else 1 - r["p_VA"]
              fl = []
              for v in cols:
                  if v is None or k is None or not np.isfinite(v[k]):
                      fl.append(-1)
                  else:
                      fl.append(int(v[k] >= .5))
              c = codex.get(i) or {}
              its.append({
                  "id": i, "kind": kind, "y": y, "pT": round(float(pT), 3), "pVA": round(float(pVA), 3), "gap": round(float(r["gap_bits"]), 2),
                  "floor": bool(pVA <= .002 or r["gap_bits"] > 6), "text": t[: a.max_chars], "len": len(t), "f": fl,
                  "cx": {"why": c.get("why_reader", ""), "miss": c.get("why_checklist_misses", ""), "crit": c.get("candidate_criteria", []) or [],
                         "genre": c.get("genre_or_register", "")} if c else None,
              })
          # probability difference, not bits: the isotonic floor inflates bits (see the "floor" badge)
        its.sort(key=lambda d: (d["kind"] != "high", -(d["pT"] - d["pVA"]) if d["kind"] == "high" else 0))
        tasks.append({"key": cell, "name": NAMES[cell], "blurb": AN.TASK_BLURB.get(cell, ""), "descs": descs, "items": its})
        print(f"{cell}: {sum(d['kind']=='high' for d in its)} high-gap + {sum(d['kind']=='matched' for d in its)} matched items, {sum(d['ask'] for d in descs)} asked of {len(descs)} descriptions, {sum(1 for d in its if d['cx'])} with a Codex reading", flush=True)
    data = json.dumps({"built": "2026-09-26", "tasks": tasks}, ensure_ascii=False).replace("</", "<\\/")
    html = TEMPLATE.read_text().replace("/*__DATA__*/null", data)
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / "tacit_passages.html").write_text(html)
    print(DEST / "tacit_passages.html", f"{len(html) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
