#!/usr/bin/env python3
"""Item-level articulability gap: SYNTHESIS of the per-item explanations (2026-09-24).

The per-item pass wrote, for every high-tacit item (and every negative-gap item), a short account
of why readers would prefer it, why a checklist would miss that, and three candidate criteria.
This step asks the annotator to read all of them for a task and state the recurring properties:
what the high-tacit items have in common, how often each property recurs, which items are the
clearest examples, and a final list of candidate criteria that would catch them. Two chunked
calls plus one merge call per group, so nothing is truncated. Same Codex backend and quota
handling as item_gap_annotate.py.

Usage: python item_gap_synthesize.py --cell cw_community [--cell ...] --backend codex
Output: outputs/item_gaps/<cell>/annot/synthesis_<backend>.json (+ .md)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from item_gap_annotate import LIMIT_RE, TASK_BLURB, call_claude, call_codex, load, parse_json  # noqa: E402

REPO = Path(os.environ.get("NR_REPO", Path(__file__).resolve().parents[3]))
OUT = REPO / "outputs" / os.environ.get("ITEM_GAPS_OUT", "item_gaps")  # ITEM_GAPS_OUT=item_gaps_v2 for the 200-item design

SYNTH = """You are synthesising analyst notes about a human preference label. TASK: {blurb}.

Each note below describes one item on which a model that reads the whole text predicted the label correctly while a checklist of stated quality criteria got it wrong ({kind}). Each note gives: the label, an account of why readers would react as they did, why a checklist misses it, and candidate criteria.

NOTES:
{notes}

Answer in JSON with these keys:
- "properties": a list of 5-10 entries, each {{"property": <one sentence naming a recurring property of these items>, "n_items": <how many of the notes above show it>, "example_ids": [<up to 4 ids>], "label_pattern": <"mostly preferred", "mostly not preferred" or "both">, "why_checklist_misses": <one sentence>}}, ordered by n_items.
- "candidate_criteria": a list of 5-8 short, scorable statements (a judge could score any item of this task 0/0.5/1 on each) that would catch these items if added to the checklist.
- "summary": 3-5 sentences on what unites the high-tacit items of this task, in plain language.
Output only the JSON."""

MERGE = """Below are {k} partial syntheses of the same set of analyst notes (each covered a different subset of items). TASK: {blurb}.

{parts}

Merge them into one JSON with the same keys ("properties" with summed n_items and merged example_ids, ordered by n_items; "candidate_criteria" deduplicated, 6-10 entries; "summary" 4-6 sentences). Do not invent properties that appear in none of the parts. Output only the JSON."""


def notes_for(rows, maxc=700):
    out = []
    for r in rows:
        p = r.get("parsed") or {}
        if not p:
            continue
        out.append(f"[{r['id']}] label={'preferred' if r['y'] == 1 else 'not preferred'}; gap={r['gap_bits']:+.2f} bits\n  why: {str(p.get('why_reader',''))[:maxc]}\n  misses: {str(p.get('why_checklist_misses',''))[:300]}\n  criteria: {' | '.join(str(c) for c in (p.get('candidate_criteria') or [])[:3])[:400]}\n  register: {p.get('genre_or_register','')}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", action="append", required=True)
    ap.add_argument("--backend", choices=["claude", "codex"], default="codex")
    ap.add_argument("--model", default=None)
    ap.add_argument("--chunk", type=int, default=50)
    a = ap.parse_args()
    model = a.model or ("claude-opus-5" if a.backend == "claude" else "gpt-5.6-sol")
    call = call_claude if a.backend == "claude" else call_codex
    for cell in a.cell:
        ad = OUT / cell / "annot"; sd = ad / f"synthesis_{a.backend}"; sd.mkdir(parents=True, exist_ok=True)
        rows = load(ad / f"peritem_{a.backend}.jsonl")
        blurb = TASK_BLURB.get(cell, cell)
        result = {"cell": cell, "backend": a.backend, "model": model, "groups": {}}
        for kind, label in (("high", "the full model was right and the checklist wrong"), ("neggap", "the checklist was right and the full model wrong")):
            notes = notes_for([r for r in rows if r.get("kind") == kind])
            if len(notes) < 5:
                result["groups"][kind] = {"n_notes": len(notes), "note": "too few notes"}; continue
            parts = []
            for i in range(0, len(notes), a.chunk):
                f = sd / f"{kind}__part{i // a.chunk}.txt"
                if not f.exists():
                    rc, txt = call(SYNTH.format(blurb=blurb, kind=label, notes="\n\n".join(notes[i:i + a.chunk])), str(f), model)
                    if txt.startswith("LIMIT:"):
                        print("[synth] quota/login limit; stopping", flush=True); sys.exit(75)
                js = parse_json(f.read_text())
                if js:
                    parts.append(js)
            if not parts:
                result["groups"][kind] = {"n_notes": len(notes), "note": "no parseable part"}; continue
            if len(parts) == 1:
                merged = parts[0]
            else:
                f = sd / f"{kind}__merged.txt"
                if not f.exists():
                    rc, txt = call(MERGE.format(k=len(parts), blurb=blurb, parts="\n\n".join(f"PART {j+1}:\n{json.dumps(p)[:6000]}" for j, p in enumerate(parts))), str(f), model)
                    if txt.startswith("LIMIT:"):
                        print("[synth] quota/login limit; stopping", flush=True); sys.exit(75)
                merged = parse_json(f.read_text()) or parts[0]
            result["groups"][kind] = {"n_notes": len(notes), "n_parts": len(parts), "synthesis": merged}
        (ad / f"synthesis_{a.backend}.json").write_text(json.dumps(result, indent=1))
        with open(ad / f"synthesis_{a.backend}.md", "w") as fh:
            fh.write(f"# {cell}: what the high-tacit items have in common ({a.backend} {model})\n\n")
            for kind, g in result["groups"].items():
                s = g.get("synthesis")
                if not s:
                    fh.write(f"## {kind}: {g.get('note')}\n\n"); continue
                fh.write(f"## {kind} ({g['n_notes']} notes)\n\n{s.get('summary','')}\n\n")
                for p in s.get("properties", []):
                    ex = ", ".join(str(x) for x in (p.get("example_ids") or [])[:3])  # ids may come back as ints
                    fh.write(f"- ({p.get('n_items')}, {p.get('label_pattern')}) {p.get('property')}  \n  misses: {p.get('why_checklist_misses')}  \n  e.g. {ex}\n")
                fh.write("\nCandidate criteria:\n" + "".join(f"- {c}\n" for c in s.get("candidate_criteria", [])) + "\n")
        print(f"[synth] {cell}: " + json.dumps({k: (v.get('n_notes'), bool(v.get('synthesis'))) for k, v in result['groups'].items()}), flush=True)


if __name__ == "__main__":
    main()
