#!/usr/bin/env python3
"""BLIND PAIRWISE SPECIES MERGE for the UNIFIED-X bounty/verdict cells, ported
from jokes_community/species_merge.py.

Algorithm UNCHANGED from the jokes original: bge-large cosine only SHORTLISTS
candidate cross-proposer pairs (cos >= SHORTLIST_COS); concept IDENTITY is
decided by two independent sealed blind judges reading the same packet,
STRICT (a pair merges only when EVERY judge says SAME). Runs on BOTH tracks
(A and B), same as jokes -- this campaign reports missing mass on both sides.

WHAT IS PORTED VERBATIM: `_merge_track`, `cmd_apply`'s re-selection and
Good-Turing recomputation, the STRICT rule, the `--inplace` default-off
behaviour (writes a NEW `<tag>_species_strict.json` rather than clobbering
`<tag>_species.json`, and only if you ask for `apply` at all -- which THIS
round does not, since it needs two sealed judges).

WHAT CHANGED, and why:
  * proposals are read from `<cell>_r<round>_proposals.json`
    (harness_unified.py's schema) and passed through
    `unified_species._normalize()` for the same field-name adapter
    `unified_species.py` uses (description->instruction, parent->
    upstream_parent, mixed str->bool, synthesized pid). See that file's
    docstring for the exact table.
  * the two planted identity ANCHOR pairs are REWRITTEN per genre (this
    campaign covers Stack Overflow answers and Math.SE answers, not jokes):
    see ANCHORS_BY_CELL below. Same STRUCTURE as the jokes anchors (one
    genuinely-same pair worded two ways, one superficially-similar-but-
    actually-different pair), just re-authored for the corpus.

  build   -> <cell>_r<round>_bmerge_packet.json  (blind judge packet + anchors)
            + <cell>_r<round>_bmerge_key.json    (the provenance key, NOT sent
              to the judges)
  apply   -> NOT RUN this round (needs two sealed blind judges; see DISPATCH.md)

CPU only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "robust_mm"))
import embed_lib as E  # noqa: E402

from unified_species import _normalize  # noqa: E402

SHORTLIST_COS = 0.55


def _h(s):
    return hashlib.sha256(s.encode()).hexdigest()


# Planted identity anchors, corpus-matched (the freeze's anchor requirement:
# every blind judging batch carries known-label items), one set per genre.
# Same structure as jokes_community/species_merge.py's ANCHOR_SAME/ANCHOR_DIFF:
# one pair that IS the same concept worded two ways, one pair that LOOKS
# similar but is a genuinely different concept (one format/nuisance-shaped,
# one construct-shaped).
SO_ANCHOR_SAME = [
    ("States the root cause of the failure",
     "Score 0-10 for how clearly the answer identifies WHY the asker's original "
     "code or approach did not work, before proposing a fix. Extent only; do "
     "not judge whether the fix itself is correct.",
     "Diagnoses the underlying bug before fixing it",
     "Score 0-10 for whether the answer explains the mechanism behind the "
     "failure -- not just what to change, but why the original code broke. "
     "Extent only; do not judge the quality of the fix."),
]
SO_ANCHOR_DIFF = [
    ("Density of inline code formatting",
     "Score 0-10 for how much of the answer's text sits inside backticks or "
     "code fences relative to prose. Count only; do not judge whether the "
     "code shown is correct or whether it is effective.",
     "Fix directly addresses the asker's exact error",
     "Score 0-10 for whether the proposed fix targets the specific failure "
     "the asker reported, as opposed to a generic alternative approach. Judge "
     "relevance of the fix, not how much of the answer is code."),
]
MATHSE_ANCHOR_SAME = [
    ("States which theorem or identity licenses the key step",
     "Score 0-10 for whether the answer names or states the specific "
     "mathematical fact (theorem, identity, definition) that justifies its "
     "pivotal step. Extent only; do not judge whether the proof overall is "
     "correct.",
     "Cites the mathematical fact behind the crucial move",
     "Score 0-10 for how explicitly the answer identifies the theorem, lemma "
     "or identity that makes its central step valid, as opposed to asserting "
     "the step without justification. Extent only."),
]
MATHSE_ANCHOR_DIFF = [
    ("Density of LaTeX/notation markup",
     "Score 0-10 for how much of the answer is inline math notation (dollar "
     "signs, fractions, sums, etc.) relative to prose. Count only; do not "
     "judge correctness or elegance.",
     "Handles the edge case or boundary condition the question raises",
     "Score 0-10 for whether the answer explicitly addresses a boundary or "
     "edge case implied by the question (e.g. division by zero, negative "
     "values, a degenerate case), as opposed to treating only the generic "
     "case. Judge substance, not notation."),
]
ANCHORS_BY_CELL = {
    "so_bounty": (SO_ANCHOR_SAME, SO_ANCHOR_DIFF),
    "so_accepted": (SO_ANCHOR_SAME, SO_ANCHOR_DIFF),
    "mathse_bounty": (MATHSE_ANCHOR_SAME, MATHSE_ANCHOR_DIFF),
}


def cmd_build(a):
    tag = f"{a.cell}_r{a.round}"
    d = json.loads((HERE / f"{a.cell}_r{a.round}_proposals.json").read_text())
    pool = _normalize(a.cell, a.round, d["proposals"])
    anchor_same, anchor_diff = ANCHORS_BY_CELL[a.cell]
    packet = {"tag": tag, "shortlist_cos": SHORTLIST_COS, "items": [], "anchors": [],
              "tracks": a.tracks.split(",")}
    for track in a.tracks.split(","):
        P = [p for p in pool if p["track"] == track]
        if not P:
            continue
        texts = [f"{p['name']}. {p['instruction']}" for p in P]
        V = E.embed(texts, verbose=False)
        S = V @ V.T
        np.fill_diagonal(S, 0.0)
        pairs = []
        for i in range(len(P)):
            for j in range(i + 1, len(P)):
                if P[i]["proposer"] == P[j]["proposer"]:
                    continue          # never merge one proposer's own two proposals
                if S[i, j] >= SHORTLIST_COS:
                    pairs.append((i, j, float(S[i, j])))
        pairs.sort(key=lambda t: -t[2])
        pairs = pairs[:a.max_pairs]
        for k, (i, j, s) in enumerate(pairs):
            packet["items"].append({
                "pair_id": f"{track}Q{k+1:03d}", "track": track, "cos": s,
                "X_name": P[i]["name"], "X_desc": P[i]["instruction"],
                "Y_name": P[j]["name"], "Y_desc": P[j]["instruction"],
                "_i": i, "_j": j})
    for k, (xn, xd, yn, yd) in enumerate(anchor_same):
        packet["anchors"].append({"pair_id": f"AS{k+1}", "truth": "SAME",
                                  "X_name": xn, "X_desc": xd, "Y_name": yn, "Y_desc": yd})
    for k, (xn, xd, yn, yd) in enumerate(anchor_diff):
        packet["anchors"].append({"pair_id": f"AD{k+1}", "truth": "DIFFERENT",
                                  "X_name": xn, "X_desc": xd, "Y_name": yn, "Y_desc": yd})
    blind = {"items": [{k: v for k, v in it.items()
                        if not k.startswith("_") and k != "track"}
                       for it in packet["items"]],
             "anchors": packet["anchors"]}
    (HERE / f"{tag}_bmerge_key.json").write_text(json.dumps(packet, indent=1))
    (HERE / f"{tag}_bmerge_packet.json").write_text(json.dumps(blind, indent=1))
    print(f"{tag}: {len(packet['items'])} cross-proposer pairs shortlisted "
          f"(cos >= {SHORTLIST_COS}) over tracks {a.tracks} + "
          f"{len(packet['anchors'])} anchors -> {tag}_bmerge_packet.json")


def _merge_track(track, P, key_items, maps):
    par = list(range(len(P)))

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    edges = 0
    for it in key_items:
        if it.get("track", "B") != track:
            continue
        if all(m.get(it["pair_id"]) == "SAME" for m in maps):
            a_, b_ = find(it["_i"]), find(it["_j"])
            if a_ != b_:
                par[a_] = b_
                edges += 1
    groups = {}
    for i in range(len(P)):
        groups.setdefault(find(i), []).append(i)
    rows = []
    for root, idx in groups.items():
        props = sorted({P[i]["proposer"] for i in idx})
        fams = sorted({P[i]["family"] for i in idx})
        rep = min(idx, key=lambda i: _h(P[i]["pid"]))
        rows.append({"n_members": len(idx), "n_proposers": len(props),
                     "n_families": len(fams), "proposers": props, "families": fams,
                     "rep": rep, "members": idx, "sort_hash": _h(P[rep]["pid"]),
                     "rep_name": P[rep]["name"]})
    rows.sort(key=lambda r: (-r["n_proposers"], -r["n_members"], r["sort_hash"]))
    return rows, edges


def cmd_apply(a):
    tag = f"{a.cell}_r{a.round}"
    key = json.loads((HERE / f"{tag}_bmerge_key.json").read_text())
    sp = json.loads((HERE / f"{tag}_species.json").read_text())
    d = json.loads((HERE / f"{a.cell}_r{a.round}_proposals.json").read_text())
    pool = _normalize(a.cell, a.round, d["proposals"])
    maps = [{v["pair_id"]: v["verdict"].upper()
             for v in json.loads(Path(p).read_text())["verdicts"]}
            for p in a.verdicts.split(",")]

    anchors = []
    for an in key["anchors"]:
        got = [m.get(an["pair_id"]) for m in maps]
        anchors.append({"pair_id": an["pair_id"], "truth": an["truth"], "got": got,
                        "pass": [g == an["truth"] for g in got]})

    if a.inplace:
        (HERE / f"{tag}_species.PREMERGE.json").write_text(json.dumps(sp, indent=1))
    tracks = [t for t in a.tracks.split(",") if t in sp["tracks"]]
    newsel, summary = [], {}
    for track in ("A", "B"):
        if track not in sp["tracks"]:
            continue
        if track not in tracks:
            newsel += [c for c in sp["selected"] if c["track"] == track]
            continue
        P = [p for p in pool if p["track"] == track]
        rows, edges = _merge_track(track, P, key["items"], maps)
        k_t = sum(1 for c in sp["selected"] if c["track"] == track)
        chosen = rows[:k_t]
        for n, r in enumerate(chosen):
            p = P[r["rep"]]
            rec = {"track": track, "blind_id": f"{track}{n+1:02d}", "name": p["name"],
                   "instruction": p["instruction"], "rationale": p.get("rationale", ""),
                   "pid": p["pid"], "proposer": p["proposer"], "family": p["family"],
                   "n_proposers_naming": r["n_proposers"], "n_members": r["n_members"],
                   "member_names": sorted({P[i]["name"] for i in r["members"]})}
            if track == "B":
                rec["upstream_parent"] = p.get("upstream_parent", "surface-only")
                rec["mixed_proposed"] = bool(p.get("mixed", False))
                rec["upstream_parent_all_members"] = sorted(
                    {str(P[i].get("upstream_parent")) for i in r["members"]})
                rec["mixed_any_member"] = bool(any(P[i].get("mixed") for i in r["members"]))
            newsel.append(rec)

        S_obs = len(rows)
        f1 = sum(1 for r in rows if r["n_members"] == 1)
        f2 = sum(1 for r in rows if r["n_members"] == 2)
        merged_gt = {"N_proposals": len(P), "S_obs": S_obs, "f1": f1, "f2": f2,
                     "good_turing_missing_mass": f1 / max(1, len(P)),
                     "cross_proposer_recapture":
                         sum(1 for r in rows if r["n_proposers"] >= 2) / max(1, S_obs),
                     "species_named_by_ge2_families":
                         sum(1 for r in rows if r["n_families"] >= 2),
                     "identity_rule": "blind pairwise, STRICT (all judges must say SAME)",
                     "n_judges": len(maps)}
        blk = sp["tracks"][track]
        blk["species_table_PREMERGE_tau_only"] = blk["species_table"]
        blk["species_table"] = [{k: v for k, v in r.items()
                                 if k not in ("members", "rep")} for r in rows]
        blk["n_species_PREMERGE_tau_only"] = blk["n_species"]
        blk["n_species"] = S_obs
        blk["good_turing_PREMERGE_tau_only"] = blk["good_turing"]
        blk["good_turing"] = merged_gt
        summary[track] = {"merge_edges": edges,
                          "species_before": blk["n_species_PREMERGE_tau_only"],
                          "species_after": S_obs, "merged_good_turing": merged_gt}

    sp["selected"] = newsel
    sp["b_merge"] = {
        "rule": "FREEZE DECLARATION identity rule -- concept identity by full-recall blind "
                "pairwise adjudication, never embedding-tau. The cosine only shortlisted "
                "candidate pairs (cross-proposer pairs at cos >= %.2f)." % SHORTLIST_COS,
        "tracks_merged": tracks,
        "judges": [json.loads(Path(p).read_text()).get("judge", "sealed-blind")
                   for p in a.verdicts.split(",")],
        "strict": True,
        "n_pairs_adjudicated": len(key["items"]),
        "anchor_battery": anchors,
        "anchor_all_pass": all(all(x["pass"]) for x in anchors),
        "per_track": summary,
    }
    out_path = (HERE / f"{tag}_species.json") if a.inplace else \
        (HERE / f"{tag}_species_strict.json")
    out_path.write_text(json.dumps(sp, indent=1))
    print(f"wrote {out_path.name} (inplace={a.inplace})")
    print(json.dumps({"per_track": summary, "anchors": anchors}, indent=1))
    print("\nselected after merge:")
    for c in newsel:
        print(f"  {c['blind_id']} P={c['n_proposers_naming']} m={c['n_members']} | "
              f"{c['name'][:60]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--cell", required=True,
                   choices=["mathse_bounty", "so_bounty", "so_accepted"])
    b.add_argument("--round", required=True)
    b.add_argument("--tracks", default="A,B")
    b.add_argument("--max-pairs", type=int, default=120)
    p = sub.add_parser("apply")
    p.add_argument("--cell", required=True,
                   choices=["mathse_bounty", "so_bounty", "so_accepted"])
    p.add_argument("--round", required=True)
    p.add_argument("--tracks", default="A,B")
    p.add_argument("--verdicts", required=True)
    p.add_argument("--inplace", action="store_true",
                   help="legacy behaviour: rewrite <tag>_species.json in place. "
                        "Default writes a NEW <tag>_species_strict.json.")
    a = ap.parse_args()
    {"build": cmd_build, "apply": cmd_apply}[a.cmd](a)
