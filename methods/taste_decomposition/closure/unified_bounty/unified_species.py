#!/usr/bin/env python3
"""Species clustering + per-round Good-Turing missing mass for the UNIFIED-X
bounty/verdict cells (mathse_bounty, so_bounty, so_accepted).

Ported from jokes_community/species.py, algorithm UNCHANGED (tau=.79 bge-large
single-linkage on name+description text, Good-Turing missing mass + LOPO
jackknife over proposers, two-tier rule dropping any TIER-D proposal from the
estimator, top-k selection by (n_distinct_proposers desc, n_members desc,
stable sha256)). The only changes are FIELD-NAME adapters for the proposal
schema `harness_unified.py::collect()` actually writes, which differs from the
jokes/mathse_vote `harness_maps.py::collect()` schema this file was written
against:

  jokes/mathse_vote field   unified field           adapter here
  ------------------------  ----------------------  --------------------------
  "instruction"             "description"           _normalize() copies
                                                      description -> instruction
  "pid" (unique proposal id) ABSENT                  _normalize() synthesizes
                                                      pid = sha256(proposer|
                                                      track|index)[:16] --
                                                      deterministic, stable
                                                      across re-runs of THIS
                                                      file on the same
                                                      proposals JSON
  "upstream_parent" (str)   "parent" (str, track B   _normalize() copies
                             only)                   parent -> upstream_parent
  "mixed" (bool)             "mixed": "yes"/"no"     _normalize() casts to bool
                             (str, track B only)
  "rationale" (assumed       "rationale" present on  select() uses .get(...,"")
   always present)           track A only            instead of [...] so a
                                                      track-B record with no
                                                      rationale key never
                                                      KeyErrors
  "tier"                     ABSENT (all proposals    unaffected: species.py's
                             are sealed-fleet, no      `.get("tier","S")` default
                             TIER-D directed sweep     already treats a missing
                             ran for this campaign)    key as sealed (TIER S)

k_A / k_B (the per-round selection budget, 15/10) and the fleet composition
are read from `harness_unified.py` itself (K_A, K_B, CELLS) rather than from
the proposals JSON (which records raw counts under "by_track", not the
selection budget) -- this keeps the two files from drifting apart.

CPU only. Usage:
    python3 unified_species.py --cell so_bounty     --round 1
    python3 unified_species.py --cell so_accepted   --round 1
    python3 unified_species.py --cell mathse_bounty --round 1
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

from harness_unified import K_A, K_B  # noqa: E402

TAU = E.TAU


def _h(s):
    return hashlib.sha256(s.encode()).hexdigest()


def _normalize(cell, round_no, proposals):
    """Adapt harness_unified.py::collect()'s proposal schema onto the field
    names species.py (ported from jokes_community verbatim below) expects.
    Returns a NEW list of dicts; the on-disk proposals JSON is never rewritten."""
    out = []
    for idx, p in enumerate(proposals):
        q = dict(p)
        q["pid"] = _h(f"{cell}|r{round_no}|{p['proposer']}|{p['track']}|{idx}")[:16]
        q["instruction"] = p.get("description", "")
        q.setdefault("rationale", p.get("rationale", ""))
        if p["track"] == "B":
            q["upstream_parent"] = p.get("parent", "surface-only") or "surface-only"
            q["mixed"] = str(p.get("mixed", "no")).strip().lower() in ("yes", "true", "1")
        out.append(q)
    return out


def cluster(props):
    texts = [E.crit_text(p["name"], p["instruction"]) for p in props]
    V = E.embed(texts, verbose=False)
    S = V @ V.T
    lab = E.single_linkage(S, TAU)
    return lab, S


def gt_block(props, lab):
    """Good-Turing mass + jackknife over proposers for one track's pool."""
    n = len(props)
    sizes = np.bincount(lab)
    stats = E.chao1(sizes)
    prop_ids = sorted({p["proposer"] for p in props})
    spec_props = {}
    for p, l in zip(props, lab):
        spec_props.setdefault(int(l), set()).add(p["proposer"])
    multi = sum(1 for v in spec_props.values() if len(v) > 1)
    fams = {}
    for p, l in zip(props, lab):
        fams.setdefault(int(l), set()).add(p["family"])
    jack = []
    for drop in prop_ids:
        keep = [i for i, p in enumerate(props) if p["proposer"] != drop]
        if len(keep) < 2:
            continue
        s2 = np.bincount(lab[keep])
        s2 = s2[s2 > 0]
        jack.append(E.chao1(s2)["good_turing_missing_mass"])
    return {
        "N_proposals": int(n), "P": len(prop_ids), "proposers": prop_ids,
        "n_families": len({p["family"] for p in props}),
        "S_obs": stats["S_obs"], "f1": stats["f1"], "f2": stats["f2"],
        "good_turing_missing_mass": stats["good_turing_missing_mass"],
        "chao1_bias_corrected_NOT_QUOTED": stats["chao1_bias_corrected"],
        "cross_proposer_recapture": float(multi / max(1, stats["S_obs"])),
        "species_named_by_ge2_families": int(sum(1 for v in fams.values() if len(v) > 1)),
        "jackknife_LOPO_missing_mass": {
            "values": [round(v, 4) for v in jack],
            "min": float(min(jack)) if jack else None,
            "max": float(max(jack)) if jack else None,
            "mean": float(np.mean(jack)) if jack else None,
        },
        "tau": TAU,
    }


def select(props, lab, k):
    spec = {}
    for i, (p, l) in enumerate(zip(props, lab)):
        spec.setdefault(int(l), []).append(i)
    rows = []
    for l, idx in spec.items():
        proposers = {props[i]["proposer"] for i in idx}
        fams = {props[i]["family"] for i in idx}
        rep = sorted(idx, key=lambda i: _h(props[i]["pid"]))[0]
        rows.append({"species": l, "n_members": len(idx),
                     "n_proposers": len(proposers), "n_families": len(fams),
                     "rep": rep, "members": idx,
                     "sort_hash": _h(props[rep]["name"] + props[rep]["instruction"])})
    rows.sort(key=lambda r: (-r["n_proposers"], -r["n_members"], r["sort_hash"]))
    return rows[:k], rows


def _drop_directed(props, label):
    keep = [c for c in props if str(c.get("tier", "S")).upper() != "D"]
    n = len(props) - len(keep)
    if n:
        print(f"[two-tier] {label}: dropped {n} TIER-D (directed) proposals from the "
              f"Good-Turing estimator; {len(keep)} sealed remain", flush=True)
    return keep, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True,
                     choices=["mathse_bounty", "so_bounty", "so_accepted"])
    ap.add_argument("--round", default="1")
    ap.add_argument("--force", action="store_true",
                     help="rebuild a merged/scored round from scratch (destructive)")
    a = ap.parse_args()
    tag = f"{a.cell}_r{a.round}"

    # LANDMINE GUARD, ported verbatim from jokes_community/species.py: refuse to
    # clobber a merged or already-scored round unless --force is given.
    spf = HERE / f"{tag}_species.json"
    if spf.exists() and not a.force:
        prev = json.loads(spf.read_text())
        reasons = []
        if "b_merge" in prev:
            reasons.append("it carries a blind pairwise merge (b_merge)")
        if (HERE / f"{tag}_scores.npz").exists():
            reasons.append("the round is already scored")
        if (HERE / f"{tag}_routing_final.json").exists():
            reasons.append("the round is already routed/audited")
        if reasons:
            raise SystemExit(
                f"REFUSING to overwrite {spf.name}: " + "; ".join(reasons) + ".\n"
                "Re-running species.py would rebuild the tau-only selection and break the "
                "id<->criterion mapping that the audit and the scores depend on.\n"
                "Pass --force only if you intend to rebuild the round from scratch.")

    d = json.loads((HERE / f"{a.cell}_r{a.round}_proposals.json").read_text())
    props = _normalize(a.cell, a.round, d["proposals"])

    out = {"tag": tag, "cell": a.cell, "round": a.round, "tau": TAU,
           "selection_rule": "top-k species by (n_distinct_proposers, n_members, "
                             "stable sha256); representative = member with smallest "
                             "sha256(pid)",
           "k_A": K_A, "k_B": K_B,
           "source_proposals_file": f"{a.cell}_r{a.round}_proposals.json",
           "tracks": {}, "selected": []}
    for track, k in (("A", K_A), ("B", K_B)):
        sub = [p for p in props if p["track"] == track]
        if not sub:
            continue
        lab, _ = cluster(sub)
        sealed, n_dropped = _drop_directed(sub, f"{tag} track {track}")
        if n_dropped:
            lab_sealed, _ = cluster(sealed)
            gt = gt_block(sealed, lab_sealed)
            gt["tier"] = "S"
            gt["n_directed_excluded"] = n_dropped
        else:
            gt = gt_block(sub, lab)
            gt["tier"] = "S"
            gt["n_directed_excluded"] = 0
        top, allspec = select(sub, lab, k)
        out["tracks"][track] = {
            "good_turing": gt,
            "n_species": len(allspec),
            "species_table": [
                {"n_proposers": r["n_proposers"], "n_members": r["n_members"],
                 "n_families": r["n_families"], "rep_name": sub[r["rep"]]["name"],
                 "selected": r in top}
                for r in allspec],
        }
        for j, r in enumerate(top):
            p = sub[r["rep"]]
            rec = {"blind_id": f"{track}{j+1:02d}", "track": track,
                   "name": p["name"], "instruction": p["instruction"],
                   "rationale": p.get("rationale", ""), "pid": p["pid"],
                   "proposer": p["proposer"], "family": p["family"],
                   "n_proposers_naming": r["n_proposers"], "n_members": r["n_members"],
                   "member_names": sorted({sub[i]["name"] for i in r["members"]})}
            if track == "B":
                parents = sorted({sub[i].get("upstream_parent", "surface-only")
                                  for i in r["members"]})
                rec["upstream_parent"] = p.get("upstream_parent", "surface-only")
                rec["upstream_parent_all_members"] = parents
                rec["mixed_proposed"] = bool(p.get("mixed", False))
                rec["mixed_any_member"] = bool(any(sub[i].get("mixed") for i in r["members"]))
            out["selected"].append(rec)

    (HERE / f"{tag}_species.json").write_text(json.dumps(out, indent=1))
    for t, blk in out["tracks"].items():
        g = blk["good_turing"]
        print(f"[{tag}] track {t}: N={g['N_proposals']} P={g['P']} fam={g['n_families']} "
              f"S_obs={g['S_obs']} f1={g['f1']} f2={g['f2']} "
              f"M_hat={g['good_turing_missing_mass']:.3f} "
              f"recapture={g['cross_proposer_recapture']:.2f}")
    print(f"  selected {len(out['selected'])} criteria -> {tag}_species.json")


if __name__ == "__main__":
    main()
