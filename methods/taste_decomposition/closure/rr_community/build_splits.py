#!/usr/bin/env python3
"""FIT+MINE / MONITOR splits + population export for the RoyalRoad community cell.

FROZEN prereg (notes/2026-08-05__layer3-closure-prereg.md, FREEZE DECLARATION): MONITOR
must be defined INSIDE the dense-held-out rows. Operationalised exactly as
jokes_community/build_splits.py and press_verdict/build_splits.py did:

    MONITOR   = dense-held-out STRATA whose hash unit >= .50
    M         = the other half of the dense-held-out strata (the mining slice)
    FIT+MINE  = M plus every dense-train stratum
    HONEST    = every dense-held-out row = M union MONITOR

SALT, recorded here and not silent. `sha256("rr-community-closure|" + stratum)`;
`salt_collision_check` reports what the unsalted cut would have produced, so the choice
is measured.

STRUCTURAL LANDMINE, recorded because it is the single biggest deviation from the
jokes_community template. jokes_community's build_splits.py hard-ASSERTS that no group
(topic) straddles two dense splits, because that cell's dense arm was itself split by
topic. THIS CELL'S DENSE ARM IS SPLIT ROW-LEVEL (sha256("rr_community::"+fiction_id),
per dense_standard_rr_community/manifest.json: "group": "fiction_id (singleton)"), NOT
stratum-grouped. Verified count (2026-09-22): of 149 strata, **137 have rows on BOTH
sides** of the dense train/held-out boundary (0 held-out-only, 12 train-only). The
jokes_community assertion is therefore FALSE on this cell by construction of a decision
made before this closure adapter existed (the dense arm's own split rule), not a bug in
this file, and it is relaxed here to a REPORTED diagnostic
(`straddling_strata_train_and_heldout`) rather than a hard assert.

CONSEQUENCE FOR THE MONITOR GUARANTEE, stated plainly. jokes_community's build_splits.py
docstring claims its cut "is the only cut under which MONITOR shares no grouping unit
with the rows the bank is fitted on." That guarantee DOES NOT HOLD here: because almost
every stratum has train-split rows, and FIT+MINE = M + all dense-train rows, a stratum
assigned to MONITOR will, in the overwhelming majority of cases, ALSO have some of its
OTHER rows sitting inside FIT+MINE (via the dense-train pool) -- see
`group_overlap_fitmine_monitor` in the summary below, expected to be large. The
grouped-OOF V+A bank fit therefore only guarantees no ROW is scored on rows it was
fitted on; it does NOT guarantee MONITOR's strata are unseen BY THE BANK FIT, the way
jokes_community's topics were. This is a genuine, cell-specific power/validity caveat
that must travel with every Delta_beyond this campaign reports; it does not by itself
block round 1 (the campaign's own stopping/dispatch rule is the epsilon-resolvability
check run separately), but it should never be silently dropped from a table footnote.

GRANULARITY, recorded because it runs the OPPOSITE direction from jokes_community's
caveat. jokes_community had only ~6 MONITOR topics (coarse group bootstrap). This cell
has 149 strata total and 149 - 12 = 137 strata carry at least one held-out row, so
MONITOR draws from roughly half of ~137 candidate strata (~65-70) -- an order of
magnitude finer than jokes_community's ~6, so the group-cluster bootstrap band here is
much less coarse. The item-level bootstrap is still reported alongside it for parity.

NO seeded shuffle anywhere (standing rule: stable-hash splits only).

CPU only. Usage: python3 build_splits.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import cells as C

HERE = Path(__file__).resolve().parent
SALT = "rr-community-closure|"
THRESH = 0.50            # inside the dense-held-out strata
THRESH_FULL = 0.80       # MONITOR_FULL over all strata (VA-honest only)


def hash_unit(key: str, salt: str = "") -> float:
    return int(hashlib.sha256((salt + str(key)).encode("utf-8")).hexdigest(), 16) / float(1 << 256)


def build(cell="rr_community"):
    d = C.load(cell)
    ids, groups, y = np.array(d["ids"], dtype=object), d["groups"], d["y"]
    dsplit = d["dense_split"]
    heldout = np.isin(dsplit, ["eval", "test"])

    g2s = {}
    for g, s in zip(groups, dsplit):
        g2s.setdefault(g, set()).add(s)
    n_mixed = sum(1 for v in g2s.values() if len(v) > 1)
    n_train_only = sum(1 for v in g2s.values() if v == {"train"})
    n_held_only = sum(1 for v in g2s.values()
                       if v <= {"eval", "test"} and "train" not in v)
    # RELAXED from jokes_community's hard assert (see module docstring): this cell's
    # dense split is row-level, not stratum-grouped, so straddling is EXPECTED, not an
    # error. Reported, never silently dropped.
    straddle_report = {
        "n_strata_total": int(len(g2s)),
        "n_strata_straddling_train_and_heldout": int(n_mixed),
        "n_strata_train_only": int(n_train_only),
        "n_strata_heldout_only": int(n_held_only),
        "dense_split_is_group_aligned": bool(n_mixed == 0),
        "note": "jokes_community asserts n_mixed==0 (topic-grouped dense split); this "
                "cell's dense split is row-level (fiction_id singleton per the dense "
                "manifest), so straddling is expected. See build_splits.py docstring "
                "for what this costs the MONITOR group-independence guarantee.",
    }

    hv = np.array([hash_unit(g, SALT) for g in groups])
    hv_unsalted = np.array([hash_unit(g) for g in groups])

    is_mon = hv >= THRESH
    split = np.where(heldout & is_mon, "monitor", "fit_mine").astype(object)
    mining = (split == "fit_mine") & heldout
    mon_full = hv >= THRESH_FULL

    held_groups = sorted({str(g) for g in groups[heldout]})
    unsalted_mon_groups = sum(1 for g in held_groups if hash_unit(g) >= THRESH)

    summary = {
        "cell": cell,
        "sklearn": C.sklearn_guard(),
        "population_n": int(len(y)),
        "n_groups": int(len({str(g) for g in groups})),
        "group_column": d["meta"]["group_column"],
        "pos_rate": float(y.mean()),
        "salt": SALT,
        "rule": f"sha256(SALT + stratum)/2**256 >= {THRESH} WITHIN the dense-held-out "
                "strata -> MONITOR; the rest of the held-out strata are the mining "
                "slice M; FIT+MINE = M + all dense-train strata",
        "counts": {s: int((split == s).sum()) for s in ("fit_mine", "monitor")},
        "pos_rate_by_split": {s: float(y[split == s].mean()) for s in ("fit_mine", "monitor")},
        "dense_split_counts": {s: int((dsplit == s).sum()) for s in ("train", "eval", "test")},
        "dense_heldout_n": int(heldout.sum()),
        "dense_heldout_n_groups": len(held_groups),
        "mining_slice_n": int(mining.sum()),
        "monitor_n": int((split == "monitor").sum()),
        "n_pos_monitor": int(y[split == "monitor"].sum()),
        "n_groups_monitor": int(len({str(g) for g in groups[split == "monitor"]})),
        "monitor_strata": sorted({str(g) for g in groups[split == "monitor"]}),
        "n_groups_mining": int(len({str(g) for g in groups[mining]})),
        "mining_strata": sorted({str(g) for g in groups[mining]}),
        "n_groups_fit_mine": int(len({str(g) for g in groups[split == "fit_mine"]})),
        "group_overlap_fitmine_monitor": int(len(
            {str(g) for g in groups[split == "fit_mine"]}
            & {str(g) for g in groups[split == "monitor"]})),
        "group_overlap_note": "EXPECTED TO BE LARGE on this cell (see docstring): a "
                              "MONITOR stratum's other rows very often sit in FIT+MINE "
                              "via the dense-train pool, because the dense arm's own "
                              "split is row-level, not stratum-grouped. This is a "
                              "validity caveat, not a bug -- it must travel with "
                              "Delta_beyond wherever this cell is quoted.",
        "monitor_eval_test_mix": {
            s: int(((split == "monitor") & (dsplit == s)).sum()) for s in ("eval", "test")},
        "mining_eval_test_mix": {
            s: int((mining & (dsplit == s)).sum()) for s in ("eval", "test")},
        "monitor_full_n": int(mon_full.sum()),
        "monitor_full_n_groups": int(len({str(g) for g in groups[mon_full]})),
        "monitor_full_pos_rate": float(y[mon_full].mean()),
        "monitor_full_note": "VA-honest only; T is NOT honest on the dense-train part; "
                             "no Delta is ever read on it",
        "salt_collision_check": {
            "held_out_strata": len(held_groups),
            "would_be_MONITOR_unsalted": unsalted_mon_groups,
            "actual_MONITOR_salted": int(len({str(g) for g in groups[split == "monitor"]})),
            "unsalted_hash_range_over_heldout": [
                float(hv_unsalted[heldout].min()), float(hv_unsalted[heldout].max())],
            "note": "if the unsalted count were 0 or all, the dense arm's split salt "
                    "collides with the plain one and an unsalted cut would be degenerate",
        },
        "straddling_strata_train_and_heldout": straddle_report,
        "granularity_note": "OPPOSITE of jokes_community's caveat: 149 strata total, "
                            "137 carry >=1 held-out row, so MONITOR draws from roughly "
                            "half of ~137 candidate strata (an order of magnitude finer "
                            "than jokes_community's ~6 MONITOR topics). The item-level "
                            "bootstrap is still reported beside the group band for "
                            "parity across cells; the group band remains the quoted one.",
        "dense_finite_on_heldout": bool(np.isfinite(d["dense"][heldout]).all()),
        "dense_seeds_present": list(d["dense_seed_ids"]),
        "alignment_gate": d["alignment_gate"]["GATE_PASS"],
    }

    recs = [{"i": int(i), "id": str(ids[i]), "group": str(groups[i]),
             "split": str(split[i]), "dense_split": str(dsplit[i]),
             "in_mining_slice": bool(mining[i]),
             "in_monitor_full": bool(mon_full[i])} for i in range(len(y))]
    (HERE / f"{cell}_splits.json").write_text(json.dumps({"summary": summary, "rows": recs}))

    pd.DataFrame({"i": np.arange(len(y)), "id": ids, "text": d["texts"],
                  "judgement": y, "group": groups, "split": split,
                  "dense_split": dsplit,
                  "genre": d["genre"], "created_utc": d["created_utc"],
                  }).to_csv(HERE / f"{cell}_population.csv", index=False)
    return summary


if __name__ == "__main__":
    s = build()
    print(json.dumps(s, indent=1))
