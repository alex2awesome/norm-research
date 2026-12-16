#!/usr/bin/env python3
"""FIT+MINE / MONITOR splits + population export for the NEW peer_verdict cell.

FROZEN prereg (notes/2026-08-05__layer3-closure-prereg.md, FREEZE DECLARATION): MONITOR
must be defined INSIDE the dense-held-out rows. Operationalised exactly as
mathse_vote/build_splits.py and press_verdict/build_splits.py did:

    MONITOR   = dense-held-out PAPERS (group = ntitle) whose hash unit >= .50
    M         = the other half of the dense-held-out papers (the mining slice)
    FIT+MINE  = M plus every dense-train paper
    HONEST    = every dense-held-out row = M union MONITOR

SALT, recorded here and not silent. The dense arm's own train/eval/test split (baked
into verdict.jsonl's own `split` column) is a stable hash over the SAME key (ntitle). An
unsalted second cut on the same key is not guaranteed independent of the first, so this
build hashes `sha256("peer-verdict-closure|" + ntitle)`; `salt_collision_check` reports
what the unsalted cut would have produced, so the choice is measured.

DUPLICATE ntitle KEYS. The registry (2026-08-11 lines ~2089/3158) already flags 5
duplicate ntitle keys inside this cell's E rows -- joins here are always POSITIONAL
(never a dict keyed by ntitle), exactly as `cells._load_peer_verdict` and
`fetch_dense.py` do. `build_splits.py` inherits that discipline: `groups` are only ever
used for GroupKFold / hashing, never as a lookup key back into a different file.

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
SALT = "peer-verdict-closure|"
THRESH = 0.50            # inside the dense-held-out papers
THRESH_FULL = 0.80       # MONITOR_FULL over all papers (VA-honest only)


def hash_unit(key: str, salt: str = "") -> float:
    return int(hashlib.sha256((salt + str(key)).encode("utf-8")).hexdigest(), 16) / float(1 << 256)


def build(cell="peer_verdict"):
    d = C.load(cell)
    ids, groups, y = np.array(d["ids"], dtype=object), d["groups"], d["y"]
    dsplit = d["dense_split"]
    heldout = np.isin(dsplit, ["eval", "test"])

    g2s = {}
    for g, s in zip(groups, dsplit):
        g2s.setdefault(g, set()).add(s)
    n_mixed = sum(1 for v in g2s.values() if len(v) > 1)
    assert n_mixed == 0, f"{cell}: {n_mixed} papers straddle two dense splits"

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
        "rule": f"sha256(SALT + ntitle)/2**256 >= {THRESH} WITHIN the dense-held-out "
                "papers -> MONITOR; the rest of the held-out papers are the mining "
                "slice M; FIT+MINE = M + all dense-train papers",
        "counts": {s: int((split == s).sum()) for s in ("fit_mine", "monitor")},
        "pos_rate_by_split": {s: float(y[split == s].mean()) for s in ("fit_mine", "monitor")},
        "dense_split_counts": {s: int((dsplit == s).sum()) for s in ("train", "eval", "test")},
        "dense_heldout_n": int(heldout.sum()),
        "dense_heldout_n_groups": len(held_groups),
        "mining_slice_n": int(mining.sum()),
        "monitor_n": int((split == "monitor").sum()),
        "n_pos_monitor": int(y[split == "monitor"].sum()),
        "n_groups_monitor": int(len({str(g) for g in groups[split == "monitor"]})),
        "n_groups_mining": int(len({str(g) for g in groups[mining]})),
        "n_groups_fit_mine": int(len({str(g) for g in groups[split == "fit_mine"]})),
        "group_overlap_fitmine_monitor": int(len(
            {str(g) for g in groups[split == "fit_mine"]}
            & {str(g) for g in groups[split == "monitor"]})),
        "monitor_eval_test_mix": {
            s: int(((split == "monitor") & (dsplit == s)).sum()) for s in ("eval", "test")},
        "mining_eval_test_mix": {
            s: int((mining & (dsplit == s)).sum()) for s in ("eval", "test")},
        "monitor_full_n": int(mon_full.sum()),
        "monitor_full_n_groups": int(len({str(g) for g in groups[mon_full]})),
        "monitor_full_pos_rate": float(y[mon_full].mean()),
        "monitor_full_note": "VA-honest only; T is NOT honest on the dense-train part; "
                             "no Delta is ever read on it",
        "duplicate_ntitle_note": "this cell has 5 duplicate ntitle keys among its E "
                                 "rows (registry 2026-08-11); groups/hash_unit are keyed "
                                 "on the STRING but every join in this campaign is "
                                 "positional, so duplicates cannot silently misalign a "
                                 "row -- they only mean GroupKFold treats two distinct "
                                 "papers that happen to normalise to the same title as "
                                 "one group, which is the conservative direction.",
        "salt_collision_check": {
            "held_out_papers": len(held_groups),
            "would_be_MONITOR_unsalted": unsalted_mon_groups,
            "actual_MONITOR_salted": int(len({str(g) for g in groups[split == "monitor"]})),
            "unsalted_hash_range_over_heldout": [
                float(hv_unsalted[heldout].min()), float(hv_unsalted[heldout].max())],
            "note": "if the unsalted count were 0 or all, the dense arm's split salt "
                    "collides with the plain one and an unsalted cut would be degenerate",
        },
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
                  "year": d["years"], "venue": d["venue"],
                  }).to_csv(HERE / f"{cell}_population.csv", index=False)
    return summary


if __name__ == "__main__":
    s = build()
    print(json.dumps(s, indent=1))
