#!/usr/bin/env python3
"""ROUND 0 for the NEW peer_verdict Layer-3 articulation-closure campaign.

Produces, in one pass, everything the frozen prereg requires before round 1 is
dispatched:

  * the OOF ALIGNMENT GATE (registry 2026-08-10) -- refuses to proceed otherwise;
  * READOUT TIERS declared in advance (below), so the governing statistic is not
    chosen after seeing a gain;
  * T on every population as the MEAN OVER DENSE SEEDS OF THE AUC (the same
    convention VA_nl uses) -- for this cell that mean degenerates to a SINGLE
    value (n_seeds=1, see cells.py's PEER_VERDICT_DENSE_SEEDS_ALL);
  * the round-0 bank state (V + A) fitted under the frozen closure spec:
    grouped-OOF inside FIT+MINE, refit-and-predict on MONITOR;
  * the closure-protocol round-0 residual on each tier, next to the Layer-1 /
    master-ledger numbers it is NOT comparable to (prereg AMENDMENT 1: different
    population, different protocol);
  * the eval-only / test-only split of the residual;
  * the swap baseline (C+, C-);
  * a leave-one-paper-out jackknife of the residual over held-out papers (group
    unit = ntitle);
  * the epsilon-RESOLVABILITY POWER CHECK: the paired closure-fitting-seed SD of
    VA_nl on MONITOR must be below epsilon=.005 for a round-1 gain of that size to
    be resolvable at all.

NO within-group (TIER 2 "within-X") readout is produced for this cell, UNLIKE
jokes_community (within-topic) / mathse_vote (within-question): this cell's group
column `ntitle` is (almost) one-to-one with rows (5,999 groups over 6,030 rows -- the
5 duplicate-ntitle pairs the registry already flags, nothing more), so there is no
sibling-item structure for a within-group AUC to be defined over. Recorded as a
genuine cell property, not an omission.

READOUT TIERS (declared BEFORE any round; the code asserts nothing about which one
"wins"):
  TIER 1, GOVERNING -- pooled AUC on MONITOR. The stopping rule reads this tier.
  TIER 2, DIAGNOSTIC -- eval-only vs test-only, and HONEST (= M u MONITOR). HONEST
    is VA-honest only where VA came from the OOF side; it is quoted as the
    same-rows level, not as a round-over-round statistic.

CPU only.  Usage: OMP_NUM_THREADS=6 python3 round0.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

import cells as C
import closure_core as L
from readout import swap_pair

HERE = Path(__file__).resolve().parent
EPSILON = 0.005

# The OLD (now-superseded) campaign's own round-0 state, at n_E=1244 (dense-held-out
# rows ONLY, not this campaign's n=6,030 FIT+MINE+MONITOR population) -- quoted for
# context, NEVER differenced against this campaign's own numbers (AMENDMENT 1).
MASTER_LEDGER_REFERENCE = {
    "source": "results/vat_fullgrid_peer_verdict.json:other_arms.round0 "
              "(+ top-level T for the terminal round4 arm)",
    "n_E": 1244,
    "T_E": 0.7769172687626114,
    "VA_nl_E_mean_round0_arm": 0.6539295710473214,
    "VA_nl_E_spread_round0_arm": 0.004866237063073653,
    "note": "computed on the dense-held-out rows ONLY (n=1,244), under the OLD "
            "campaign's OWN round-0 protocol (family=clean_once, n_features_VA_prescreen"
            "=171). This campaign's MONITOR/FIT+MINE population (n=6,030) and closure "
            "spec (closure_core.fit_block) are different objects; the two T/VA_nl values "
            "are context, never differenced against this campaign's Delta_beyond.",
}


def delta_per_seed(d, mask, va):
    y = d["y"][mask]
    per = [float(roc_auc_score(y, d["dense_seeds"][mask, j]))
           for j in range(d["dense_seeds"].shape[1])]
    t = float(np.mean(per))
    v = float(roc_auc_score(y, va[mask]))
    return t - v, t, v, per


def jackknife_papers(d, mask, va, max_report=25):
    y, g = d["y"], np.array([str(x) for x in d["groups"]])
    qs = sorted({q for q in g[mask]})
    rows = []
    for q in qs:
        m = mask & (g != q)
        if len(set(y[m].tolist())) < 2:
            continue
        dl, t, v, _ = delta_per_seed(d, m, va)
        rows.append({"dropped_paper": q, "n_remaining": int(m.sum()), "Delta": dl})
    dv = np.array([r["Delta"] for r in rows])
    n = len(dv)
    se = float(np.sqrt((n - 1) / n * ((dv - dv.mean()) ** 2).sum())) if n > 1 else None
    pooled = delta_per_seed(d, mask, va)[0]
    worst = max(rows, key=lambda r: abs(r["Delta"] - pooled))
    return {"pooled_Delta": pooled, "n_papers": n,
            "jackknife_mean_Delta": float(dv.mean()), "jackknife_SE": se,
            "jackknife_range": [float(dv.min()), float(dv.max())],
            "jackknife_pseudo_CI95": [float(dv.mean() - 1.96 * se),
                                      float(dv.mean() + 1.96 * se)] if se else None,
            "most_influential_paper": worst["dropped_paper"],
            "Delta_without_it": worst["Delta"],
            "extremes": sorted(rows, key=lambda r: r["Delta"])[:max_report]
            + sorted(rows, key=lambda r: -r["Delta"])[:max_report]}


def main():
    sk = C.sklearn_guard()
    d = C.load("peer_verdict")
    sp = json.loads((HERE / "peer_verdict_splits.json").read_text())
    split = np.array([r["split"] for r in sp["rows"]])
    monfull = np.array([r["in_monitor_full"] for r in sp["rows"]])
    fitm, monm = split == "fit_mine", split == "monitor"
    held = np.isin(d["dense_split"], ["eval", "test"])
    ev, te = d["dense_split"] == "eval", d["dense_split"] == "test"
    y, g = d["y"], d["groups"]

    out = {"cell": "peer_verdict", "sklearn": sk, "splits": sp["summary"],
           "alignment_gate": d["alignment_gate"],
           "readout_tiers": {
               "TIER1_GOVERNING": "pooled AUC on MONITOR (the tier the stopping rule "
                                  "reads)",
               "TIER2_DIAGNOSTIC": "eval-only / test-only / HONEST same-rows level",
               "no_within_group_tier": "group column (ntitle) is ~one-to-one with rows "
                                       "for this cell; no within-group readout is defined"},
           "layer1_reference": d["layer1"]["ledger"],
           "master_ledger_reference": MASTER_LEDGER_REFERENCE}

    # ------------------------------------------------------------------- T ----
    out["T"] = {"HONEST_eval_plus_test": C.T_by_seed(d, held),
                "MONITOR": C.T_by_seed(d, monm),
                "mining_slice_M": C.T_by_seed(d, fitm & held),
                "eval_only": C.T_by_seed(d, ev), "test_only": C.T_by_seed(d, te),
                "convention": "T = mean over dense seeds of AUC (mirrors VA_nl's "
                              "mean-over-seeds convention). For this cell n_seeds=1 "
                              "(dense_seed_ids=['best_model']), so T IS the seed "
                              "ensemble here -- the two conventions coincide by "
                              "construction, recorded rather than silently assumed.",
                "selection_note": "no eval-side model selection happened for this "
                                  "single checkpoint (unlike the 3-seed cells' "
                                  "select-on-eval convention); eval/test are simply "
                                  "the dense arm's own held-out halves."}

    # -------------------------------------------------- bank state 0 ----------
    r0 = L.fit_block([d["V"], d["A"]], fitm, monm, y, g)
    va0 = np.full(len(y), np.nan)
    va0[fitm] = r0["oof_nl_fitmine"]
    va0[monm] = r0["nl_mon"]
    lin0 = np.full(len(y), np.nan)
    lin0[fitm] = r0["oof_lin_fitmine"]
    lin0[monm] = r0["lin_mon"]

    va_nl_monitor_per_seed = [L.auc(y[monm], p) for p in r0["nl_mon_seeds"]]
    out["state0_bank"] = {
        "n_features": r0["n_features"],
        "n_features_V_raw": int(d["V"].shape[1]), "n_features_A_raw": int(d["A"].shape[1]),
        "A_na_rate": float(np.isnan(d["A"]).mean()),
        "VA_lin_MONITOR": L.auc(y[monm], r0["lin_mon"]),
        "VA_nl_MONITOR": L.auc(y[monm], r0["nl_mon"]),
        "VA_nl_MONITOR_per_seed": va_nl_monitor_per_seed,
        "VA_nl_OOF_fitmine": L.auc(y[fitm], r0["oof_nl_fitmine"]),
        "VA_lin_OOF_fitmine": L.auc(y[fitm], r0["oof_lin_fitmine"]),
        "grid_picks": r0["picks"],
        "impute_note": "closure_core.clean_fit median-imputes with the same convention "
                       "layer1_stack.py's clean_cols does; no const-0.5 / median-impute "
                       "fork is run for this cell.",
    }
    out["state0_bank"]["VA_nl_MONITOR_seed_spread"] = float(
        max(va_nl_monitor_per_seed) - min(va_nl_monitor_per_seed))

    # ------------------------------------------- epsilon-resolvability POWER CHECK --
    va_nl_sd = float(np.std(va_nl_monitor_per_seed, ddof=1))
    out["epsilon_resolvability_power_check"] = {
        "quantity": "paired closure-fitting-seed SD of VA_nl on MONITOR "
                    "(closure_core.SEEDS = (0,1,2), the grouped-OOF GBM refit seeds, "
                    "NOT the dense model's seed)",
        "VA_nl_MONITOR_per_seed": va_nl_monitor_per_seed,
        "paired_seed_SD": va_nl_sd,
        "epsilon": EPSILON,
        "PASS": bool(va_nl_sd < EPSILON),
        "interpretation": "if this SD were >= epsilon, a round-1 gain smaller than "
                          "epsilon could not be told apart from closure-fitting-seed "
                          "noise alone, before any proposer noise is even considered; "
                          "round 1 should not be dispatched until this passes.",
    }

    # ------------------------------------------------------------- Deltas -----
    out["round0_delta_TIER1_pooled"] = {}
    for name, m in (("MONITOR", monm), ("HONEST", held), ("mining_slice_M", fitm & held),
                    ("eval_only", ev), ("test_only", te)):
        dl, t, v, per = delta_per_seed(d, m, va0)
        out["round0_delta_TIER1_pooled"][name] = {
            "n": int(m.sum()), "n_groups": int(len({str(x) for x in g[m]})),
            "T": t, "T_per_seed": per, "VA_nl": v, "Delta_beyond": dl}

    out["round0_delta_bootstrap_MONITOR"] = L.group_boot_ci(
        y[monm], d["dense"][monm], va0[monm], np.array([str(x) for x in g[monm]]))
    out["round0_delta_bootstrap_note"] = (
        "paper-cluster paired bootstrap of AUC(dense) - AUC(VA_nl) on MONITOR; read for "
        "WIDTH. With one dense checkpoint on disk, 'dense' IS the sole seed's prediction.")

    out["jackknife_MONITOR"] = jackknife_papers(d, monm, va0)

    # ------------------------------------------------------------ swap --------
    out["swap_baseline_MONITOR"] = swap_pair(y[monm], d["dense"][monm], va0[monm])
    out["swap_baseline_HONEST"] = swap_pair(y[held], d["dense"][held], va0[held])

    np.savez_compressed(HERE / "peer_verdict_r0_preds.npz",
                        va_nl=va0, va_lin=lin0, dense=d["dense"],
                        dense_seeds=d["dense_seeds"], y=y,
                        groups=np.array([str(x) for x in g], dtype=object),
                        split=split, held=held, monitor_full=monfull)
    (HERE / "peer_verdict_r0_context.json").write_text(json.dumps(out, indent=1, default=float))
    slim = {k: v for k, v in out.items() if k != "jackknife_MONITOR"}
    slim["jackknife_MONITOR"] = {k: v for k, v in out["jackknife_MONITOR"].items()
                                 if k != "extremes"}
    print(json.dumps(slim, indent=1, default=float))


if __name__ == "__main__":
    main()
