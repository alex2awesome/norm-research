#!/usr/bin/env python3
"""Collate nuisance_probes_<cell>.json into one results JSON + markdown tables for
notes/2026-09-11__nuisance_probes.md.  Also carries the on-disk LEACE-pilot MLP
readouts (debias/leace/results/) so the note has every nonlinear-residue number in
one place.  CPU only; reads only."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TD = HERE.parent
OUT = TD / "results" / "nuisance_probes_2026-09-11"
LEACE = TD / "debias" / "leace" / "results"

ORDER = ["cw_community", "nc_responded", "peer_revealed", "press_verdict", "jokes_community",
         "mathse_accepted_verdict", "mathse_vote_score", "nc_outcome", "nc_agree",
         "peer_verdict", "hashtagwars_verdict", "peer_curation", "cap_finalist"]
LABEL = {"cw_community": "Creative writing (crowd)", "nc_responded": "N&C responded",
         "peer_revealed": "Peer review (citation)", "press_verdict": "Press releases (pickup)",
         "jokes_community": "Jokes (crowd)", "mathse_accepted_verdict": "Math SE (accepted)",
         "mathse_vote_score": "Math SE (vote)", "nc_outcome": "N&C outcome",
         "nc_agree": "N&C agreement", "peer_verdict": "Peer review (accept/reject)",
         "hashtagwars_verdict": "Hashtag wars (verdict)", "peer_curation": "Peer review (curation)",
         "cap_finalist": "Caption contest (finalist)"}


def f(x, d=3):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def survives(after, linear_after, null_p95, task):
    """One rule for every cell: the nonlinear probe must beat its permutation null,
    the linear probe, AND a floor (R2 0 / AUC .5), each by a margin (.01 R2 / .02 AUC)."""
    m = 0.02 if task == "cls" else 0.01
    floor = 0.5 if task == "cls" else 0.0
    return bool(np.isfinite(after) and after > null_p95 + m and after > linear_after + m
                and after > floor + m)


def restamp(d):
    """Recompute survival flags in place with the uniform rule (early cells were written
    before the floor condition was added)."""
    for v in d["direction_A_per_variable"]:
        if "skipped" in v:
            continue
        v["nonlinear_route_survives"] = {
            k: survives(v["after"][k], v["after"]["linear"], v["null_after"][k]["p95"], v["task"])
            for k in ("mlp", "gbt", "knn")}
        v["any_nonlinear_survives"] = any(v["nonlinear_route_survives"].values())
    B = d["direction_B_joint_block"]
    B["nonlinear_route_survives"] = {
        k: survives(B["after"][k], B["after"]["linear"], B["null_after"][k]["p95"], "reg")
        for k in ("mlp", "gbt", "knn")}
    B["any_nonlinear_survives"] = any(B["nonlinear_route_survives"].values())
    ok = [v for v in d["direction_A_per_variable"] if "skipped" not in v]
    S = d["direction_A_per_variable_summary"]
    S["n_any_nonlinear_survives"] = int(sum(v["any_nonlinear_survives"] for v in ok))
    S["by_probe_n_survives"] = {k: int(sum(v["nonlinear_route_survives"][k] for v in ok))
                               for k in ("mlp", "gbt", "knn")}
    return d


def main():
    cells = {}
    for c in ORDER:
        p = OUT / f"nuisance_probes_{c}.json"
        if p.exists():
            cells[c] = restamp(json.loads(p.read_text()))
    missing = [c for c in ORDER if c not in cells]

    # ---------------------------------------------------------------- table 1
    # joint-block (direction B) + consequence, one row per cell
    t1 = ["| Task | n_E | K | groups | Dense AUC | R2(dense~N) OOF lin / GBT | "
          "R2(r_lin~N) lin / MLP / GBT / kNN | corr(r_lin, pred) lin / MLP / GBT / kNN | "
          "null |corr| p95 (GBT) | nonlinear route above null? |",
          "|---|---:|---:|---:|---:|---|---|---|---|---|"]
    t1b = ["| Task | Residual AUC lin (all K) | dense−GBT(N) [Δ vs lin, CI95] | dense−MLP(N) [Δ, CI95] | "
           "dense−kNN(N) [Δ] | r_lin−GBT(N→r_lin) [Δ, CI95] | r_lin−MLP(N→r_lin) [Δ] |",
           "|---|---:|---|---|---|---|---|"]
    rows = []

    def dci(v):
        b = v["delta_vs_linear_residual"]
        return f"{f(v['auc'])} [{b['estimate']:+.3f}, {b['ci95'][0]:+.3f}..{b['ci95'][1]:+.3f}]"

    def d_(v):
        return f"{f(v['auc'])} [{v['delta_vs_linear_residual']['estimate']:+.3f}]"

    for c, d in cells.items():
        B = d["direction_B_joint_block"]
        C = d["consequence_nonlinear_residualisation"]
        V = C["variants"]
        surv = [k for k, s in B["nonlinear_route_survives"].items() if s]
        bc, ac = B.get("before_corr", {}), B.get("after_corr", {})
        nc = B.get("null_after_corr", {}).get("gbt", {})
        t1.append(
            f"| {LABEL[c]} | {d['n_E']} | {d['K']} | {d['n_groups']} | {f(C['dense_auc'])} | "
            f"{f(B['before']['linear'])} / {f(B['before']['gbt'])} | "
            f"{f(B['after']['linear'])} / {f(B['after']['mlp'])} / {f(B['after']['gbt'])} / {f(B['after']['knn'])} | "
            f"{f(ac.get('linear'))} / {f(ac.get('mlp'))} / {f(ac.get('gbt'))} / {f(ac.get('knn'))} | "
            f"{f(nc.get('abs_p95'))} | {('yes: ' + ','.join(surv)) if surv else 'no'} |")
        t1b.append(
            f"| {LABEL[c]} | {f(C['residual_auc_linear_allK'])} | {dci(V['dense_minus_gbt(N)'])} | "
            f"{dci(V['dense_minus_mlp(N)'])} | {d_(V['dense_minus_knn(N)'])} | "
            f"{dci(V['r_lin_minus_gbt(N->r_lin)'])} | {d_(V['r_lin_minus_mlp(N->r_lin)'])} |")
        rows.append({
            "cell": c, "label": LABEL[c], "n_E": d["n_E"], "K": d["K"],
            "dense_auc": C["dense_auc"], "residual_auc_linear_allK": C["residual_auc_linear_allK"],
            "archived_full_K_point": d["reproduction"]["archived_full_K_point"],
            "reproduction_abs_gap": d["reproduction"]["abs_gap"],
            "R2_dense_from_N": B["before"], "R2_rlin_from_N": B["after"],
            "R2_rlin_null_p95": {k: v["p95"] for k, v in B["null_after"].items()},
            "joint_nonlinear_route_survives": B["nonlinear_route_survives"],
            "residual_auc_nonlinear": {k: v["auc"] for k, v in C["variants"].items()},
            "delta_vs_linear_residual": {k: v["delta_vs_linear_residual"] for k, v in C["variants"].items()},
            "per_variable_summary": d["direction_A_per_variable_summary"],
        })

    # ---------------------------------------------------------------- table 1c (placebo)
    t1c = ["| Task | Dense AUC | Residual AUC lin (archived) | drop lin | PLACEBO lin residual AUC (mean±sd) | placebo drop | "
           "share of drop matched by placebo | var(r)/var(dense) real / placebo | OOF R2 dense~N lin / GBT | "
           "2-stage GBT real vs placebo | 2-stage MLP real vs placebo |",
           "|---|---:|---:|---:|---|---:|---:|---|---|---|---|"]
    placebo = {}
    for c in cells:
        p = OUT / f"placebo_residual_{c}.json"
        if not p.exists():
            continue
        q = json.loads(p.read_text())
        placebo[c] = q
        ts = q.get("two_stage", {})
        t1c.append(
            f"| {LABEL[c]} | {f(q['dense_auc'])} | {f(q['residual_auc_linear_allK'])} | {q['drop_linear']:+.3f} | "
            f"{f(q['placebo_linear']['auc_mean'])} ± {f(q['placebo_linear']['auc_sd'])} | "
            f"{q['placebo_linear']['drop_mean']:+.3f} | "
            f"{f(q['share_of_linear_drop_matched_by_placebo'], 2)} | "
            f"{f(q['var_ratio']['real_linear'], 2)} / {f(q['var_ratio']['placebo_linear_mean'], 2)} | "
            f"{f(q['oof_R2_dense_on_N']['linear'])} / {f(q['oof_R2_dense_on_N']['gbt'])} | "
            f"{f(ts.get('auc_rlin_minus_gbt'))} vs {f(ts.get('placebo_gbt', {}).get('auc_mean'))} | "
            f"{f(ts.get('auc_rlin_minus_mlp'))} vs {f(ts.get('placebo_mlp', {}).get('auc_mean'))} |")

    # ---------------------------------------------------------------- table 2
    # per-variable (direction A) summary, one row per cell
    t2 = ["| Task | vars probed (R2 / AUC) | BEFORE: median lin / GBT | AFTER lin: median (max) | "
          "AFTER MLP: median (max) | AFTER GBT: median (max) | AFTER kNN: median (max) | "
          "null p95 GBT / MLP (median) | vars with surviving nonlinear route (MLP/GBT/kNN) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for c, d in cells.items():
        S = d["direction_A_per_variable_summary"]
        for task in ("reg", "cls"):
            if task not in S:
                continue
            s = S[task]
            sv = {k: 0 for k in ("mlp", "gbt", "knn")}
            n_any = 0
            for v in d["direction_A_per_variable"]:
                if "skipped" in v or v["task"] != task:
                    continue
                n_any += v["any_nonlinear_survives"]
                for k in sv:
                    sv[k] += v["nonlinear_route_survives"][k]
            t2.append(
                f"| {LABEL[c]} [{'R2' if task == 'reg' else 'AUC'}] | {s['n']} | "
                f"{f(s['before_linear_median'])} / {f(s['before_gbt_median'])} | "
                f"{f(s['after_linear_median'])} ({f(s['after_linear_max'])}) | "
                f"{f(s['after_mlp_median'])} ({f(s['after_mlp_max'])}) | "
                f"{f(s['after_gbt_median'])} ({f(s['after_gbt_max'])}) | "
                f"{f(s['after_knn_median'])} ({f(s['after_knn_max'])}) | "
                f"{f(s['null_gbt_p95_median'])} / {f(s['null_mlp_p95_median'])} | "
                f"{n_any}/{s['n']} ({sv['mlp']}/{sv['gbt']}/{sv['knn']}) |")

    # ---------------------------------------------------------------- table 3
    # the strongest surviving per-variable routes across cells
    t3 = ["| Task | nuisance variable | metric | before lin / GBT | after lin | after MLP / GBT / kNN | null p95 GBT / MLP |",
          "|---|---|---|---|---|---|---|"]
    top = []
    for c, d in cells.items():
        for v in d["direction_A_per_variable"]:
            if "skipped" in v or not v["any_nonlinear_survives"]:
                continue
            best = max(v["after"][k] for k in ("mlp", "gbt", "knn"))
            top.append((best - v["after"]["linear"], c, v))
    top.sort(key=lambda x: -x[0])
    for gain, c, v in top[:25]:
        t3.append(f"| {LABEL[c]} | {v['name'][:60]} | {v['metric']} | "
                  f"{f(v['before']['linear'])} / {f(v['before']['gbt'])} | {f(v['after']['linear'])} | "
                  f"{f(v['after']['mlp'])} / {f(v['after']['gbt'])} / {f(v['after']['knn'])} | "
                  f"{f(v['null_after']['gbt']['p95'])} / {f(v['null_after']['mlp']['p95'])} |")

    # ---------------------------------------------------------------- LEACE on-disk
    leace = {}
    bp = LEACE / "battery_leace.json"
    ap_ = LEACE / "addon_charlen_mlp.json"
    if bp.exists():
        b = json.loads(bp.read_text())
        g = b["gates"]
        leace["V2_plant_B01"] = {
            "linear_before": g["V1"]["linear_probe_plant_raw_h"],
            "mlp_before": g["V1"]["mlp_probe_plant_raw_h"]["auc_eval_mean"],
            "linear_after": g["V2"]["a_linear_probe_after"]["auc"],
            "mlp_after": g["V2"]["b_mlp_probe_after"]["probe"]["auc_eval_mean"],
            "proj_rank": g["V2"]["eraser_diag"]["proj_rank"]}
        leace["V3a_realtok_R06_standard26"] = {
            "linear_before": g["V3a"]["probe_realtok_linear_raw_vs_after"][0],
            "linear_after": g["V3a"]["probe_realtok_linear_raw_vs_after"][1],
            "mlp_before": g["V3a"]["probe_realtok_mlp_raw_vs_after"][0],
            "mlp_after": g["V3a"]["probe_realtok_mlp_raw_vs_after"][1],
            "charlen_linear_after": g["V3a"]["probe_charlen_linear_after (must be dead)"],
            "proj_rank": g["V3a"]["eraser_diag"]["proj_rank"]}
        leace["V3b_docket_year_R08"] = {
            "linear_before": g["V3b"]["probe_docket_year_linear_raw_vs_after"][0],
            "linear_after": g["V3b"]["probe_docket_year_linear_raw_vs_after"][1],
            "mlp_after": None, "proj_rank": g["V3b"]["eraser_diag"]["proj_rank"]}
        leace["V4_charlen_B00_length"] = {
            "linear_before": g["V4"]["probe_charlen_linear_raw_vs_after"][0],
            "linear_after": g["V4"]["probe_charlen_linear_raw_vs_after"][1],
            "proj_rank": g["V4"]["eraser_diag"]["proj_rank"]}
    if ap_.exists():
        a = json.loads(ap_.read_text())
        leace["V4_charlen_B00_length"].update({
            "mlp_before": a["mlp_raw"]["auc_eval_mean"], "mlp_after": a["mlp_after"]["auc_eval_mean"],
            "continuousZ_linear_after": a["continuous_Z_secondary"]["linear_after"],
            "continuousZ_mlp_after": a["continuous_Z_secondary"]["mlp_after"]["auc_eval_mean"]})
    t4 = ["| LEACE cell (N&C debias pilot, 4096-d pooled h) | eraser (rank) | nuisance probed | linear before → after | MLP before → after |",
          "|---|---|---|---|---|"]
    if leace:
        L = leace
        t4.append(f"| B01 planted-vanilla | plant indicator (r={L['V2_plant_B01']['proj_rank']}) | plant token | "
                  f"{f(L['V2_plant_B01']['linear_before'])} → {f(L['V2_plant_B01']['linear_after'])} | "
                  f"{f(L['V2_plant_B01']['mlp_before'])} → {f(L['V2_plant_B01']['mlp_after'])} |")
        v = L["V3a_realtok_R06_standard26"]
        t4.append(f"| R06 realtok-vanilla | standard-26 one-hot (r={v['proj_rank']}) | realtok token (unnamed, must survive) | "
                  f"{f(v['linear_before'])} → {f(v['linear_after'])} | {f(v['mlp_before'])} → {f(v['mlp_after'])} |")
        t4.append(f"| R06 realtok-vanilla | standard-26 one-hot (r={v['proj_rank']}) | char_len (median split) | "
                  f"— → {f(v['charlen_linear_after'])} | not run |")
        v = L["V3b_docket_year_R08"]
        t4.append(f"| R08 v3b year-balanced | date one-hot (r={v['proj_rank']}) | docket_year (median split) | "
                  f"{f(v['linear_before'])} → {f(v['linear_after'])} | not run |")
        v = L["V4_charlen_B00_length"]
        t4.append(f"| B00 vanilla-real | length one-hot (r={v['proj_rank']}) | char_len (median split) | "
                  f"{f(v['linear_before'])} → {f(v['linear_after'])} | "
                  f"{f(v.get('mlp_before'))} → {f(v.get('mlp_after'))} (continuous-Z form: lin {f(v.get('continuousZ_linear_after'))}, MLP {f(v.get('continuousZ_mlp_after'))}) |")

    summary = {
        "spec": "notes/2026-09-11__nuisance_probes.md (review p.5d)",
        "cells_run": list(cells), "cells_missing": missing,
        "rows": rows, "top_surviving_variables": [
            {"cell": c, "name": v["name"], "metric": v["metric"], "before": v["before"],
             "after": v["after"], "null_after": v["null_after"], "gain_over_linear": g}
            for g, c, v in top[:50]],
        "placebo_residualisation": placebo,
        "leace_pilot_on_disk_readouts": leace,
        "leace_reps_local": False,
        "leace_reps_note": ("datasets/notice-and-comment/debias_pilot/runs/*/reps.npz live on sk3 only; "
                            "no local copy under methods/taste_decomposition/debias/runs/ "
                            "(preds_slim.csv/probe.json/result.json only) -- nonlinear probes "
                            "beyond the archived MLP readouts cannot be re-run here"),
    }
    (OUT / "nuisance_probes_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    md = ["## Table 1a -- joint nuisance block vs the erased (linear-residual) dense score", *t1, "",
          "## Table 1b -- consequence: residual AUC under nonlinear partial-out", *t1b, "",
          "## Table 1c -- placebo residualisation (estimation-noise floor of the partial-out)", *t1c, "",
          "## Table 2 -- per-variable probes, summary per cell", *t2, "",
          "## Table 3 -- strongest surviving per-variable nonlinear routes (top 25)", *t3, "",
          "## Table 4 -- LEACE pilot (on-disk readouts, eval split, not re-runnable locally)", *t4]
    (OUT / "nuisance_probes_tables.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nmissing cells: {missing}")


if __name__ == "__main__":
    main()
