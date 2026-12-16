#!/usr/bin/env python3
"""Round readout for the UNIFIED-X bounty/verdict cells (mathse_bounty,
so_bounty, so_accepted): Track-A closure gain, spurious map, discount,
stacked increment, missing mass on both tracks. Ported from
jokes_community/readout.py, adapted to this cell family's GROUPED-OOF frame.

NOT RUN by this porting task: it needs `<tag>_scores.npz` (Gemma scoring,
sealed GPU dispatch, see launch_score_sk2.sh) and `<tag>_routing_final.json`
(the blind auditor's routing, sealed dispatch, see DISPATCH.md), neither of
which exists yet, and it needs `d["dense"]` (dense preds), which are NOT
LOCAL for any of the three cells (sk3-only; see unified_cells.py's docstring)
-- so even once scores/routing exist, this script needs to run somewhere
with those dense CSVs reachable (sk3, or after a read-only copy).

POPULATIONS -- the adaptation this file makes, spelled out because it
replaces jokes_community's FIT+MINE/MONITOR split-file convention with the
split this cell family actually has (`harness_unified.py`'s own module
docstring: "slice (sk3): ... EVAL-split rows only (test split reserved for
the gain readout ...)"):

  jokes_community (`*_splits.json`, salted hash)     unified_bounty (`d["dense_split"]`)
  ----------------------------------------------     --------------------------------------
  FIT+MINE  (closure fit AND the mining slice)   ~   EVAL   (dense-held-out; round-1 cards
                                                       were drawn from here by
                                                       `harness_unified.py::slice_cmd`;
                                                       closure_core's grouped-OOF fit also
                                                       runs on this side)
  MONITOR   (frozen decision population,             TEST   (dense-held-out; NEVER used for
             never mined)                             mining or fitting; the honest gain
                                                       readout population)
  HONEST = FIT+MINE union MONITOR                     HONEST = EVAL union TEST (both
                                                       dense-held-out)

There is no separate "FIT" vs "MINE" split within EVAL for this cell family
(the harness draws its mining slice from ALL of EVAL, not a held-in subset),
so `fitm`/`mine` collapse to one mask here (`evalm`) -- coarser than jokes,
matching what `harness_unified.py` actually implements rather than inventing
a finer split that was never built for these cells.

WHAT WAS DROPPED, and why (recorded rather than silently omitted):
  * era_line.py::within_topic_auc -- jokes_community's TIER-2 readout is
    defined over its 50 LDA topics, a jokes-specific grouping with no
    equivalent built for this cell family (the group here is the question,
    already the outer CV unit; a "within-question AUC" is a different,
    PAIRWISE metric these cells' own ledgers already report under
    `ladder.*.nl_within_question` via a separate library not in scope for
    this port). Every within-topic call in the jokes original is simply
    omitted below; `res` has no `*_within_topic` keys.
  * stage1_slice.py::current_blocks -- jokes_community accumulates the
    "A-bank state entering this round" across a multi-round history file.
    This cell family has no such file; `current_blocks()` below is a small
    NEW helper (not a port) that reconstructs the same thing directly from
    each prior round's `<cell>_r<k>_scores.npz` + `_routing_final.json` --
    for ROUND 1 (this round) it is simply `[d["A"]]`, the cell's own
    pre-existing bank.

Everything else (Track-A closure blocks, the spurious map with V-block
rank-correlation annotation, ALL_B / STRICT discount, the stacked-increment
block, the swap-pair algebra, B-side missing mass passthrough) is the SAME
computation as jokes_community/readout.py, just reading `unified_cells`
instead of `cells`/`closure_core` instead of a jokes-local copy (this
directory's own `closure_core.py`, copied verbatim, see that file).

CPU only (once its GPU-produced inputs exist). Usage:
    python3 unified_readout.py --cell so_bounty --round 1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import unified_cells as C
import closure_core as L

HERE = Path(__file__).resolve().parent


def current_blocks(cell, round_no, d):
    """The A-bank state ENTERING this round: the cell's own pre-existing bank
    (`d["A"]`) plus every PRIOR round's A-routed criteria, read back from that
    round's own scores + routing (no separate history file for this cell
    family -- see module docstring)."""
    blocks = [d["A"]] if d["A"].size else []
    tags = ["base_bank" if d["A"].size else None]
    for r in range(1, int(round_no)):
        zpath = HERE / f"{cell}_r{r}_scores.npz"
        rpath = HERE / f"{cell}_r{r}_routing_final.json"
        if not (zpath.exists() and rpath.exists()):
            continue
        z = np.load(zpath, allow_pickle=True)
        routing = json.loads(rpath.read_text())
        cids = [str(s) for s in z["crit_ids"]]
        A_ids = [x["blind_id"] for x in routing["final"] if x["final_route"] == "A"]
        if A_ids:
            blocks.append(z["X"][:, [cids.index(i) for i in A_ids]])
            tags.append(f"r{r}_A")
    return blocks, [t for t in tags if t]


def item_boot_ci(y, pa, pb, n=2000, seed=0):
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    idx0 = np.arange(len(y))
    out = []
    for _ in range(n):
        idx = rng.choice(idx0, size=len(idx0), replace=True)
        if len(set(np.asarray(y)[idx].tolist())) < 2:
            continue
        out.append(roc_auc_score(np.asarray(y)[idx], np.asarray(pa)[idx])
                   - roc_auc_score(np.asarray(y)[idx], np.asarray(pb)[idx]))
    out = np.array(out)
    return {"lo": float(np.percentile(out, 2.5)), "hi": float(np.percentile(out, 97.5)),
            "p_gt0": float((out > 0).mean()), "mean": float(out.mean()),
            "note": "ITEM-level; group band (group_boot_ci, keyed on question) is the "
                    "quoted one, this is width-only"}


def swap_pair(y, dense, va):
    """(C+, C-) pair algebra, ported verbatim from jokes_community/readout.py."""
    y = np.asarray(y)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    dp = dense[pos][:, None] - dense[neg][None, :]
    vp = va[pos][:, None] - va[neg][None, :]
    dense_ok = dp > 0
    bank_ok = vp > 0
    n_ok, n_bad = int(dense_ok.sum()), int((~dense_ok).sum())
    return {
        "n_pairs": int(dense_ok.size),
        "w_plus": n_ok / dense_ok.size,
        "C_plus": float(bank_ok[dense_ok].mean()) if n_ok else None,
        "C_minus": float(bank_ok[~dense_ok].mean()) if n_bad else None,
        "spearman_bank_vs_dense": float(spearmanr(va, dense).statistic),
    }


def stack_oof(cols, y, groups, n_splits=5):
    X = np.column_stack(cols)
    folds = list(GroupKFold(n_splits=min(n_splits, len(np.unique(groups)))).split(
        np.zeros(len(y)), groups=groups))
    oof = np.zeros(len(y))
    for tr, te in folds:
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
        clf.fit(X[tr], y[tr])
        oof[te] = clf.predict_proba(X[te])[:, 1]
    return oof


def strat_table(y, va, dense, joint, feats, names, q):
    out = {"pooled_T": L.auc(y, dense), "pooled_VA": L.auc(y, va)}
    out["pooled_Delta"] = out["pooled_T"] - out["pooled_VA"]
    st = L.decile_strata(joint, q=q)
    tA, iA = L.stratified_auc(y, dense, st, min_n=20)
    vA, _ = L.stratified_auc(y, va, st, min_n=20)
    out["joint_B_score"] = {"T_adj": tA, "VA_adj": vA, "Delta_adj": tA - vA, **iA}
    out["by_channel"] = {}
    for k, nm in enumerate(names):
        st = L.decile_strata(feats[:, k], q=q)
        tA, iA = L.stratified_auc(y, dense, st, min_n=20)
        vA, _ = L.stratified_auc(y, va, st, min_n=20)
        out["by_channel"][nm] = {"T_adj": tA, "VA_adj": vA, "Delta_adj": tA - vA, **iA}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True,
                     choices=["mathse_bounty", "so_bounty", "so_accepted"])
    ap.add_argument("--round", default="1")
    a = ap.parse_args()
    tag = f"{a.cell}_r{a.round}"

    d = C.load(a.cell)
    if not d["dense_available"]:
        raise SystemExit(
            f"{a.cell}: dense preds are not local (sk3-only: {d['dense_remote_path']}). "
            "This readout needs T (dense AUC) on the EVAL/TEST split; run this script "
            "where that directory is reachable (sk3), or copy it read-only first.")
    y, groups = d["y"], d["groups"]
    dense = d["dense"]
    evalm = d["dense_split"] == "eval"     # mined FROM (analogous to jokes' FIT+MINE)
    testm = d["dense_split"] == "test"     # reserved gain readout (analogous to MONITOR)
    held = evalm | testm                    # HONEST: full dense-held-out population

    z = np.load(HERE / f"{tag}_scores.npz", allow_pickle=True)
    assert (z["i"] == np.arange(len(y))).all(), "score rows out of alignment"
    Xnew, cids = z["X"], [str(s) for s in z["crit_ids"]]
    routing = json.loads((HERE / f"{tag}_routing_final.json").read_text())
    A_ids = [r["blind_id"] for r in routing["final"] if r["final_route"] == "A"]
    B_rows = [r for r in routing["final"] if r["final_route"] == "B"]
    B_ids = [r["blind_id"] for r in B_rows]
    B_mixed = {r["blind_id"]: bool(r.get("mixed")) for r in B_rows}
    B_parent = {r["blind_id"]: r.get("upstream_parent", "surface-only") for r in B_rows}
    B_name = {r["blind_id"]: r["name"] for r in routing["final"]}
    XA = Xnew[:, [cids.index(i) for i in A_ids]] if A_ids else np.zeros((len(y), 0))
    XB = Xnew[:, [cids.index(i) for i in B_ids]] if B_ids else np.zeros((len(y), 0))

    prev_blocks, prev_tags = current_blocks(a.cell, a.round, d)

    res = {"cell": a.cell, "round": a.round, "tag": tag,
           "population_convention": "EVAL~=FIT+MINE (mined from, closure fit here); "
                                    "TEST~=MONITOR (reserved, honest gain readout); "
                                    "HONEST = EVAL union TEST, both dense-held-out. "
                                    "See module docstring for the jokes_community mapping.",
           "bank_entering_round": prev_tags,
           "routing": {"n_A": len(A_ids), "n_B": len(B_ids),
                       "misrouting_rate": routing["misrouting_rate"],
                       "probe_pass": routing["probe_pass"],
                       "n_mixed_B": routing["n_mixed_B"]},
           "score_report": json.loads((HERE / f"{tag}_score_report.json").read_text())
           if (HERE / f"{tag}_score_report.json").exists() else None}

    # ======================================================= Track A (closure) =
    r_prev = L.fit_block(prev_blocks, evalm, testm, y, groups) if prev_blocks else None
    r_new = L.fit_block(prev_blocks + [XA], evalm, testm, y, groups)
    rb = L.fit_block([XB], evalm, testm, y, groups)
    rb_strict = None
    strict_idx = [k for k, b in enumerate(B_ids) if not B_mixed.get(b)]
    if 0 < len(strict_idx) < len(B_ids):
        rb_strict = L.fit_block([XB[:, strict_idx]], evalm, testm, y, groups)

    ytest, gtest = y[testm], groups[testm]

    def va_full(r):
        v = np.full(len(y), np.nan)
        v[evalm] = r["oof_nl_fitmine"]
        v[testm] = r["nl_mon"]
        return v

    va_new_f = va_full(r_new)
    jb_f = va_full(rb)
    # Post-round bank state for the NEXT round's slice (harness_unified.slice_cmd,
    # round >= 2): grouped-OOF VA_nl on EVAL rows, held-out TEST preds on TEST rows,
    # NaN elsewhere. Mirrors jokes_community's <cell>_r<R>_oof_fitmine.npz hand-off.
    np.savez(HERE / f"{tag}_oof_eval.npz", ids=np.array([str(i) for i in d["ids"]]),
             VA_nl=va_new_f, evalm=evalm, testm=testm)

    def blk(r, name):
        if r is None:
            return None
        return {
            "n_features": r["n_features"],
            "VA_nl_TEST": L.auc(ytest, r["nl_mon"]),
            "VA_nl_TEST_per_seed": [L.auc(ytest, p) for p in r["nl_mon_seeds"]],
            "VA_nl_HONEST": L.auc(y[held], va_full(r)[held]),
            "VA_nl_OOF_EVAL": L.auc(y[evalm], r["oof_nl_fitmine"]),
            "grid_picks": r["picks"],
        }

    T_test = L.auc(ytest, dense[testm])
    T_hon = L.auc(y[held], dense[held])
    res["T"] = {"T_TEST": T_test, "n_TEST": int(testm.sum()),
                "T_HONEST_dense_heldout": T_hon, "n_HONEST": int(held.sum()),
                "T_note": "T = mean over dense seeds of the AUC where per-seed preds "
                          "exist, else the seed-mean prediction's own AUC (see "
                          "unified_cells.py::_load_dense); dense probabilities exist "
                          "only on the dense-held-out rows (eval/test)."}
    res["track_A"] = {
        "state_entering_round": blk(r_prev, "prev"),
        f"state_after_round_{a.round}": blk(r_new, "new"),
        "epsilon": 0.005,
        "Delta_beyond_TEST_new": T_test - L.auc(ytest, r_new["nl_mon"]),
        "Delta_beyond_HONEST_new": T_hon - L.auc(y[held], va_new_f[held]),
    }
    if r_prev is not None:
        res["track_A"]["gain_TEST"] = L.auc(ytest, r_new["nl_mon"]) - L.auc(ytest, r_prev["nl_mon"])
        res["track_A"]["gain_HONEST"] = (L.auc(y[held], va_new_f[held])
                                         - L.auc(y[held], va_full(r_prev)[held]))
        res["track_A"]["gain_ci_TEST"] = L.group_boot_ci(ytest, r_new["nl_mon"], r_prev["nl_mon"], gtest)
        res["track_A"]["gain_ci_HONEST"] = L.group_boot_ci(
            y[held], va_new_f[held], va_full(r_prev)[held], groups[held])
        res["track_A"]["gain_ci_TEST_item_level"] = item_boot_ci(
            ytest, r_new["nl_mon"], r_prev["nl_mon"])
        res["track_A"]["Delta_beyond_TEST_prev"] = T_test - L.auc(ytest, r_prev["nl_mon"])
        res["track_A"]["Delta_beyond_HONEST_prev"] = T_hon - L.auc(y[held], va_full(r_prev)[held])

    # ============================================================ SPURIOUS MAP =
    keepB, medB = L.clean_fit(XB[evalm])
    XBall = L.clean_apply(XB, keepB, medB)
    kept_ids = [B_ids[j] for j in keepB]
    mp = []
    for k, bid in enumerate(kept_ids):
        col = XBall[:, k]
        mp.append({
            "channel_id": bid, "name": B_name[bid],
            "upstream_parent": B_parent[bid], "mixed": B_mixed.get(bid, False),
            "alone_AUC_HONEST": L.auc(y[held], col[held]),
            "alone_AUC_TEST": L.auc(ytest, col[testm]),
            "alone_AUC_EVAL": L.auc(y[evalm], col[evalm]),
            "mean": float(np.nanmean(Xnew[:, cids.index(bid)])),
            "na_rate": float(np.isnan(Xnew[:, cids.index(bid)]).mean()),
        })
    if d["V"].size:
        Vb, vnames = d["V"], d["v_names"]
        for rec in mp:
            col = XBall[:, kept_ids.index(rec["channel_id"])]
            best, bestn = 0.0, None
            for j, vn in enumerate(vnames):
                m = np.isfinite(col) & np.isfinite(Vb[:, j].astype(float))
                if m.sum() < 200:
                    continue
                r = spearmanr(col[m], Vb[m, j].astype(float)).statistic
                if np.isfinite(r) and abs(r) > abs(best):
                    best, bestn = float(r), vn
            rec["max_abs_rho_with_V_block"] = round(abs(best), 4)
            rec["closest_V_column"] = bestn
            rec["ALREADY_ARTICULATED"] = bool(abs(best) >= 0.70)
    else:
        for rec in mp:
            rec["max_abs_rho_with_V_block"] = None
            rec["closest_V_column"] = None
            rec["ALREADY_ARTICULATED"] = None
        res["v_block_note"] = ("d['V'] is empty for this cell load (bank not local, "
                               "or a fresh bank load without a V block); "
                               "already-articulated annotation skipped, not fabricated.")

    dropped = [b for b in B_ids if b not in kept_ids]
    mp.sort(key=lambda r: -abs(r["alone_AUC_HONEST"] - .5))
    res["spurious_map"] = {"channels": mp,
                           "n_dropped_by_degeneracy_screen": len(dropped),
                           "dropped_ids": dropped}

    keepA, medA = (L.clean_fit(XA[evalm]) if XA.shape[1] else (np.array([], int), np.array([])))
    if len(keepA):
        XAall = L.clean_apply(XA, keepA, medA)
        res["track_A_alone_AUC"] = [
            {"criterion_id": A_ids[j], "name": B_name[A_ids[j]],
             "alone_AUC_HONEST": L.auc(y[held], XAall[held, k])}
            for k, j in enumerate(keepA)]
        res["track_A_alone_AUC"].sort(key=lambda r: -abs(r["alone_AUC_HONEST"] - .5))

    # =============================================================== DISCOUNT =
    def discount(rbx, cols_idx):
        out = {"n_B_features_after_screen": rbx["n_features"],
               "spurious_alone_AUC_linear_TEST": L.auc(ytest, rbx["lin_mon"]),
               "spurious_alone_AUC_histgb_TEST": L.auc(ytest, rbx["nl_mon"]),
               "spurious_alone_AUC_linear_OOF_EVAL": L.auc(y[evalm], rbx["oof_lin_fitmine"]),
               "spurious_alone_AUC_histgb_HONEST": L.auc(y[held], va_full(rbx)[held])}
        feats = XBall[:, cols_idx] if cols_idx is not None else XBall
        nms = [kept_ids[k] + " | " + B_name[kept_ids[k]]
               for k in (cols_idx if cols_idx is not None else range(len(kept_ids)))]
        jf = va_full(rbx)
        out["stratified_HONEST_q10"] = strat_table(
            y[held], va_new_f[held], dense[held], jf[held], feats[held], nms, 10)
        out["stratified_TEST_q5"] = strat_table(
            ytest, r_new["nl_mon"], dense[testm], jf[testm], feats[testm], nms, 5)
        return out

    res["discount_ALL_B"] = discount(rb, None)
    if rb_strict is not None:
        keep_map = [k for k, bid in enumerate(kept_ids) if not B_mixed.get(bid)]
        res["discount_STRICT_no_mixed"] = discount(rb_strict, keep_map)
        res["discount_note"] = ("FREEZE ADDENDUM 2 sensitivity band: ALL_B discounts every "
                                "named channel including the MIXED ones; STRICT discounts "
                                "only the unmixed ones. The truth for Delta_adj lies between.")
    else:
        res["discount_note"] = ("no mixed/unmixed split possible this round "
                                f"({routing['n_mixed_B']} of {len(B_ids)} channels mixed)")

    # ===================================================== STACKED INCREMENT ==
    def stack_block(mask):
        yy, gg = y[mask], groups[mask]
        jb, dn, va = jb_f[mask], dense[mask], va_new_f[mask]
        s_bd = stack_oof([jb, dn], yy, gg)
        s_bv = stack_oof([jb, va], yy, gg)
        s_all = stack_oof([jb, dn, va], yy, gg)
        return {
            "n": int(mask.sum()),
            "AUC_jointB": L.auc(yy, jb),
            "AUC_dense": L.auc(yy, dn),
            "AUC_bank_VA_nl": L.auc(yy, va),
            "AUC_stack_B_plus_dense": L.auc(yy, s_bd),
            "dense_increment_over_B": L.auc(yy, s_bd) - L.auc(yy, jb),
            "AUC_stack_B_plus_bank": L.auc(yy, s_bv),
            "bank_increment_over_B": L.auc(yy, s_bv) - L.auc(yy, jb),
            "AUC_stack_B_plus_dense_plus_bank": L.auc(yy, s_all),
            "dense_increment_over_B_plus_bank": L.auc(yy, s_all) - L.auc(yy, s_bv),
            "bank_increment_over_B_plus_dense": L.auc(yy, s_all) - L.auc(yy, s_bd),
            "ci_dense_increment": L.group_boot_ci(yy, s_bd, jb, gg),
            "ci_bank_increment": L.group_boot_ci(yy, s_bv, jb, gg),
        }

    res["swap_pair_HONEST"] = {
        f"after_round_{a.round}": swap_pair(y[held], dense[held], va_new_f[held]),
    }
    if r_prev is not None:
        res["swap_pair_HONEST"]["entering_round"] = swap_pair(
            y[held], dense[held], va_full(r_prev)[held])

    res["stacked_increment_HONEST"] = stack_block(held)
    res["stacked_increment_TEST"] = stack_block(testm)

    # ====================================================== B-side missing mass
    sp_path = HERE / f"{tag}_species.json"
    if sp_path.exists():
        s = json.loads(sp_path.read_text())
        if "tracks" in s:
            res["missing_mass"] = {t: s["tracks"][t]["good_turing"] for t in s["tracks"]}
            res["n_species"] = {t: s["tracks"][t]["n_species"] for t in s["tracks"]}

    (HERE / f"{tag}_results.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: v for k, v in res.items()
                      if k not in ("score_report", "spurious_map",
                                   "discount_ALL_B", "discount_STRICT_no_mixed")},
                     indent=1, default=float)[:6000])
    print("\nSPURIOUS MAP (alone AUC on HONEST population)")
    for c in res["spurious_map"]["channels"]:
        print(f"  {c['alone_AUC_HONEST']:.3f}  {'MIXED' if c['mixed'] else '     '}  "
              f"{c['name'][:58]:58s}  <- {c['upstream_parent'][:40]}")
    print("wrote", HERE / f"{tag}_results.json")


if __name__ == "__main__":
    main()
