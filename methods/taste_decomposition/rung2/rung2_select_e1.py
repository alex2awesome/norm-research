#!/usr/bin/env python3
"""RUNG 2 E1 — articulated SELECTOR for the jokes / Math.SE pools (design §2.4.1: "no refitting
on generated data"). Fit the frozen bank recipe (closure_core: clean_fit per block on the real
E rows, grouped grid pick, 3-seed GBM mean) on ALL real E rows of the cell and apply it to the
candidate bank matrix from rung2_score_bank_e1.py. The candidate matrix = V block (hand-coded
features computed here, in the bank's column order) + base-bank block + mined-round blocks,
exactly the F2 adapter's column order for the real rows. CPU, laptop.

  python3 rung2_select_e1.py --cell jokes
-> rung2_e1_bank_selector_scores_<cell>.csv (+ .report.json with a grouped 80/20 sanity AUC)"""
import argparse, hashlib, importlib.util, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; REPO = HERE.parents[2]; CL = HERE.parent / "closure"
CFG = {"jokes": dict(adapter="jokes_community", closure="jokes_community", vf="datasets/humor/reddit_jokes/va/v_features.py", meta="outputs/va_gemma_banks_scaleupC/jokes_community_meta.json"),
       "mathse": dict(adapter="mathse_vote_score", closure="mathse_vote", vf="datasets/math/stackexchange/va/v_features.py", meta="outputs/va_gemma_banks_scaleupC/mathse_multiy_meta.json")}


def _mod(path, alias, extra=()):
    for p in extra:
        sys.path.insert(0, str(p))
    spec = importlib.util.spec_from_file_location(alias, str(path)); m = importlib.util.module_from_spec(spec)
    sys.modules[alias] = m; spec.loader.exec_module(m); return m


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cell", required=True, choices=list(CFG)); a = ap.parse_args(); cfg = CFG[a.cell]
    R1 = _mod(HERE.parent / "fusion/rung1_selection_regret.py", "e1_r1"); F2 = R1.F2
    ad = F2.F2C.ADAPTERS[cfg["adapter"]](); Xr = np.asarray(ad["bank"], float); y = np.asarray(ad["y"]).astype(int)
    groups = np.array([str(g) for g in ad["groups"]]); blocks_real = list(ad["bank_names"])
    z = np.load(HERE / f"rung2_e1_bank_scores_{a.cell}.npz", allow_pickle=True)
    E1 = _mod(HERE / "rung2_score_bank_e1.py", "e1_bank_mod"); spec, items = E1.load_items(a.cell)
    ids = [str(s) for s in z["ids"]]; assert ids == [it["id"] for it in items], "candidate order drifted"
    vf = _mod(REPO / cfg["vf"], f"vf_{a.cell}"); meta = json.load(open(REPO / cfg["meta"]))
    vnames = [str(s) for s in meta["v_names"]]
    V = np.array([vf.vector(it["text"] if a.cell == "jokes" else it["body"], vnames) for it in items], float)
    Xb, Xm = np.asarray(z["X_base"], float), np.asarray(z["X_mined"], float)
    # round blocks in the adapter's order: split X_mined by its round labels
    mcols = [str(c) for c in z["mined_cols"]]; rounds = []
    for c in mcols:
        r = c.split(":")[0]
        if r not in rounds:
            rounds.append(r)
    cand_blocks = [V, Xb] + [Xm[:, [i for i, c in enumerate(mcols) if c.startswith(r + ":")]] for r in rounds]
    sizes_c = [b.shape[1] for b in cand_blocks]
    # real blocks: adapter names carry the sizes "A_round1(9)"; V and A_base sizes from the candidate side
    sizes_r = [V.shape[1], Xb.shape[1]] + [int(n[n.index("(") + 1:-1]) for n in blocks_real[2:]]
    assert sizes_c == sizes_r and sum(sizes_r) == Xr.shape[1], (sizes_c, sizes_r, Xr.shape)
    cuts = np.cumsum([0] + sizes_r); real_blocks = [Xr[:, cuts[i]:cuts[i + 1]] for i in range(len(sizes_r))]
    CC = _mod(CL / cfg["closure"] / "closure_core.py", f"cc_{a.cell}", [CL / cfg["closure"]])
    fit_parts, cand_parts, kept = [], [], []
    for Mr, Mc in zip(real_blocks, cand_blocks):
        keep, med = CC.clean_fit(Mr)
        if len(keep) == 0:
            continue
        fit_parts.append(CC.clean_apply(Mr, keep, med)); cand_parts.append(CC.clean_apply(Mc, keep, med)); kept.append(int(len(keep)))
    Xfit, Xc = np.column_stack(fit_parts), np.column_stack(cand_parts)
    hold = np.array([int(hashlib.md5(f"e1sel::{g}".encode()).hexdigest(), 16) % 5 == 0 for g in groups])
    from sklearn.metrics import roc_auc_score
    _, nl_hold, _ = CC.fit_predict_monitor(Xfit[~hold], y[~hold], groups[~hold], Xfit[hold])
    sanity = float(roc_auc_score(y[hold], nl_hold.mean(0)))
    _, nl_c, picks = CC.fit_predict_monitor(Xfit, y, groups, Xc); pred = nl_c.mean(0)
    import csv
    with open(HERE / f"rung2_e1_bank_selector_scores_{a.cell}.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "pool_id", "kind", "family", "condition", "bank_score"])
        for it, s in zip(items, pred):
            w.writerow([it["id"], it["pool_id"], it["kind"], it["family"], it["condition"], float(s)])
    rep = dict(cell=a.cell, n_real_fit=int(len(y)), n_candidates=int(len(items)), n_features_after_clean=int(Xfit.shape[1]), kept_per_block=kept,
               block_sizes=sizes_r, sanity_grouped_holdout_auc=sanity, grid_picks=[int(p) for p in picks],
               fit="fullfit on all real E rows; closure_core clean_fit per block + fit_predict_monitor (3-seed GBM mean)")
    json.dump(rep, open(HERE / f"rung2_e1_bank_selector_scores_{a.cell}.report.json", "w"), indent=1)
    print("E1_SELECT_DONE", json.dumps(rep))


if __name__ == "__main__":
    main()
