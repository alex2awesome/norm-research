#!/usr/bin/env python3
"""SAE-pilot stage D readout (2026-09-02): the transfer test.

For each SAE-derived criterion (scored by the certified Gemma-4 frame over
all 7,008 stories), ask: does the VERBALIZATION recover the FEATURE's signal?

Per criterion c derived from feature j:
  (1) fidelity: Spearman(score_c, feature_j activation) — did the judge
      measure the thing the feature detects?
  (2) transfer: cross-fitted (GroupKFold-5 by prompt_id) incremental OOF AUC
      of bank + score_c over bank alone — does the verbalized criterion add
      held-out predictive value beyond the certified bank?
  (3) joint: bank + all criteria vs bank.
Partition per feature: transfers (articulable-but-unmined) / fidelity high
but no transfer (criterion measures the feature, feature signal not
recovered in language — implementation loss) / fidelity low (verbalization
missed the feature — describer failure, NOT evidence of tacitness).

CPU. Usage: python3 transfer_test_cw.py
"""
import json
import sys
import importlib.util
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
FUS = HERE.parent / "fusion"


def _mod(p, a):
    spec = importlib.util.spec_from_file_location(a, str(p))
    m = importlib.util.module_from_spec(spec)
    sys.modules[a] = m
    spec.loader.exec_module(m)
    return m


def main():
    z = np.load(HERE / "sae_criteria_scores_cw.npz", allow_pickle=True)
    X = z["X"].astype(float)
    ids_cap = [str(s) for s in z["ids"]]
    feats = [str(s) for s in z["crit_feat"]]
    names = [str(s) for s in z["crit_names"]]
    F = np.load(HERE / "sae_features_cw.npy")

    F2 = _mod(FUS / "f2_deconf.py", "f2_deconf_tt")
    meta, ids_E, y, groups, dense, _ = F2.load_E("cw_community")
    a = F2.F2C.ADAPTERS["cw_community"]()
    bank, _n, _j = F2.align("cw_community", a, ids_E, y, groups)
    pos = {i: k for k, i in enumerate(ids_cap)}
    order = np.array([pos[str(i)] for i in ids_E])
    X = X[order]
    y = np.asarray(y).astype(int)
    groups = np.asarray([str(g) for g in groups])
    Bf = np.nan_to_num(bank, nan=np.nanmedian(bank))
    Xf = np.nan_to_num(X, nan=np.nanmedian(X[np.isfinite(X)]))
    gkf = list(GroupKFold(5).split(Bf, y, groups))

    def oof(Xm, seeds=(0, 1, 2)):
        o = np.zeros(len(y))
        for tr, te in gkf:
            ps = []
            for s in seeds:
                m = HistGradientBoostingClassifier(
                    max_iter=300, learning_rate=.06, max_leaf_nodes=15,
                    random_state=s)
                m.fit(Xm[tr], y[tr]); ps.append(m.predict_proba(Xm[te])[:, 1])
            o[te] = np.mean(ps, axis=0)
        return float(roc_auc_score(y, o))

    base = oof(Bf)
    print(f"bank OOF AUC (3-seed): {base:.4f}", flush=True)
    rows = []
    for c, (jf, nm) in enumerate(zip(feats, names)):
        j = int(jf)
        # sae_features_cw.npy was computed on E-ordered activations, and Xf
        # is reordered to E above, so both are row-aligned already.
        fid = float(spearmanr(Xf[:, c], F[:, j]).statistic)
        uni = float(abs(roc_auc_score(y, Xf[:, c]) - .5) + .5)
        inc = oof(np.column_stack([Bf, Xf[:, c]])) - base
        rows.append(dict(feat=j, name=nm, fidelity_rho=fid,
                         univariate_auc=uni, incremental_auc=float(inc)))
        print(f"feat {j:4d} {nm[:44]:44s} fid={fid:+.3f} "
              f"uni={uni:.3f} inc={inc:+.4f}", flush=True)
    joint = oof(np.column_stack([Bf, Xf])) - base
    all_out = dict(bank_oof=base, joint_incremental=float(joint), rows=rows)
    print(f"JOINT incremental (all {len(rows)} criteria): {joint:+.4f}", flush=True)
    json.dump(all_out, open(HERE / "sae_transfer_cw.json", "w"), indent=1)
    print("TRANSFER_DONE", flush=True)


if __name__ == "__main__":
    main()
