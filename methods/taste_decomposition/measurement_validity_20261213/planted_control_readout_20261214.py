#!/usr/bin/env python3
"""Negative control with the full text model, readout (2026-12-14). CPU only.

Reads the fold predictions of planted_control_run_20261214.sh (copied back into planted_control/<task>/<label set>/fold<k>/
rm_out_seed42_pc20261214/preds_test.csv) and, per label set (real, linear_k4_d0, linear_k16_d0), on the task's held-out human rows:
  full        the full text model, out of fold (each row scored by the model of the fold that held it out; trained on 70% of the
              rows, checkpoint chosen on 10%)
  va          the articulated model of record on the same labels and the same five folds, all columns, head seeds 0, 1, 2
  fused       gradient boosting on [all columns, full-model score], fitted and read in the same folds
  ceiling     planted label sets only: the AUC of the rule's own score, which no model can beat
  gap         max(full, fused) - va, as the paper defines the articulability gap (the larger of the T and VAT columns)
Intervals: 95%, 2,000 grouped bootstrap draws, the same draw for every model (paired).
    python3 planted_control_readout_20261214.py [--task bbc_mostread]   -> planted_control_readout_20261214.json
"""
import argparse, csv, json
import numpy as np
import mv_common_20261213 as C

OUT = C.OUT / "planted_control_readout_20261214.json"; SUF = "rm_out_seed42_pc20261214"; NB = 2000


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--task", default="bbc_mostread"); a = ap.parse_args(); task = a.task
    from sklearn.metrics import roc_auc_score
    from sklearn.ensemble import HistGradientBoostingClassifier
    D = C.OUT / "planted_control" / task; Z = np.load(D / "labels.npz", allow_pickle=True); ids = [str(i) for i in Z["ids"]]; groups = Z["groups"].astype(str); fold = Z["fold"]; pos = {i: k for k, i in enumerate(ids)}
    d = C.frame(task); bank, fam = d["bank"], d["family"]; assert len(bank) == len(ids)
    ug, gi = np.unique(groups, return_inverse=True); rng = np.random.default_rng(20261214)
    members = [np.flatnonzero(gi == g) for g in range(len(ug))]; BS = [np.concatenate([members[g] for g in rng.integers(0, len(ug), len(ug))]) for _ in range(NB)]
    res = json.load(open(OUT)) if OUT.exists() else {}; res[task] = {}
    for name in ("real", "linear_k4_d0", "linear_k16_d0"):
        y = (Z["y_real"] if name == "real" else Z[f"y_{name}"]).astype(int); T = np.full(len(ids), np.nan); got = []
        for k in range(5):
            f = D / name / f"fold{k}" / SUF / "preds_test.csv"
            if not f.exists(): continue
            pr = list(csv.DictReader(open(f))); rid = [r["row_id"] for r in csv.DictReader(open(D / name / f"fold{k}" / "split" / "test.csv"))]; assert len(pr) == len(rid)
            for r, i in zip(pr, rid): assert int(float(r["judgement"])) == y[pos[i]]; T[pos[i]] = float(r["prob"])
            got.append(k)
        e = dict(folds_done=got, n_rows=int(np.isfinite(T).sum()))
        if len(got) < 5: res[task][name] = e; print(name, "folds done:", got); continue
        va = C.fit_va_oof(bank, y, groups, fam, (0, 1, 2)).mean(0); fu = np.zeros(len(y))
        for k in range(5):
            tr, te = fold != k, fold == k
            m = HistGradientBoostingClassifier(max_leaf_nodes=15, learning_rate=.06, max_iter=400, early_stopping=True, validation_fraction=.1, n_iter_no_change=20, random_state=0)
            fu[te] = m.fit(np.column_stack([bank[tr], T[tr]]), y[tr]).predict_proba(np.column_stack([bank[te], T[te]]))[:, 1]
        S = dict(full=T, va=va, fused=fu)
        if name != "real": S["ceiling"] = Z[f"s_{name}"]
        au = {k: float(roc_auc_score(y, v)) for k, v in S.items()}; B = {k: [] for k in S}
        for ix in BS:
            if len(np.unique(y[ix])) < 2: continue
            for k, v in S.items(): B[k].append(roc_auc_score(y[ix], v[ix]))
        B = {k: np.array(v) for k, v in B.items()}; ci = lambda est, b: [round(float(est), 4)] + [round(float(x), 4) for x in np.percentile(b, [2.5, 97.5])]
        e.update(auc={k: ci(au[k], B[k]) for k in S}, full_minus_va=ci(au["full"] - au["va"], B["full"] - B["va"]), fused_minus_va=ci(au["fused"] - au["va"], B["fused"] - B["va"]),
                 gap=ci(max(au["full"], au["fused"]) - au["va"], np.maximum(B["full"], B["fused"]) - B["va"]), share_positive=round(float(y.mean()), 4))
        if name != "real": e.update(ceiling_minus_va=ci(au["ceiling"] - au["va"], B["ceiling"] - B["va"]), ceiling_minus_full=ci(au["ceiling"] - au["full"], B["ceiling"] - B["full"]))
        res[task][name] = e; json.dump(res, open(OUT, "w"), indent=1)
        print("%-14s full %.3f [%.3f, %.3f] | VA %.3f [%.3f, %.3f] | fused %.3f | gap %+.4f [%+.4f, %+.4f]%s" % (name, *e["auc"]["full"], *e["auc"]["va"], e["auc"]["fused"][0], *e["gap"],
              "" if name == "real" else " | ceiling %.3f; ceiling - VA %+.4f, ceiling - full %+.4f" % (e["auc"]["ceiling"][0], e["ceiling_minus_va"][0], e["ceiling_minus_full"][0])), flush=True)
    json.dump(res, open(OUT, "w"), indent=1); print("wrote", OUT)


if __name__ == "__main__":
    main()
