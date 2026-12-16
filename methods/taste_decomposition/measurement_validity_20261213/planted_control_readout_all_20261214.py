#!/usr/bin/env python3
"""Negative control with the full text model, readout for every staged task and rule (2026-12-14). CPU only.

Generalises planted_control_readout_20261214.py (BBC, three label sets; its JSON stays as the record of that run). For each task
under planted_control/ and each label set of its labels.npz, on the task's held-out human rows:
  full     the full text model, out of fold: preds_test.csv of the fold that held the row out (planted_control_worker*.sh)
  va       the articulated model of record refitted on the same labels and folds, all columns, head seeds 0, 1, 2 (cached in
           planted_control/<task>/va_oof_<label set>.npy; the fit is deterministic)
  fused    gradient boosting on [all columns, full-model score], fitted and read in the same folds (the VAT column)
  ceiling  planted label sets: the AUC of the rule's own score, which no model can beat
  gap      max(full, fused) - va, the paper's articulability gap; fused_minus_va is VAT - VA alone
Intervals: 95%, 2,000 grouped bootstrap draws, the same draw for every model. A label set with some folds still running is read on
the finished folds' rows only (full and va, no interval, no fused model) and marked partial.

    python3 planted_control_readout_all_20261214.py [--tasks a,b] [--suffix rm_out_seed42_pc20261214]
    -> planted_control_readout_all_20261214.json
"""
import argparse, csv, json, os
import numpy as np
import mv_common_20261213 as C

OUT = C.OUT / "planted_control_readout_all_20261214.json"; NB = 2000
csv.field_size_limit(10 ** 9)


def bank_of(task):
    import planted_control_stage_all_20261214 as ST       # the staging loader: second-wave and first-wave tasks, same row keys
    d = ST.frame(task); return d["bank"], d["family"], ST.uniq(d["ids"])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tasks", default=""); ap.add_argument("--suffix", default="rm_out_seed42_pc20261214"); a = ap.parse_args()
    from sklearn.metrics import roc_auc_score
    from sklearn.ensemble import HistGradientBoostingClassifier
    root = C.OUT / "planted_control"; tasks = a.tasks.split(",") if a.tasks else sorted(d for d in os.listdir(root) if (root / d / "labels.npz").exists())
    res = json.load(open(OUT)) if OUT.exists() else {}
    for task in tasks:
        D = root / task; Z = np.load(D / "labels.npz", allow_pickle=True); ids = [str(i) for i in Z["ids"]]; groups = Z["groups"].astype(str); fold = Z["fold"]; nf = int(fold.max()) + 1
        pos = {i: k for k, i in enumerate(ids)}; meta = json.load(open(D / "stage_meta.json")); names = ["real"] + sorted(k[2:] for k in Z.files if k.startswith("y_") and k != "y_real")
        names = [nm for nm in names if (D / nm).is_dir()]; bank = fam = None
        ug, gi = np.unique(groups, return_inverse=True); rng = np.random.default_rng(20261214); members = [np.flatnonzero(gi == g) for g in range(len(ug))]
        BS = [np.concatenate([members[g] for g in rng.integers(0, len(ug), len(ug))]) for _ in range(NB)] if len(ug) >= 20 else [rng.integers(0, len(ids), len(ids)) for _ in range(NB)]
        res.setdefault(task, {}); res[task]["_meta"] = dict(n_rows=len(ids), n_groups=int(len(ug)), n_folds=nf, target_auc=meta["target_auc"], bootstrap="groups" if len(ug) >= 20 else "rows (fewer than 20 groups)")
        for name in names:
            y = (Z["y_real"] if name == "real" else Z[f"y_{name}"]).astype(int); T = np.full(len(ids), np.nan); got = []
            for k in range(nf):
                f = D / name / f"fold{k}" / a.suffix / "preds_test.csv"
                if not f.exists(): continue
                pr = list(csv.DictReader(open(f))); rid = [r["row_id"] for r in csv.DictReader(open(D / name / f"fold{k}" / "split" / "test.csv"))]; assert len(pr) == len(rid), (task, name, k)
                for r, i in zip(pr, rid): assert int(float(r["judgement"])) == y[pos[i]]; T[pos[i]] = float(r["prob"])
                got.append(k)
            if not got: continue
            prev = res[task].get(name)
            if prev and prev.get("folds_done") == got and len(got) == nf and "gap" in prev: continue          # already read in full
            if bank is None:
                bank, fam, bids = bank_of(task); assert bids == ids, f"{task}: the frame's rows changed since staging"
            cf = D / f"va_oof_{name}.npy"
            if cf.exists(): va = np.load(cf)
            else: va = C.fit_va_oof(bank, y, groups, fam, (0, 1, 2)).mean(0); np.save(cf, va)
            e = dict(folds_done=got, n_rows=int(np.isfinite(T).sum()), share_positive=round(float(y.mean()), 4)); lm = meta["label_sets"].get(name, {})
            if name != "real": e.update(family=lm.get("family"), k=lm.get("k"), order=lm.get("order"))
            S = dict(full=T, va=va)
            if name != "real": S["ceiling"] = Z[f"s_{name}"]
            if len(got) < nf:
                m = np.isfinite(T); e.update(partial=True, auc={k: round(float(roc_auc_score(y[m], v[m])), 4) for k, v in S.items()}); e["full_minus_va"] = round(e["auc"]["full"] - e["auc"]["va"], 4)
                res[task][name] = e; json.dump(res, open(OUT, "w"), indent=1)
                print("%-28s %-20s PARTIAL folds %s | full %.3f | VA %.3f | full - VA %+.4f%s" % (task, name, got, e["auc"]["full"], e["auc"]["va"], e["full_minus_va"], "" if name == "real" else " | ceiling %.3f" % e["auc"]["ceiling"]), flush=True); continue
            fu = np.zeros(len(y))
            for k in range(nf):
                tr, te = fold != k, fold == k
                m = HistGradientBoostingClassifier(max_leaf_nodes=15, learning_rate=.06, max_iter=400, early_stopping=True, validation_fraction=.1, n_iter_no_change=20, random_state=0)
                fu[te] = m.fit(np.column_stack([bank[tr], T[tr]]), y[tr]).predict_proba(np.column_stack([bank[te], T[te]]))[:, 1]
            S["fused"] = fu; au = {k: float(roc_auc_score(y, v)) for k, v in S.items()}; B = {k: [] for k in S}
            for ix in BS:
                if len(np.unique(y[ix])) < 2: continue
                for k, v in S.items(): B[k].append(roc_auc_score(y[ix], v[ix]))
            B = {k: np.array(v) for k, v in B.items()}; ci = lambda est, b: [round(float(est), 4)] + [round(float(x), 4) for x in np.percentile(b, [2.5, 97.5])]
            e.update(auc={k: ci(au[k], B[k]) for k in S}, full_minus_va=ci(au["full"] - au["va"], B["full"] - B["va"]), fused_minus_va=ci(au["fused"] - au["va"], B["fused"] - B["va"]),
                     gap=ci(max(au["full"], au["fused"]) - au["va"], np.maximum(B["full"], B["fused"]) - B["va"]))
            if name != "real": e.update(ceiling_minus_va=ci(au["ceiling"] - au["va"], B["ceiling"] - B["va"]), ceiling_minus_full=ci(au["ceiling"] - au["full"], B["ceiling"] - B["full"]),
                                        ceiling_minus_fused=ci(au["ceiling"] - au["fused"], B["ceiling"] - B["fused"]))
            res[task][name] = e; json.dump(res, open(OUT, "w"), indent=1)
            print("%-28s %-20s full %.3f | VA %.3f | fused %.3f | gap %+.4f [%+.4f, %+.4f] | VAT - VA %+.4f%s" % (task, name, e["auc"]["full"][0], e["auc"]["va"][0], e["auc"]["fused"][0], *e["gap"], e["fused_minus_va"][0],
                  "" if name == "real" else " | ceiling %.3f; ceiling - VA %+.4f, ceiling - full %+.4f" % (e["auc"]["ceiling"][0], e["ceiling_minus_va"][0], e["ceiling_minus_full"][0])), flush=True)
    json.dump(res, open(OUT, "w"), indent=1); print("wrote", OUT)


if __name__ == "__main__":
    main()
