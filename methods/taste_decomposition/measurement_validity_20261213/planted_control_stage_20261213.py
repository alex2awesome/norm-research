#!/usr/bin/env python3
"""Negative control with the full text model, staging (2026-12-14). CPU only; writes the fold files the trainer reads.

The CPU bound of planted_rule_floor_20261213.py leaves the full model out. Here the full model of record (Llama-3.1-8B + LoRA,
methods/dense/train_reward_model.py through rung2/pools_ext/run_dense_train.sh) is to be trained on the SAME held-out human rows
and the SAME five grouped folds as the articulated model, once per label set:
  real             the task's real labels: does the gap survive when both models see the same rows?
  linear_k4_d0     planted labels, linear rule over 4 criteria   (first draw of planted_rule_floor_20261213.py, replayed)
  linear_k16_d0    planted labels, linear rule over 16 criteria  (first draw, replayed)
Per label set and fold: data.csv (id, text, judgement, group) and split/{train, eval, test}.csv (text, judgement, group, row_id).
test = the fold's held-out rows (20%); eval = whole groups of the other folds up to 10% of all rows (checkpoint selection);
train = the rest (70%). The trainer's 80/10/10 check is relaxed with DENSE_SPLIT_FRACTION_ATOL=0.2.
    python3 planted_control_stage_20261213.py [--task bbc_mostread]   -> planted_control/<task>/{labels.npz, <label set>/fold<k>/...}
"""
import argparse, csv, hashlib, json, sys
import numpy as np
import mv_common_20261213 as C
import planted_rule_floor_20261213 as PR

SPLITS = {"bbc_mostread": C.REPO / "datasets/bbc-mostread/va/dense_standard_bbc_mostread/split"}
WANT = {("linear", 4, 0): "linear_k4_d0", ("linear", 16, 0): "linear_k16_d0"}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--task", default="bbc_mostread"); a = ap.parse_args(); task = a.task
    import pandas as pd
    from sklearn.metrics import roc_auc_score
    import tasks2 as T2
    d = C.frame(task); bank, y, groups, fam, nV = d["bank"], d["y"], d["groups"], d["family"], d["nV"]; n, p = bank.shape
    fr = T2.get(task)["frame"](); ids = [str(i) for i in fr["ids"]]; assert len(ids) == n and (np.asarray(fr["y"]).astype(int) == y).all() and not T2.get(task).get("flip")
    S = SPLITS[task]; E = pd.concat([pd.read_csv(S / f, dtype={"row_id": str}) for f in ("eval.csv", "test.csv")]).set_index("row_id")
    assert all(i in E.index for i in ids) and (E.loc[ids, "judgement"].values.astype(int) == y).all() and (E.loc[ids, "group"].astype(str).values == groups).all()
    text = E.loc[ids, "text"].astype(str).values
    # ---- the planted labels: planted_rule_floor_20261213.one replayed draw for draw (same generator, same order)
    fin = np.isfinite(bank); crit = [j for j in range(nV, p) if fin[:, j].mean() >= .5 and np.nanstd(bank[:, j]) > 1e-9]
    med = np.nanmedian(bank, axis=0); Z = np.where(fin, bank, med); Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-12)
    real_va = float(roc_auc_score(y, C.fit_va_oof(bank, y, groups, fam, (0,))[0])); real_full = None if d["T_E"] is None else float(roc_auc_score(y, d["T_E"]))
    target = max(real_full, real_va) if real_full is not None else real_va; share = float(y.mean())
    rng = np.random.default_rng(int(hashlib.sha256(f"planted|{task}".encode()).hexdigest()[:8], 16)); L = {"real": dict(y=y)}
    for family in PR.FAMILIES:
        for k in PR.KS:
            if k > len(crit): continue
            for r in range(PR.N_DRAW):
                cols = np.sort(rng.choice(crit, k, replace=False)); s, ys, sig, ceil = PR.plant(Z, cols, family, target, share, rng)
                if (family, k, r) in WANT: L[WANT[(family, k, r)]] = dict(y=ys, s=s, cols=cols, sigma=sig, ceiling=ceil)
    assert set(WANT.values()) <= set(L), sorted(L)
    L1 = sys.modules["l1_mirror"]; folds = L1.outer_folds(n, groups, n_splits=5); fold = np.full(n, -1)
    for k, (tr, te) in enumerate(folds): fold[te] = k
    assert (fold >= 0).all()
    OUT = C.OUT / "planted_control" / task; OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "labels.npz", ids=np.array(ids), groups=groups, fold=fold, y_real=y, **{f"y_{k}": v["y"] for k, v in L.items() if k != "real"}, **{f"s_{k}": v["s"] for k, v in L.items() if k != "real"},
                        **{f"cols_{k}": v["cols"] for k, v in L.items() if k != "real"})
    meta = dict(task=task, n_rows=int(n), n_groups=int(len(np.unique(groups))), share_positive=share, real_va_auc=real_va, real_full_auc_record=real_full, target_auc=target,
                label_sets={k: (dict(sigma=v["sigma"], ceiling=v["ceiling"], columns=[int(c) for c in v["cols"]], share=float(v["y"].mean()), agreement_with_real_labels=float((v["y"] == y).mean())) if k != "real" else dict(share=share)) for k, v in L.items()}, folds=[])
    for k, (tr, te) in enumerate(folds):
        ug = sorted(np.unique(groups[tr]), key=lambda g: hashlib.sha256(f"eval|{task}|{k}|{g}".encode()).hexdigest()); ev_g = set(); cnt = 0
        for g in ug:
            if cnt >= .10 * n: break
            ev_g.add(g); cnt += int(np.sum(groups[tr] == g))
        ev = np.array([i for i in tr if groups[i] in ev_g]); trn = np.array([i for i in tr if groups[i] not in ev_g])
        assert not (set(groups[trn]) & set(groups[te])) and not (set(groups[trn]) & set(groups[ev])) and not (set(groups[ev]) & set(groups[te]))
        meta["folds"].append(dict(fold=k, n_train=int(len(trn)), n_eval=int(len(ev)), n_test=int(len(te))))
        for name, v in L.items():
            D = OUT / name / f"fold{k}"; (D / "split").mkdir(parents=True, exist_ok=True); yy = v["y"]
            with open(D / "data.csv", "w", newline="") as f:
                w = csv.writer(f); w.writerow(["id", "text", "judgement", "group"]); w.writerows([ids[i], text[i], int(yy[i]), groups[i]] for i in np.concatenate([trn, ev, te]))
            for sp, ix in (("train", trn), ("eval", ev), ("test", te)):
                with open(D / "split" / f"{sp}.csv", "w", newline="") as f:
                    w = csv.writer(f); w.writerow(["text", "judgement", "group", "row_id"]); w.writerows([text[i], int(yy[i]), groups[i], ids[i]] for i in ix)
    json.dump(meta, open(OUT / "stage_meta.json", "w"), indent=1); print(json.dumps({k: v for k, v in meta.items() if k != "label_sets"}, indent=1)); print({k: {x: (round(z, 4) if isinstance(z, float) else z) for x, z in v.items() if x != "columns"} for k, v in meta["label_sets"].items()})
    print("wrote", OUT)


if __name__ == "__main__":
    main()
