#!/usr/bin/env python3
"""Negative control with the full text model: staging for any task and any rule (2026-12-14). CPU only.

planted_control_stage_20261213.py staged one task (BBC most-read) and two rules. This script does the same for any task of
rung2/pools_ext/tasks2.py whose held-out human frame and texts are on this machine, and for rules of graded complexity. Same design:
both models see the SAME held-out human rows and the SAME grouped folds; only the labels change.

Label sets (--labels, comma separated):
  real                    the task's real labels (1 = the preferred class; removal tasks are flipped, as everywhere in pools_ext)
  linear_k<K>_d<r>        s = sum_j w_j z_j over K criteria (planted_rule_floor_20261213.plant). K in (4, 16, 64) with r in (0, 1)
  conjunction_k<K>_d<r>   s = sum_m w_m 1[z_j > 0] 1[z_j' > 0] over K / 2 pairs. Both families at these K replay the generator of
                          planted_rule_floor_20261213.py draw for draw, so the CPU bound and the trained control share labels.
  linear_k<K>_d0          any other K (for example 1, 2, 8, 32): the same rule from its own generator stream
  inter<D>_k<K>_d0        pure interactions of order D: s = sum_t w_t prod_{j in S_t} sign(z_j - median_j) over K / D disjoint sets of
                          D criteria (w ~ N(0, 1)). D = 1 is additive in the signs; no term of order below D is present for D >= 2.
Every planted label is y* = 1[s + sigma e > threshold]: sigma is set so that the AUC of s for y* equals the task's real AUC on these
rows and the positive share equals the real share. The real AUC is the full model's: measured on these rows where its scores are on
this machine, otherwise the registered held-out AUC of the full model of record (tasks2 registry), and never below the articulated
model's AUC. (BBC most-read was staged on 2026-12-13 with the articulated model's AUC, .755, and keeps that target for all its rules.)
The AUC of s (the ceiling) is stored; a rule whose ceiling cannot reach the target is kept and flagged (ceiling_short).

Per label set and fold: data.csv (id, text, judgement, group), split/{train, eval, test}.csv (text, judgement, group, row_id).
test = the fold's held-out rows; eval = 10% of all rows taken from the other folds (whole groups where the task has 50 or more
groups, as for BBC; single rows by hash otherwise, since a group can then be a fifth of the task); train = the rest.
Existing fold directories are never rewritten; labels.npz is replaced by a superset (the old file goes to _stale/).

    python3 planted_control_stage_all_20261214.py --task T --labels real,linear_k16_d0 [--dry]
    -> planted_control/<task>/{labels.npz, stage_meta.json, <label set>/fold<k>/...}
"""
import argparse, csv, hashlib, json, re, sys, time
import numpy as np
import mv_common_20261213 as C
import planted_rule_floor_20261213 as PR

csv.field_size_limit(10 ** 9)
H = lambda s: int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)


def frame(task):
    """ids, y (1 = preferred), groups, bank, family, nV, T_E (full-model probability on the rows, or None), split directory"""
    import tasks2 as T2
    if task not in T2.REG:                                 # first-wave task: the fusion frame, as ladder_ext.load reads it
        import select_ext as SE
        meta, ids, y, groups, bank, _n, _F2 = SE.real_frame(task); d = C.frame(task); assert d["bank"].shape == bank.shape and (d["y"] == y).all()
        return dict(ids=ids, y=y, groups=groups, bank=bank, family=meta["family"], nV=int(d["nV"]), T_E=d["T_E"], split=None, flip=False, maxlen_record=1024,
                    src="select_ext.real_frame + ladder_ext.load", reg_auc=None if meta.get("T_ledger") is None else float(meta["T_ledger"]))
    T = T2.get(task); fr = T["frame"](); ids = [str(i) for i in fr["ids"]]; flip = bool(T.get("flip"))
    y0 = np.asarray(fr["y"]).astype(int); y = 1 - y0 if flip else y0; bank = np.asarray(fr["bank"], float); groups = np.asarray(fr["groups"]).astype(str)
    nV = None; T_E = None; src = "tasks2 frame"
    try:                                                   # the pool loader also carries the full model's scores and the V block's width
        d = C.frame(task); assert d["bank"].shape == bank.shape and (d["y"] == y).all(); nV = d["nV"]; T_E = d["T_E"]; src = "ladder_ext.load"
    except Exception as ex:
        bl = fr.get("blocks") or []
        if bl and str(bl[0][0]).upper().startswith("V") and bl[0][1] is not None: nV = int(bl[0][1])
        src = f"tasks2 frame (ladder_ext.load: {type(ex).__name__})"
    assert nV is not None, f"{task}: width of the V block unknown"
    md = T["dense"][0]; run = C.REPO / (md if isinstance(md, str) else md[0]); run = run.parent if run.name in ("best_model", "final_model") else run
    reg = T["dense"][2] if len(T["dense"]) > 2 and T["dense"][2] is not None else None
    return dict(ids=ids, y=y, groups=groups, bank=bank, family=fr["family"], nV=int(nV), T_E=T_E, split=run.parent / "split", flip=flip, maxlen_record=T["dense"][1], src=src, reg_auc=None if reg is None else float(reg))


def texts(split, ids, task):
    """the full model's input for every row: the dense split files where they hold the frame's rows, else the fusion frame's stored texts"""
    import gzip, pandas as pd
    fs = [split / f for f in ("eval.csv", "test.csv", "train.csv") if (split / f).exists()] if split is not None else []
    if fs and len(set(ids)) == len(ids):
        D = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in fs], ignore_index=True); want = set(ids)
        for c in ("row_id", "id", "did") + tuple(D.columns):
            if c in D.columns and c != "text" and want <= set(D[c]):
                D = D.drop_duplicates(c).set_index(c); return D.loc[ids, "text"].astype(str).values, f"split column '{c}'"
    f = C.TD / "fusion" / "t0_rows" / f"{task}.texts.jsonl.gz"; assert f.exists(), f"{task}: texts of the frame's rows are neither under {split} nor in fusion/t0_rows"
    R = [json.loads(l) for l in gzip.open(f, "rt")]; assert [str(r["id"]) if "id" in r else r["uid"].split("|", 1)[1] for r in R] == ids, f"{task}: fusion/t0_rows texts are not in the frame's row order"
    return np.array([str(r["text"]) for r in R]), "fusion/t0_rows texts (row order)"


def uniq(ids):
    """row keys: a repeated id gets a suffix (peer_verdict's ids are text prefixes and repeat)"""
    seen = {}; out = []
    for i in ids:
        k = seen.get(i, 0); seen[i] = k + 1; out.append(i if k == 0 else f"{i}#dup{k}")
    return out


def finish(s, target, share, rng):
    """planted_rule_floor_20261213.plant from the score on: standardize, noise, bisection on sigma"""
    from sklearn.metrics import roc_auc_score
    s = (s - s.mean()) / (s.std() + 1e-12); e = rng.standard_normal(len(s))

    def lab(sig):
        v = s + sig * e; return (v > np.quantile(v, 1 - share)).astype(int)
    lo, hi = 0.0, 50.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if roc_auc_score(lab(mid), s) > target: lo = mid
        else: hi = mid
    y = lab((lo + hi) / 2); return s, y, (lo + hi) / 2, float(roc_auc_score(y, s))


def rules(task, Z, crit, target, share, want):
    """label-set name -> dict(y, s, cols, sigma, ceiling, family, k, order)"""
    L = {}; rng = np.random.default_rng(H(f"planted|{task}"))                 # the generator of planted_rule_floor_20261213.one
    for family in PR.FAMILIES:
        for k in PR.KS:
            if k > len(crit): continue
            for r in range(PR.N_DRAW):
                cols = np.sort(rng.choice(crit, k, replace=False)); s, ys, sig, ceil = PR.plant(Z, cols, family, target, share, rng); name = f"{family}_k{k}_d{r}"
                if name in want: L[name] = dict(y=ys, s=s, cols=cols, sigma=sig, ceiling=ceil, family=family, k=k, order=1 if family == "linear" else 2)
    for name in want:
        if name in L or name == "real": continue
        m_ = re.fullmatch(r"(linear|inter(\d+))_k(\d+)_d(\d+)", name); assert m_, f"unknown label set {name}"
        fam, D, k, r = m_.group(1), int(m_.group(2) or 1), int(m_.group(3)), int(m_.group(4)); assert k <= len(crit) and k % D == 0, (name, len(crit))
        g = np.random.default_rng(H(f"planted2|{task}|{name}")); cols = g.choice(crit, k, replace=False); X = Z[:, cols]
        if fam == "linear":
            s = X @ g.standard_normal(k)
        else:
            S = np.where(X > np.median(X, axis=0), 1.0, -1.0); w = g.standard_normal(k // D); s = sum(w[t] * np.prod(S[:, t * D:(t + 1) * D], axis=1) for t in range(k // D))
        s, ys, sig, ceil = finish(np.asarray(s, float), target, share, g)
        L[name] = dict(y=ys, s=s, cols=np.asarray(cols), sigma=sig, ceiling=ceil, family=fam if fam == "linear" else "interaction", k=k, order=D)
    return L


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--task", required=True); ap.add_argument("--labels", default="real,linear_k16_d0"); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(); task = a.task; want = [x for x in a.labels.split(",") if x]; t0 = time.time()
    from sklearn.metrics import roc_auc_score
    d = frame(task); ids, y, groups, bank, fam, nV = d["ids"], d["y"], d["groups"], d["bank"], d["family"], d["nV"]; n, p = bank.shape
    text, idcol = texts(d["split"], ids, task); ids = uniq(ids)
    fin = np.isfinite(bank); crit = [j for j in range(nV, p) if fin[:, j].mean() >= .5 and np.nanstd(bank[:, j]) > 1e-9]
    med = np.nanmedian(bank, axis=0); Z = np.where(fin, bank, med); Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-12)
    OUT = C.OUT / "planted_control" / task; old = np.load(OUT / "labels.npz", allow_pickle=True) if (OUT / "labels.npz").exists() else None
    meta = json.load(open(OUT / "stage_meta.json")) if (OUT / "stage_meta.json").exists() else None
    if meta is not None:                                   # the target of the first staging is the target of every later rule
        real_va, real_full, target = meta["real_va_auc"], meta["real_full_auc_record"], meta["target_auc"]; tsrc = meta.get("target_source", "first staging (planted_control_stage_20261213.py: full model on these rows where stored, else the articulated model)")
    else:
        real_va = float(roc_auc_score(y, C.fit_va_oof(bank, y, groups, fam, (0,))[0])); real_full = None if d["T_E"] is None else float(roc_auc_score(y, d["T_E"]))
        full_ref = real_full if real_full is not None else d["reg_auc"]; target = max(full_ref, real_va) if full_ref is not None else real_va
        tsrc = "articulated model on these rows" if target == real_va else ("full model on these rows" if real_full is not None else "registered held-out AUC of the full model of record (tasks2)")
    share = float(y.mean()); L = {"real": dict(y=y)} if "real" in want else {}; L.update(rules(task, Z, crit, target, share, set(want)))
    L1 = sys.modules["l1_mirror"]; folds = L1.outer_folds(n, groups, n_splits=5); fold = np.full(n, -1)
    for k, (tr, te) in enumerate(folds): fold[te] = k
    assert (fold >= 0).all()
    print(f"{task}: {n} rows, {p} columns ({nV} V, {len(crit)} criteria), {len(np.unique(groups))} groups, {len(folds)} folds, share {share:.3f}, family {fam}, frame from {d['src']}, texts from {idcol}, "
          f"real VA {real_va:.4f}, real full {real_full}, registered full {d['reg_auc']}, target {target:.4f} ({tsrc}); characters p50/p99/max {int(np.median([len(t) for t in text]))}/{int(np.percentile([len(t) for t in text], 99))}/{max(len(t) for t in text)}")
    for name, v in L.items():
        if name != "real": print("  %-22s order %d, %2d criteria, sigma %.3f, ceiling %.4f%s, share %.3f, agreement with real labels %.3f" % (name, v["order"], v["k"], v["sigma"], v["ceiling"], "  CEILING SHORT OF TARGET" if v["ceiling"] < target - .01 else "", v["y"].mean(), (v["y"] == y).mean()))
    if a.dry: return
    OUT.mkdir(parents=True, exist_ok=True); arr = dict(ids=np.array(ids), groups=groups, fold=fold, y_real=y)
    if old is not None:
        assert [str(i) for i in old["ids"]] == ids and (old["fold"] == fold).all() and (old["y_real"] == y).all(), "the stored frame differs from the one rebuilt now"
        for key in old.files:
            if key not in arr: arr[key] = old[key]
    for name, v in L.items():
        if name == "real": continue
        if f"y_{name}" in arr: assert (arr[f"y_{name}"] == v["y"]).all(), f"{name}: the stored labels differ from the ones rebuilt now"
        arr[f"y_{name}"] = v["y"]; arr[f"s_{name}"] = v["s"]; arr[f"cols_{name}"] = v["cols"]
    if old is not None:
        (OUT / "_stale").mkdir(exist_ok=True); (OUT / "labels.npz").rename(OUT / "_stale" / f"labels_{time.strftime('%Y%m%dT%H%M%S')}.npz")
    np.savez_compressed(OUT / "labels.npz", **arr)
    if meta is None:
        meta = dict(task=task, n_rows=int(n), n_groups=int(len(np.unique(groups))), share_positive=share, real_va_auc=real_va, real_full_auc_record=real_full, target_auc=target, label_sets={}, folds=[])
    meta.setdefault("target_source", tsrc); meta.setdefault("registered_full_auc", d["reg_auc"]); meta.setdefault("maxlen_record", d["maxlen_record"]); meta.setdefault("flip", d["flip"]); meta.setdefault("n_criteria", len(crit)); few = len(np.unique(groups)) < 50; meta.setdefault("eval_rows_by", "row hash" if few else "whole groups")
    for name, v in L.items():
        if name in meta["label_sets"]: continue
        meta["label_sets"][name] = dict(share=share) if name == "real" else dict(sigma=v["sigma"], ceiling=v["ceiling"], ceiling_short=bool(v["ceiling"] < target - .01), family=v["family"], k=int(v["k"]), order=int(v["order"]),
                                                                              columns=[int(c) for c in v["cols"]], share=float(v["y"].mean()), agreement_with_real_labels=float((v["y"] == y).mean()))
    fmeta = []
    for k, (tr, te) in enumerate(folds):
        if few:
            order = sorted(tr, key=lambda i: hashlib.sha256(f"evalrow|{task}|{k}|{ids[i]}".encode()).hexdigest()); m = int(round(.10 * n)); ev = np.array(sorted(order[:m])); trn = np.array(sorted(order[m:]))
        else:
            ug = sorted(np.unique(groups[tr]), key=lambda g: hashlib.sha256(f"eval|{task}|{k}|{g}".encode()).hexdigest()); ev_g = set(); cnt = 0
            for g in ug:
                if cnt >= .10 * n: break
                ev_g.add(g); cnt += int(np.sum(groups[tr] == g))
            ev = np.array([i for i in tr if groups[i] in ev_g]); trn = np.array([i for i in tr if groups[i] not in ev_g])
            assert not (set(groups[trn]) & set(groups[ev]))
        assert not (set(groups[trn]) & set(groups[te])) and not (set(groups[ev]) & set(groups[te])) and len(set(trn) | set(ev) | set(te)) == n
        fmeta.append(dict(fold=k, n_train=int(len(trn)), n_eval=int(len(ev)), n_test=int(len(te))))
        for name, v in L.items():
            D = OUT / name / f"fold{k}"
            if (D / "data.csv").exists(): continue
            (D / "split").mkdir(parents=True, exist_ok=True); yy = v["y"]
            for sp, ix in (("train", trn), ("eval", ev), ("test", te)):
                with open(D / "split" / f"{sp}.csv", "w", newline="") as f:
                    w = csv.writer(f); w.writerow(["text", "judgement", "group", "row_id"]); w.writerows([text[i], int(yy[i]), groups[i], ids[i]] for i in ix)
            with open(D / "data.csv", "w", newline="") as f:
                w = csv.writer(f); w.writerow(["id", "text", "judgement", "group"]); w.writerows([ids[i], text[i], int(yy[i]), groups[i]] for i in np.concatenate([trn, ev, te]))
    if not meta["folds"]: meta["folds"] = fmeta
    else: assert [(f["n_train"], f["n_eval"], f["n_test"]) for f in meta["folds"]] == [(f["n_train"], f["n_eval"], f["n_test"]) for f in fmeta], "fold sizes differ from the first staging"
    json.dump(meta, open(OUT / "stage_meta.json", "w"), indent=1); print("folds", [(f["n_train"], f["n_eval"], f["n_test"]) for f in fmeta], "| wrote", OUT, f"({round(time.time() - t0)} s)")


if __name__ == "__main__":
    main()
