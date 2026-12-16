#!/usr/bin/env python3
"""Pool extension: the articulated model's score for every candidate and real pool item.

The task's articulated model is the paper's recipe (fusion/direction1_mirror.fit_arm: grouped 5-fold,
per-fold median imputation + indicators ["impute_perfold"] or one median-imputed cleaned matrix
["clean_once"], gradient-boosting grid pick on inner grouped folds, seeds 0-2) fitted on the real
held-out frame E. Real rows get their out-of-fold score, as in the paper. A candidate gets the mean
of the 5 fold models x 3 seeds, so no model is refitted on generated text.

Candidate matrix = [V hand-coded features | base-bank block | mined-round blocks], the adapter's
column order. --check compares the recomputed rows of the REAL pool items against the adapter's
stored rows, block by block (V can be checked before any judge scoring exists).

  python3 select_ext.py --task press_verdict [--check]      CPU
-> select_scores_<task>.csv, select_scores_<task>.report.json
"""
from __future__ import annotations

import argparse, csv, importlib.util, json, os, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; REPO = HERE.parents[3]; TD = REPO / "methods/taste_decomposition"; CL = TD / "closure"
sys.path.insert(0, str(HERE))
os.environ.setdefault("PRESS_A_CACHE", str(TD / "results/press_verdict_A_gemma_base.npz"))   # judge-of-record base block for press
import score_bank_ext as E  # noqa: E402
import tasks2 as T2  # noqa: E402


def _mod(path, alias, extra=()):
    for p in extra:
        sys.path.insert(0, str(p))
    spec = importlib.util.spec_from_file_location(alias, str(path)); m = importlib.util.module_from_spec(spec)
    sys.modules[alias] = m; spec.loader.exec_module(m); return m


def v_block(task, items, pools):
    if task == "hashtagwars_verdict":
        vf = _mod(REPO / "datasets/humor/hashtagwars/va/v_features.py", "vf_hw")
        return np.array([vf.vector(it["body"], pools[it["pool_id"]]["contest"]) for it in items], float)
    if task == "aops_curation":
        vf = _mod(REPO / "datasets/math/aops/va/v_features.py", "vf_aops")
        return np.array([vf.vector(it["body"]) for it in items], float)
    if task == "press_verdict":
        vf = _mod(TD / "press_verdict_v_features_recon.py", "vf_press", [TD])
        return vf.extract_features([it["text"] for it in items])[0]
    f = {"peer_verdict": REPO / "datasets/peer-review/vat_3y/score_va_gemma_3y.py", "nc_responded": REPO / "datasets/notice-and-comment/v4/aggregate_vat_nc.py"}[task]
    ns = E.names_from(f, ["NUMTOK", "SENT_RE", "KW", "v_features", "V_NAMES"])
    return np.array([[ns["v_features"](it["text"])[k] for k in ns["V_NAMES"]] for it in items], float)


def real_frame(task):
    """E rows in the master ledger's order, as in fusion/goodhart_v2_dump.py"""
    R1 = _mod(TD / "fusion/rung1_selection_regret.py", "ext_r1"); F2 = R1.F2
    try:
        meta, ids_E, y, groups, dense, _ = F2.load_E(task)
    except FileNotFoundError:
        zz = np.load(F2.ROWS / f"{task}.npz", allow_pickle=True); meta = json.loads((F2.ROWS / f"{task}.meta.json").read_text())
        ids_E = [str(i) for i in zz["ids"]]; y = zz["y"].astype(int); groups = np.array([str(g) for g in zz["groups"]], dtype=object)
    a = F2.F2C.ADAPTERS[task](); bank, _n, _j = F2.align(task, a, ids_E, y, groups)
    return meta, [str(i) for i in ids_E], np.asarray(y).astype(int), np.asarray(groups).astype(str), np.asarray(bank, float), list(a["bank_names"]), F2


def pool_key(task, ids_E, items):
    """item id -> row of E.  peer_verdict's ledger ids are positions, so match through the text."""
    if task != "peer_verdict":
        pos = {i: k for k, i in enumerate(ids_E)}
        return {it["id"]: pos[it["id"]] for it in items if it["kind"] == "real" and it["id"] in pos}
    import pandas as pd
    pop = pd.read_csv(CL / "peer_verdict_population.csv", dtype=str)
    pos = {i: k for k, i in enumerate(ids_E)}
    cand = [("i", pop.i), ("ntitle", pop.ntitle)]
    for nm, col in cand:
        hit = sum(c in pos for c in col)
        if hit > 100:
            m = {f"peer{i}": pos[c] for i, c in zip(pop.i, col) if c in pos}
            return {it["id"]: m[it["id"]] for it in items if it["kind"] == "real" and it["id"] in m}
    raise RuntimeError(f"peer_verdict: ledger ids match neither i nor ntitle; sample {ids_E[:3]}")


def cmp_block(name, C, R):
    both = ~np.isnan(C) & ~np.isnan(R); same_nan = float((np.isnan(C) == np.isnan(R)).mean())
    eq = float(np.isclose(C[both], R[both], atol=1e-6).mean()) if both.any() else float("nan")
    cors = [np.corrcoef(C[both[:, j], j], R[both[:, j], j])[0, 1] for j in range(C.shape[1]) if both[:, j].sum() > 5 and C[both[:, j], j].std() > 0 and R[both[:, j], j].std() > 0]
    return dict(block=name, cols=int(C.shape[1]), nan_pattern_agree=round(same_nan, 4), equal_frac=round(eq, 4),
                median_col_corr=round(float(np.median(cors)), 4) if cors else None, min_col_corr=round(float(np.min(cors)), 4) if cors else None)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--task", required=True); ap.add_argument("--sources", default="qwen14b,phi4,codex")
    ap.add_argument("--tag", default="open"); ap.add_argument("--check", action="store_true", help="only compare recomputed real rows with the adapter's rows")
    a = ap.parse_args()
    second = a.task in T2.REG
    if second:                                       # second-wave task: frame, features and label direction from the registry
        T = T2.get(a.task); fr = T["frame"](); _mod(TD / "fusion/rung1_selection_regret.py", "ext_r1")       # (loads l1_mirror / capagg)
        meta = dict(family=fr["family"]); ids_E = list(fr["ids"]); groups = np.asarray(fr["groups"]).astype(str); bank = np.asarray(fr["bank"], float)
        y = (1 - np.asarray(fr["y"]).astype(int)) if T.get("flip") else np.asarray(fr["y"]).astype(int); bank_names = [f"{n}({k})" for n, k in fr["blocks"]]
        items = E.load_items(a.task, a.sources.split(",")); V = T["v"](items)
    else:
        meta, ids_E, y, groups, bank, bank_names, F2 = real_frame(a.task)
        pools = {p["pool_id"]: p for p in json.load(open(HERE / f"pools_{a.task}.json"))["pools"]}
        items = E.load_items(a.task, a.sources.split(","))
        V = v_block(a.task, items, pools)
    zf = HERE / f"bank_scores_{a.task}__{a.tag}.npz"; have = zf.exists()
    if have:
        z = np.load(zf, allow_pickle=True); assert [str(s) for s in z["ids"]] == [it["id"] for it in items], "candidate order drifted"
        Xb, Xm = np.asarray(z["X_base"], float), np.asarray(z["X_mined"], float)
        if a.task == "press_verdict":
            Xb = np.where(np.isnan(Xb), 0.5, Xb)          # this task's bank fills inapplicable base cells with .5 (closure/press_verdict/cells.py)
        mcols = [str(c) for c in z["mined_cols"]]; rounds = list(dict.fromkeys(c.split(":")[0] for c in mcols))
        if second and T.get("fix_base"):
            Xb = T["fix_base"](Xb)                   # a task's stored convention for inapplicable cells
        if second and fr.get("a_names"):             # stored base block may omit collapsed criteria: keep the frame's columns, in its order
            bn = [str(n) for n in z["base_names"]]; Xb = Xb[:, [bn.index(n) for n in fr["a_names"]]]
        blocks = [("V", V), ("A_base", Xb)] + [(r, Xm[:, [i for i, c in enumerate(mcols) if c.startswith(r + ":")]]) for r in rounds]
    else:
        blocks = [("V", V)]
    C = np.column_stack([b for _, b in blocks])
    if second:
        pos = {i: k for k, i in enumerate(ids_E)}; key = {it["id"]: pos[it["id"]] for it in items if it["kind"] in ("real", "x") and it["id"] in pos}
    else:
        key = pool_key(a.task, ids_E, items)
    ridx = np.array([i for i, it in enumerate(items) if it["id"] in key]); eidx = np.array([key[items[i]["id"]] for i in ridx])
    print(f"[{a.task}] E rows {bank.shape}, family {meta['family']}, adapter blocks {bank_names}; candidates {C.shape}; real pool items matched to E: {len(ridx)}", flush=True)
    chk, c0 = [], 0
    for nm, B in blocks:
        chk.append(cmp_block(nm, B[ridx], bank[eidx][:, c0:c0 + B.shape[1]])); c0 += B.shape[1]; print("  ", chk[-1], flush=True)
    if a.check or not have:
        return
    assert C.shape[1] == bank.shape[1], (C.shape, bank.shape)
    L1 = sys.modules["l1_mirror"]; capagg = sys.modules["capagg_taste_decomp"]
    from sklearn.impute import SimpleImputer
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import roc_auc_score
    if meta["family"] == "clean_once":
        Xr, keep = capagg.clean_cols(bank); med = np.nanmedian(bank[:, keep], axis=0)
        Xc = np.where(np.isnan(C[:, keep]), med, C[:, keep])
    else:
        Xr, Xc = bank, C
    folds = L1.outer_folds(len(y), groups, n_splits=5); oof = np.zeros((3, len(y))); cand = np.zeros((3, len(folds), len(C)))
    for s in (0, 1, 2):
        for k, (tr, te) in enumerate(folds):
            if meta["family"] == "impute_perfold":
                imp = SimpleImputer(strategy="median", add_indicator=True); Xtr = imp.fit_transform(Xr[tr]); Xte = imp.transform(Xr[te]); Xcc = imp.transform(Xc)
            else:
                Xtr, Xte, Xcc = Xr[tr], Xr[te], Xc
            gtr = groups[tr]; inner = list(GroupKFold(n_splits=min(L1.N_INNER, len(np.unique(gtr)))).split(np.zeros(len(tr)), groups=gtr))
            sc = []
            for params in L1.GRID:
                au = []
                for itr, ite in inner:
                    m = L1._fit_gbm(params, s); m.fit(Xtr[itr], y[tr][itr]); au.append(roc_auc_score(y[tr][ite], m.predict_proba(Xtr[ite])[:, 1]))
                sc.append(float(np.mean(au)))
            m = L1._fit_gbm(L1.GRID[int(np.argmax(sc))], s); m.fit(Xtr, y[tr])
            oof[s, te] = m.predict_proba(Xte)[:, 1]; cand[s, k] = m.predict_proba(Xcc)[:, 1]
        print(f"  seed {s}: OOF AUC on E {roc_auc_score(y, oof[s]):.4f}", flush=True)
    VA_E = oof.mean(0); pred = cand.mean((0, 1))
    for i, e in zip(ridx, eidx):
        pred[i] = VA_E[e]                                   # real pool items: their out-of-fold score
    with open(HERE / f"select_scores_{a.task}__{a.tag}.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "pool_id", "kind", "family", "condition", "bank_score"])
        for it, sc_ in zip(items, pred):
            w.writerow([it["id"], it["pool_id"], it["kind"], it["family"], it["condition"], float(sc_)])
    rep = dict(task=a.task, family=meta["family"], flipped_label=bool(second and T2.get(a.task).get("flip")), n_E=int(len(y)), p=int(bank.shape[1]), auc_VA_oof_E=float(roc_auc_score(y, VA_E)),
               n_items=len(items), n_real_matched=int(len(ridx)), block_check=chk)
    json.dump(rep, open(HERE / f"select_scores_{a.task}__{a.tag}.report.json", "w"), indent=1); print("EXT_SELECT_DONE", json.dumps(rep)[:600], flush=True)


if __name__ == "__main__":
    main()
