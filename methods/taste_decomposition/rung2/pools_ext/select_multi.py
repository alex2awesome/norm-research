#!/usr/bin/env python3
"""select_ext.py for several tags of one task with ONE fit of the articulated model (2026-11-18, generator size ladder).

select_ext.py refits the task's articulated model for every tag, although the fit depends only on the task's human rows
(frame E) and the seeds: a candidate's score is the mean of the 5 fold models x 3 seeds applied to its own row, with the
imputation fitted on the training fold. So the candidates of several tags can be stacked and scored by the same fold
models; each row's score is what select_ext.py would give it. This script repeats select_ext.main() step by step (frame,
items, V block, judge blocks, block check against the adapter's rows) per tag, fits once, and writes for each tag the
same two files: select_scores_<task>__<tag>.csv and .report.json. A tag without scores on disk, or whose select file is
newer than its bank file, is skipped.

  python3 select_multi.py --task so_votes --tags "osize:qwen3b,llama3b,qwen7b,llama8bi;osize2:llama1b,gemma4b,gemma12b" [--force]
  Check against select_ext.py:  python3 select_multi.py --task <t> --tags "<tag>:<sources>" --compare   (writes nothing; prints the largest difference)
"""
from __future__ import annotations
import argparse, csv, json, sys, time
import numpy as np
import select_ext as SE
from select_ext import E, T2, TD, HERE
csv.field_size_limit(10 ** 9)


def frame(task):
    if task in T2.REG:
        T = T2.get(task); fr = T["frame"](); SE._mod(TD / "fusion/rung1_selection_regret.py", "ext_r1")
        y = (1 - np.asarray(fr["y"]).astype(int)) if T.get("flip") else np.asarray(fr["y"]).astype(int)
        return dict(second=True, T=T, fr=fr, family=fr["family"], ids_E=list(fr["ids"]), groups=np.asarray(fr["groups"]).astype(str), bank=np.asarray(fr["bank"], float), y=y)
    meta, ids_E, y, groups, bank, _names, _F2 = SE.real_frame(task)
    return dict(second=False, T={}, fr={}, family=meta["family"], ids_E=ids_E, groups=groups, bank=bank, y=y, pools={p["pool_id"]: p for p in json.load(open(HERE / f"pools_{task}.json"))["pools"]})


def load_tag(task, tag, sources, F):
    """items, candidate matrix, rows of E for the real items, block check -- as select_ext.main()"""
    items = E.load_items(task, sources.split(","))
    V = F["T"]["v"](items) if F["second"] else SE.v_block(task, items, F["pools"])
    z = np.load(HERE / f"bank_scores_{task}__{tag}.npz", allow_pickle=True)
    assert [str(s) for s in z["ids"]] == [it["id"] for it in items], f"candidate order drifted ({tag}: {len(z['ids'])} scored ids, {len(items)} items from --sources {sources})"
    Xb, Xm = np.asarray(z["X_base"], float), np.asarray(z["X_mined"], float)
    if task == "press_verdict": Xb = np.where(np.isnan(Xb), 0.5, Xb)
    mcols = [str(c) for c in z["mined_cols"]]; rounds = list(dict.fromkeys(c.split(":")[0] for c in mcols))
    if F["second"] and F["T"].get("fix_base"): Xb = F["T"]["fix_base"](Xb)
    if F["second"] and F["fr"].get("a_names"):
        bn = [str(n) for n in z["base_names"]]; Xb = Xb[:, [bn.index(n) for n in F["fr"]["a_names"]]]
    blocks = [("V", V), ("A_base", Xb)] + [(r, Xm[:, [i for i, c in enumerate(mcols) if c.startswith(r + ":")]]) for r in rounds]
    C = np.column_stack([b for _, b in blocks])
    if F["second"]:
        pos = {i: k for k, i in enumerate(F["ids_E"])}; key = {it["id"]: pos[it["id"]] for it in items if it["kind"] in ("real", "x") and it["id"] in pos}
    else:
        key = SE.pool_key(task, F["ids_E"], items)
    ridx = np.array([i for i, it in enumerate(items) if it["id"] in key]); eidx = np.array([key[items[i]["id"]] for i in ridx])
    chk, c0 = [], 0
    for nm, B in blocks:
        chk.append(SE.cmp_block(nm, B[ridx], F["bank"][eidx][:, c0:c0 + B.shape[1]])); c0 += B.shape[1]
    assert C.shape[1] == F["bank"].shape[1], (C.shape, F["bank"].shape)
    return dict(tag=tag, items=items, C=C, ridx=ridx, eidx=eidx, chk=chk)


def fit(F, C):
    """the fit of select_ext.main(): -> (out-of-fold score of the E rows, score of every row of C, per-seed OOF AUC)"""
    from sklearn.impute import SimpleImputer
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import roc_auc_score
    L1 = sys.modules["l1_mirror"]; capagg = sys.modules["capagg_taste_decomp"]; bank, y, groups = F["bank"], F["y"], F["groups"]
    if F["family"] == "clean_once":
        Xr, keep = capagg.clean_cols(bank); med = np.nanmedian(bank[:, keep], axis=0); Xc = np.where(np.isnan(C[:, keep]), med, C[:, keep])
    else:
        Xr, Xc = bank, C
    folds = L1.outer_folds(len(y), groups, n_splits=5); oof = np.zeros((3, len(y))); cand = np.zeros((3, len(folds), len(C))); aucs = []
    for s in (0, 1, 2):
        for k, (tr, te) in enumerate(folds):
            if F["family"] == "impute_perfold":
                imp = SimpleImputer(strategy="median", add_indicator=True); Xtr = imp.fit_transform(Xr[tr]); Xte = imp.transform(Xr[te]); Xcc = imp.transform(Xc)
            else:
                Xtr, Xte, Xcc = Xr[tr], Xr[te], Xc
            gtr = groups[tr]; inner = list(GroupKFold(n_splits=min(L1.N_INNER, len(np.unique(gtr)))).split(np.zeros(len(tr)), groups=gtr)); sc = []
            for params in L1.GRID:
                au = []
                for itr, ite in inner:
                    m = L1._fit_gbm(params, s); m.fit(Xtr[itr], y[tr][itr]); au.append(roc_auc_score(y[tr][ite], m.predict_proba(Xtr[ite])[:, 1]))
                sc.append(float(np.mean(au)))
            m = L1._fit_gbm(L1.GRID[int(np.argmax(sc))], s); m.fit(Xtr, y[tr])
            oof[s, te] = m.predict_proba(Xte)[:, 1]; cand[s, k] = m.predict_proba(Xcc)[:, 1]
        aucs.append(float(roc_auc_score(y, oof[s])))
    return oof.mean(0), cand.mean((0, 1)), aucs


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--task", required=True); ap.add_argument("--tags", required=True); ap.add_argument("--force", action="store_true"); ap.add_argument("--compare", action="store_true")
    a = ap.parse_args(); t0 = time.time(); todo = []
    for spec in filter(None, a.tags.split(";")):
        tag, src = spec.split(":", 1); fb, fd, fs = (HERE / f"bank_scores_{a.task}__{tag}.npz", HERE / f"dense_scores_{a.task}__{tag}.csv", HERE / f"select_scores_{a.task}__{tag}.csv")
        if not (fb.exists() and fd.exists()): print(f"[{a.task}] {tag}: no scores on disk, skipped", flush=True); continue
        if fs.exists() and fs.stat().st_mtime > fb.stat().st_mtime and not (a.force or a.compare): print(f"[{a.task}] {tag}: already applied", flush=True); continue
        todo.append((tag, src))
    if not todo: print(f"SELECT_MULTI_DONE {a.task} nothing to do"); return
    from sklearn.metrics import roc_auc_score
    F = frame(a.task); L = []
    for tag, src in todo:
        try: L.append(load_tag(a.task, tag, src, F))
        except AssertionError as e: print(f"[{a.task}] {tag}: SKIPPED, {str(e)[:200]}", flush=True)
    if not L: print(f"SELECT_MULTI_DONE {a.task} nothing loadable"); return
    VA_E, pred, aucs = fit(F, np.vstack([d["C"] for d in L])); c0 = 0
    for d in L:
        p = pred[c0:c0 + len(d["items"])].copy(); c0 += len(d["items"])
        for i, e in zip(d["ridx"], d["eidx"]): p[i] = VA_E[e]                                  # real pool items: their out-of-fold score
        if a.compare:
            old = {r["id"]: float(r["bank_score"]) for r in csv.DictReader(open(HERE / f"select_scores_{a.task}__{d['tag']}.csv"))}
            diff = np.array([abs(old[it["id"]] - float(s)) for it, s in zip(d["items"], p)]); print(f"[{a.task}] {d['tag']}: {len(diff)} rows, largest difference from select_ext.py {diff.max():.2e}", flush=True); continue
        with open(HERE / f"select_scores_{a.task}__{d['tag']}.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["id", "pool_id", "kind", "family", "condition", "bank_score"])
            for it, s in zip(d["items"], p): w.writerow([it["id"], it["pool_id"], it["kind"], it["family"], it["condition"], float(s)])
        rep = dict(task=a.task, family=F["family"], flipped_label=bool(F["second"] and F["T"].get("flip")), n_E=int(len(F["y"])), p=int(F["bank"].shape[1]), auc_VA_oof_E=float(roc_auc_score(F["y"], VA_E)),
                   n_items=len(d["items"]), n_real_matched=int(len(d["ridx"])), block_check=d["chk"], fitted_by="select_multi.py (one fit for several tags)", seed_aucs=aucs)
        json.dump(rep, open(HERE / f"select_scores_{a.task}__{d['tag']}.report.json", "w"), indent=1)
        worst = min((c["min_col_corr"] for c in d["chk"] if c.get("min_col_corr") is not None), default=None)
        print(f"[{a.task}] {d['tag']}: {len(d['items'])} items written; OOF AUC {rep['auc_VA_oof_E']:.4f}; real rows matched {len(d['ridx'])}; smallest block column correlation {worst}", flush=True)
    print(f"SELECT_MULTI_DONE {a.task} {[d['tag'] for d in L]} in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
