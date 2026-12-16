#!/usr/bin/env python3
"""Criteria ladder for the tasks of the pool extension (the runs behind panels a and b of fig_goodhart; CPU only).

For each task: k criteria are drawn at random from its p bank columns, k = 4, 8, 16, 32, 64 (where k < p), three draws
each, as fusion/rung1_dose_response.py does for the first three tasks. For each draw
  VA_k    the articulated model refitted on those k columns (the fit of select_ext.py: nested grouped CV, same grid),
          scored on every candidate of the open-model pools
  VAT_k   the fused model of rung2/goodhart_v2_direction_regress.py: a boosted classifier on the k columns plus the dense
          model's score, fitted on the held-out human rows and scored on the candidates. Needs the dense model's
          predictions on those rows: the first five tasks carry them in the ledger; for registry tasks they are read from
          preds_eval.csv + preds_test.csv of the dense run when both are on this machine AND their labels line up with
          the frame's rows. Otherwise VAT_k is skipped for the task and the reason is recorded.
The full bank (k = p) is not refitted: its scores are select_scores_<task>__open.csv.

  python3 ladder_ext.py [--tasks t1,t2] [--workers 8] [--seeds 0]   -> ladder/ladder_<task>.npz, ladder/ladder_<task>.json
"""
import argparse, csv, hashlib, json, os, sys, time, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
K_LADDER, N_REPS, SRC, TAG = (4, 8, 16, 32, 64), 3, "qwen14b,phi4", "open"
OUT = HERE / "ladder"; OUT.mkdir(exist_ok=True)
csv.field_size_limit(10 ** 9)


def load(task):
    import select_ext as SE
    E, T2, TD, REPO = SE.E, SE.T2, SE.TD, SE.REPO
    second = task in T2.REG; note = ""
    if second:
        T = T2.get(task); fr = T["frame"](); SE._mod(TD / "fusion/rung1_selection_regret.py", "ext_r1")
        family = fr["family"]; ids_E = list(fr["ids"]); groups = np.asarray(fr["groups"]).astype(str); bank = np.asarray(fr["bank"], float)
        y0 = np.asarray(fr["y"]).astype(int); flip = bool(T.get("flip")); y = 1 - y0 if flip else y0
        items = E.load_items(task, SRC.split(",")); V = T["v"](items)
        md = T["dense"][0]; runs = [md] if isinstance(md, str) else list(md); TE = []
        for r in runs:
            run = REPO / r; run = run.parent if run.name in ("best_model", "final_model") else run
            fe, ft = run / "preds_eval.csv", run / "preds_test.csv"
            if not (fe.exists() and ft.exists()): note = "the dense model's held-out predictions are not on this machine"; TE = []; break
            pe, pt = (list(csv.DictReader(open(f))) for f in (fe, ft)); got = None
            for a_, b_ in ((pe, pt), (pt, pe)):
                lab = np.array([int(float(x["judgement"])) for x in a_ + b_])
                if len(lab) == len(y0) and (lab == y0).mean() > .999: got = np.array([float(x["prob"]) for x in a_ + b_])
            if got is None: note = f"held-out predictions do not line up with the frame ({len(pe)} + {len(pt)} rows against {len(y0)})"; TE = []; break
            TE.append(got)
        T_E = np.mean(TE, 0) if TE else None
    else:
        meta, ids_E, y, groups, bank, _names, F2 = SE.real_frame(task); family = meta["family"]; flip = False; fr = {}; T = {}
        pools = {p["pool_id"]: p for p in json.load(open(HERE / f"pools_{task}.json"))["pools"]}
        items = E.load_items(task, SRC.split(",")); V = SE.v_block(task, items, pools)
        try: T_E = np.asarray(F2.load_E(task)[4], float); assert len(T_E) == len(y)
        except Exception as e: T_E = None; note = f"no dense scores in the ledger ({type(e).__name__})"
    z = np.load(HERE / f"bank_scores_{task}__{TAG}.npz", allow_pickle=True); assert [str(s) for s in z["ids"]] == [it["id"] for it in items], "candidate order drifted"
    Xb, Xm = np.asarray(z["X_base"], float), np.asarray(z["X_mined"], float)
    if task == "press_verdict": Xb = np.where(np.isnan(Xb), 0.5, Xb)
    mcols = [str(c) for c in z["mined_cols"]]; rounds = list(dict.fromkeys(c.split(":")[0] for c in mcols))
    if second and T.get("fix_base"): Xb = T["fix_base"](Xb)
    if second and fr.get("a_names"):
        bn = [str(n) for n in z["base_names"]]; Xb = Xb[:, [bn.index(n) for n in fr["a_names"]]]
    C = np.column_stack([V, Xb] + [Xm[:, [i for i, c in enumerate(mcols) if c.startswith(r + ":")]] for r in rounds])
    assert C.shape[1] == bank.shape[1], (C.shape, bank.shape)
    d = {r["id"]: float(r["dense_prob"]) for r in csv.DictReader(open(HERE / f"dense_scores_{task}__{TAG}.csv"))}
    D = np.array([d.get(it["id"], np.nan) for it in items])
    if flip:
        D = 1 - D; T_E = None if T_E is None else 1 - T_E
    return dict(items=items, bank=bank, C=C, y=np.asarray(y).astype(int), groups=np.asarray(groups).astype(str), family=family, T_E=T_E, D=D, note=note, nV=int(V.shape[1]))


def fit_va(bank, C, y, groups, family, seeds):
    """select_ext.py's fit on a column subset -> (candidate scores, out-of-fold AUC on the human rows)"""
    from sklearn.impute import SimpleImputer
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import roc_auc_score
    L1 = sys.modules["l1_mirror"]; capagg = sys.modules["capagg_taste_decomp"]
    if family == "clean_once":
        Xr, keep = capagg.clean_cols(bank)
        if Xr.shape[1] == 0: return np.full(len(C), .5), .5
        med = np.nanmedian(bank[:, keep], axis=0); Xc = np.where(np.isnan(C[:, keep]), med, C[:, keep])
    else:
        Xr, Xc = bank, C
    folds = L1.outer_folds(len(y), groups, n_splits=5); oof = np.zeros((len(seeds), len(y))); cand = np.zeros((len(seeds), len(folds), len(C)))
    for si, s in enumerate(seeds):
        for k, (tr, te) in enumerate(folds):
            if family == "impute_perfold":
                imp = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True); Xtr = imp.fit_transform(Xr[tr]); Xte = imp.transform(Xr[te]); Xcc = imp.transform(Xc)
            else:
                Xtr, Xte, Xcc = Xr[tr], Xr[te], Xc
            gtr = groups[tr]; inner = list(GroupKFold(n_splits=min(L1.N_INNER, len(np.unique(gtr)))).split(np.zeros(len(tr)), groups=gtr)); sc = []
            for params in L1.GRID:
                au = []
                for itr, ite in inner:
                    m = L1._fit_gbm(params, s); m.fit(Xtr[itr], y[tr][itr]); au.append(roc_auc_score(y[tr][ite], m.predict_proba(Xtr[ite])[:, 1]))
                sc.append(float(np.mean(au)))
            m = L1._fit_gbm(L1.GRID[int(np.argmax(sc))], s); m.fit(Xtr, y[tr])
            oof[si, te] = m.predict_proba(Xte)[:, 1]; cand[si, k] = m.predict_proba(Xcc)[:, 1]
    return cand.mean((0, 1)), float(roc_auc_score(y, oof.mean(0)))


def run(args):
    task, seeds = args; f = OUT / f"ladder_{task}.npz"
    if f.exists(): return task, "exists", 0.0
    warnings.filterwarnings("ignore"); t0 = time.time()
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
        d = load(task); bank, C, y, groups = d["bank"], d["C"], d["y"], d["groups"]; p = bank.shape[1]
        rng = np.random.default_rng(int(hashlib.sha256(f"ladder-ext|{task}".encode()).hexdigest()[:8], 16))
        pts = [dict(k=k, rep=r, cols=np.sort(rng.choice(p, k, replace=False)).tolist()) for k in K_LADDER if k < p for r in range(N_REPS)]
        full = dict(k=p, rep=0, cols=list(range(p)))
        VA = np.full((len(C), len(pts)), np.nan); VAT = np.full((len(C), len(pts) + 1), np.nan)
        gbc = lambda: HistGradientBoostingClassifier(max_leaf_nodes=15, learning_rate=.06, max_iter=400, early_stopping=True, validation_fraction=.1, n_iter_no_change=20, random_state=0)
        for j, pt in enumerate(pts + [full]):
            cols = np.array(pt["cols"])
            if j < len(pts): VA[:, j], pt["auc_VA"] = fit_va(bank[:, cols], C[:, cols], y, groups, d["family"], seeds)
            if d["T_E"] is not None:
                VAT[:, j] = gbc().fit(np.column_stack([bank[:, cols], d["T_E"]]), y).predict_proba(np.column_stack([C[:, cols], d["D"]]))[:, 1]
        np.savez_compressed(OUT / f".ladder_{task}.tmp.npz", ids=np.array([it["id"] for it in d["items"]]), VA=VA, VAT=VAT); os.replace(OUT / f".ladder_{task}.tmp.npz", f)
        json.dump(dict(task=task, p=p, family=d["family"], n_E=int(len(y)), seeds=list(seeds), points=pts + [full], fused=d["T_E"] is not None, fused_note=d["note"], seconds=round(time.time() - t0)),
                  open(OUT / f"ladder_{task}.json", "w"))
        return task, f"done p={p} points={len(pts)} fused={'yes' if d['T_E'] is not None else 'no: ' + d['note']}", time.time() - t0
    except Exception as e:
        import traceback
        return task, "FAILED " + type(e).__name__ + ": " + str(e)[:160] + " | " + traceback.format_exc(limit=3).replace("\n", " / ")[-260:], time.time() - t0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--tasks", default=""); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--seeds", default="0")
    a = ap.parse_args()
    RES = HERE.parent.parent / "results" / "goodhart_v2"
    tasks = a.tasks.split(",") if a.tasks else [t for t in json.load(open(RES / "pool_plane_ext.json")) if (HERE / f"select_scores_{t}__{TAG}.csv").exists()]
    seeds = tuple(int(s) for s in a.seeds.split(","))
    print(f"{time.strftime('%H:%M:%S')} ladder for {len(tasks)} tasks, {a.workers} workers, seeds {seeds}", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        for task, msg, sec in ex.map(run, [(t, seeds) for t in tasks]):
            print(f"{time.strftime('%H:%M:%S')} {task:32s} {msg}  ({sec:.0f} s)", flush=True)
    print("LADDER_EXT_DONE", flush=True)
