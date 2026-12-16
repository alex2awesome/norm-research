#!/usr/bin/env python3
"""Judge-leakage check (measurement validity, 2026-12-13): per-criterion analysis of the judge sweep.

Worry: a strong judge applying a loosely worded criterion can bring in its own holistic judgment, so
part of the articulated model's accuracy would be the judge's knowledge and not the written criterion.
Test: a criterion whose record scores a much weaker judge reproduces is being applied as written.

Per task (bundle from judge_leakage_build_bundles.py; record judge Gemma-4-31B):
 1. per-criterion Spearman rho, record vs each alternative judge (rows joined by id, finite-both rows)
 2. weak-judge reproducibility = mean rho over the two smallest alternative judges of the task;
    any-judge reproducibility = mean rho over all alternatives
 3. VA refit on the RECORD scores with the head and grouped split of rob1e_readout_cells.oof_auc
    (its functions are imported and its stored all-criteria number is reproduced first):
    all criteria / top half / top quartile / bottom quartile dropped / rho >= .3, each against
    N random subsets of the same size; grouped bootstrap intervals
 4. per-criterion importance (univariate out-of-fold AUC; permutation importance in the full head)
    against reproducibility
 5. leakage bound = AUC(all) - AUC(reproducible only), net of the random-subset reference

CPU only; a fork pool of single-threaded workers (--procs, at most 16).  No model call of any kind.

Usage: python judge_leakage_analysis.py --bundle <npz> --code-dir <dir with rob1e_readout_cells.py>
                                        --out <dir> [--refs stored_refs.json] [--procs 16]
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.stats import rankdata, spearmanr  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

# parameter counts (billions) used ONLY to order the alternative judges from weakest to strongest
PARAMS_B = {"mistral7b": 7.25, "llama31_8b": 8.03, "gemma2_9b": 9.24, "phi4": 14.7, "qwen14b": 14.8,
            "llama31_70b": 70.6}
LABEL = {"mistral7b": "Mistral-7B-v0.3", "llama31_8b": "Llama-3.1-8B", "gemma2_9b": "gemma-2-9b",
         "phi4": "phi-4 (14B)", "qwen14b": "Qwen2.5-14B", "llama31_70b": "Llama-3.1-70B",
         "gemma4_record": "Gemma-4-31B second run (control)", "llama31_70btpl": "Llama-3.1-70B, own template",
         "mistral7btpl": "Mistral-7B, own template"}
# head the paper's judge-sweep table reports for the task's VA
PRIMARY_HEAD = {"jokes_community": "gbm", "nc_responded": "gbm", "cw": "lin", "mathse_bounty": "gbm",
                "so_bounty": "gbm"}
FAMILY1_GRID = [{"max_leaf_nodes": 15, "learning_rate": 0.06, "max_iter": 400},
                {"max_leaf_nodes": 31, "learning_rate": 0.06, "max_iter": 400}]
FAMILY1_SEED = 20260728  # readout_va_gemma.SEED

G = {}  # worker globals (set before the pool forks)
R = None  # rob1e_readout_cells
L = None  # closure_core


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------- basics ----
def auc_fast(y, s):
    r = rankdata(s)
    npos = int(y.sum())
    nneg = len(y) - npos
    return float((r[y == 1].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))


def folds_of(y, groups):
    n_groups = len(np.unique(groups))
    return list(GroupKFold(n_splits=min(5, n_groups)).split(np.zeros(len(y)), groups=groups))


def fit_fold(Xtr_raw, ytr):
    """One train fold of rob1e_readout_cells.oof_auc: clean_fit, linear head, GBM per seed."""
    keep, meds = L.clean_fit(Xtr_raw)
    Xtr = L.clean_apply(Xtr_raw, keep, meds)
    if Xtr.shape[1] == 0:
        return keep, meds, None, None
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    clf.fit(Xtr, ytr)
    gbs = []
    for s in R.SEEDS:
        m = HistGradientBoostingClassifier(early_stopping=True, validation_fraction=0.1,
                                           n_iter_no_change=20, random_state=s, **R.GBM)
        m.fit(Xtr, ytr)
        gbs.append(m)
    return keep, meds, clf, gbs


def oof_pred(X, y, groups):
    """rob1e_readout_cells.oof_auc, line for line, returning the out-of-fold predictions."""
    lin = np.zeros(len(y))
    gb = np.zeros((len(R.SEEDS), len(y)))
    for tr, te in folds_of(y, groups):
        keep, meds, clf, gbs = fit_fold(X[tr], y[tr])
        if clf is None:
            lin[te] = 0.5
            gb[:, te] = 0.5
            continue
        Xte = L.clean_apply(X[te], keep, meds)
        lin[te] = clf.predict_proba(Xte)[:, 1]
        for k, m in enumerate(gbs):
            gb[k, te] = m.predict_proba(Xte)[:, 1]
    return lin, gb


def build_X(frame, cols):
    A = G["A"][:, cols] if cols is not None else None
    if frame == "V":
        return G["V"]
    if frame == "A":
        return A
    return np.column_stack([G["V"], A])


# ------------------------------------------------------------------- jobs ----
def job_fit(a):
    key, frame, cols = a
    lin, gb = oof_pred(build_X(frame, cols), G["y"], G["groups"])
    return key, lin, gb


def job_repro(a):
    """The readout's own function, untouched (reproduction of its stored numbers)."""
    key, frame, cols = a
    return key, R.oof_auc(build_X(frame, cols), G["y"], G["groups"])


def job_uni(js):
    out = []
    for j in js:
        out.append((j, R.oof_auc(G["A"][:, [j]], G["y"], G["groups"], gbm=False)["lin"]))
    return out


def job_perm(a):
    """Permutation importance of each criterion inside the all-criteria VA head, one test fold."""
    fi, nrep = a
    y, groups, V, A = G["y"], G["groups"], G["V"], G["A"]
    X = np.column_stack([V, A])
    tr, te = folds_of(y, groups)[fi]
    keep, meds, clf, gbs = fit_fold(X[tr], y[tr])
    m = A.shape[1]
    base = np.zeros((1 + len(R.SEEDS), len(te)), dtype=np.float32)
    perm = np.zeros((m, nrep, 1 + len(R.SEEDS), len(te)), dtype=np.float32)
    if clf is None:
        base[:] = 0.5
        perm[:] = 0.5
        return fi, te, base, perm
    Xte = L.clean_apply(X[te], keep, meds)
    base[0] = clf.predict_proba(Xte)[:, 1]
    for k, mdl in enumerate(gbs):
        base[1 + k] = mdl.predict_proba(Xte)[:, 1]
    pos = {int(c): p for p, c in enumerate(keep)}
    nV = V.shape[1]
    for j in range(m):
        p = pos.get(nV + j)
        if p is None:  # column dropped by clean_fit in this fold: the head never saw it
            perm[j] = base[None, :, :]
            continue
        for r in range(nrep):
            rng = np.random.default_rng([20261213, fi, j, r])
            Xp = Xte.copy()
            Xp[:, p] = Xte[rng.permutation(len(te)), p]  # imputation is elementwise: same as permuting raw
            perm[j, r, 0] = clf.predict_proba(Xp)[:, 1]
            for k, mdl in enumerate(gbs):
                perm[j, r, 1 + k] = mdl.predict_proba(Xp)[:, 1]
    return fi, te, base, perm


def job_boot(keys):
    out = []
    for key in keys:
        out.append((key, boot_auc(G["preds"][key])))
    return out


def boot_auc(s, chunk=100):
    """AUC of score s under every grouped-bootstrap weight vector (exact, ties at half credit)."""
    y, WB = G["y"], G["WB"]
    n = len(y)
    order = np.argsort(s, kind="mergesort")
    ss, yy = s[order], y[order].astype(np.float64)
    newblk = np.r_[True, ss[1:] != ss[:-1]]
    starts = np.flatnonzero(newblk)
    blk = np.cumsum(newblk) - 1
    bstart, bend = starts[blk], np.r_[starts[1:], n][blk]
    out = np.empty(WB.shape[0])
    for c0 in range(0, WB.shape[0], chunk):
        W = WB[c0:c0 + chunk][:, order].astype(np.float64)
        Wp, Wn = W * yy, W * (1.0 - yy)
        C = np.concatenate([np.zeros((W.shape[0], 1)), np.cumsum(Wn, axis=1)], axis=1)
        below = C[:, bstart]
        U = (Wp * (below + 0.5 * (C[:, bend] - below))).sum(axis=1)
        out[c0:c0 + chunk] = U / (Wp.sum(axis=1) * Wn.sum(axis=1))
    return out


def job_family1(a):
    """Bounty tasks only: the stored number comes from the family-1 ladder as rob1_ensemble_judge.py
    ran it for its 'record' model (column-mean imputation of A over all rows, then per-fold median
    imputation with indicators; linear = liblinear LogReg; GBM grid picked on inner grouped folds)."""
    kind, seed = a
    y, groups = G["y"], G["groups"]
    A = G["A_ungated"].astype(float).copy()
    mu = np.nanmean(A, axis=0)
    bad = np.isnan(A)
    A[bad] = np.take(mu, np.where(bad)[1])
    M = np.column_stack([G["V"], A])
    folds = folds_of(y, groups)
    oof = np.zeros(len(y))
    if kind == "lin":
        for tr, te in folds:
            pipe = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                                 LogisticRegression(C=1.0, solver="liblinear", max_iter=2000,
                                                    random_state=FAMILY1_SEED))
            pipe.fit(M[tr], y[tr])
            oof[te] = pipe.predict_proba(M[te])[:, 1]
        return kind, seed, oof

    def gbm(params):
        return HistGradientBoostingClassifier(early_stopping=True, validation_fraction=0.1,
                                              n_iter_no_change=20, random_state=seed, **params)
    for tr, te in folds:
        imp = SimpleImputer(strategy="median", add_indicator=True)
        Xtr, Xte = imp.fit_transform(M[tr]), imp.transform(M[te])
        gtr = groups[tr]
        inner = list(GroupKFold(n_splits=min(3, len(np.unique(gtr)))).split(np.zeros(len(tr)), groups=gtr))
        scores = []
        for params in FAMILY1_GRID:
            aucs = []
            for itr, ite in inner:
                m = gbm(params)
                m.fit(Xtr[itr], y[tr][itr])
                aucs.append(roc_auc_score(y[tr][ite], m.predict_proba(Xtr[ite])[:, 1]))
            scores.append(float(np.mean(aucs)))
        m = gbm(FAMILY1_GRID[int(np.argmax(scores))])
        m.fit(Xtr, y[tr])
        oof[te] = m.predict_proba(Xte)[:, 1]
    return kind, seed, oof


def run_pool(fn, jobs, procs, tag):
    res, t0 = [], time.time()
    if not jobs:
        return res
    with ProcessPoolExecutor(max_workers=min(procs, len(jobs)), mp_context=mp.get_context("fork")) as ex:
        futs = [ex.submit(fn, j) for j in jobs]
        for k, f in enumerate(as_completed(futs)):
            res.append(f.result())
            if (k + 1) % max(1, len(jobs) // 8) == 0 or k + 1 == len(jobs):
                log(f"  [{tag}] {k + 1}/{len(jobs)} ({time.time() - t0:.0f}s)")
    return res


# ---------------------------------------------------------------- helpers ----
def spearman_col(xa, xb):
    """Convention of rob1e_readout_cells.spearman_cols: finite-both rows, > 50 of them, both non-constant."""
    ok = np.isfinite(xa) & np.isfinite(xb)
    if ok.sum() > 50 and np.std(xa[ok]) > 0 and np.std(xb[ok]) > 0:
        return float(spearmanr(xa[ok], xb[ok]).statistic), int(ok.sum())
    return float("nan"), int(ok.sum())


def dist(v):
    v = np.asarray(v, float)
    return {"n": int(len(v)), "median": float(np.median(v)), "q25": float(np.percentile(v, 25)),
            "q75": float(np.percentile(v, 75)), "mean": float(np.mean(v)),
            "share_below_0.3": float(np.mean(v < 0.3)), "share_below_0.5": float(np.mean(v < 0.5))}


def ci(v):
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def spearman_ci(a, b, n_boot=2000, seed=7):
    a, b = np.asarray(a, float), np.asarray(b, float)
    rho = float(spearmanr(a, b).statistic)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(a), len(a))
        if np.std(a[i]) == 0 or np.std(b[i]) == 0:
            continue
        bs.append(spearmanr(a[i], b[i]).statistic)
    return {"rho": rho, "ci95": ci(bs), "n": int(len(a))}


def partial_spearman_ci(a, b, c, n_boot=2000, seed=7):
    """Spearman of a and b after removing rank(c) linearly from both ranks."""
    def one(a, b, c):
        ra, rb, rc = rankdata(a), rankdata(b), rankdata(c)
        Z = np.column_stack([np.ones(len(rc)), rc])
        ea = ra - Z @ np.linalg.lstsq(Z, ra, rcond=None)[0]
        eb = rb - Z @ np.linalg.lstsq(Z, rb, rcond=None)[0]
        if np.std(ea) == 0 or np.std(eb) == 0:
            return np.nan
        return float(np.corrcoef(ea, eb)[0, 1])
    a, b, c = (np.asarray(x, float) for x in (a, b, c))
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(a), len(a))
        v = one(a[i], b[i], c[i])
        if np.isfinite(v):
            bs.append(v)
    return {"rho": one(a, b, c), "ci95": ci(bs), "n": int(len(a))}


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------- main ----
def main():
    global R, L
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--code-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--refs", default=None)
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--n-rand", type=int, default=30)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-perm", type=int, default=5)
    ap.add_argument("--suffix", default="")
    a = ap.parse_args()
    assert a.procs <= 16
    sys.path.insert(0, a.code_dir)
    import rob1e_readout_cells as _R
    R = _R
    L = _R.L

    z = np.load(a.bundle, allow_pickle=True)
    task = str(z["task"])
    info = json.loads(str(z["info"]))
    out_json = Path(a.out) / f"judge_leakage_{task}{a.suffix}.json"
    out_npz = Path(a.out) / f"judge_leakage_{task}{a.suffix}_oof.npz"
    for p in (out_json, out_npz):
        if p.exists():
            raise SystemExit(f"refusing to overwrite {p}")
    y = z["y"].astype(int)
    groups = np.array([str(g) for g in z["groups"]], dtype=object)
    V, A_rec = z["V"].astype(float), z["A_rec"].astype(float)
    A_rec = np.where(np.isfinite(A_rec), A_rec, np.nan)
    names, blocks = [str(s) for s in z["a_names"]], [str(s) for s in z["a_block"]]
    tags = [str(t) for t in z["judge_tags"]]
    n = len(y)
    log(f"[{task}] n={n} groups={len(np.unique(groups))} pos={y.mean():.3f} V={V.shape[1]} "
        f"A={A_rec.shape[1]} judges={tags}")

    # ---- criterion universe: the record columns that pass the readout's collapse gate
    keep = R.gate_columns(A_rec)
    A = A_rec[:, keep]
    m = A.shape[1]
    names_g, blocks_g = [names[j] for j in keep], [blocks[j] for j in keep]
    log(f"[{task}] collapse gate keeps {m}/{A_rec.shape[1]} record criteria")

    # ---- 1. per-criterion Spearman, record vs each judge
    rho, nboth = {}, {}
    for t in tags:
        Aj = z[f"A_{t}"].astype(float)
        Aj = np.where(np.isfinite(Aj), Aj, np.nan)[:, keep]
        rr = [spearman_col(A[:, j], Aj[:, j]) for j in range(m)]
        rho[t] = np.array([r[0] for r in rr])
        nboth[t] = np.array([r[1] for r in rr])
    alts = sorted([t for t in tags if t in PARAMS_B], key=lambda t: PARAMS_B[t])
    extra = [t for t in tags if t not in PARAMS_B]  # control rerun / own-template reruns: reported, not used
    weak = alts[:2]
    weak_alt = [alts[0], alts[2]] if len(alts) >= 3 else None
    # a criterion the alternative judge scores as a constant (or answers on <= 50 common rows) is
    # counted as not reproduced: rho := 0
    rho0 = {t: np.where(np.isfinite(rho[t]), rho[t], 0.0) for t in tags}
    r_weak = np.mean([rho0[t] for t in weak], axis=0)
    r_any = np.mean([rho0[t] for t in alts], axis=0)
    r_weak_alt = np.mean([rho0[t] for t in weak_alt], axis=0) if weak_alt else None
    task1 = {t: dict(dist(rho0[t]), n_undefined_set_to_0=int((~np.isfinite(rho[t])).sum()),
                     label=LABEL.get(t, t), role=("alternative" if t in alts else "reported only"),
                     params_B=PARAMS_B.get(t)) for t in tags}
    for t in tags:
        log(f"  rho vs {t:16s} median {task1[t]['median']:.3f} IQR [{task1[t]['q25']:.3f},{task1[t]['q75']:.3f}] "
            f"<.3 {task1[t]['share_below_0.3']:.2f} <.5 {task1[t]['share_below_0.5']:.2f} "
            f"undefined {task1[t]['n_undefined_set_to_0']}")
    task2 = {"weak_judges": weak, "all_alternatives": alts, "weak": dist(r_weak), "any": dist(r_any),
             "spearman_weak_vs_any": float(spearmanr(r_weak, r_any).statistic)}
    log(f"  weak judges {weak}: median {task2['weak']['median']:.3f}; any ({len(alts)} judges) "
        f"median {task2['any']['median']:.3f}")

    # ---- selections
    order = np.argsort(-r_weak, kind="stable")
    k_half, k_q = int(np.ceil(m / 2)), int(round(m / 4))
    sets = {"a_all": np.arange(m),
            "b_top_half": np.sort(order[:k_half]),
            "c_top_quartile": np.sort(order[:k_q]),
            "d_drop_bottom_quartile": np.sort(order[:m - k_q]),
            "g_bottom_half": np.sort(order[k_half:])}
    ge3 = np.flatnonzero(r_weak >= 0.3)
    if 3 <= len(ge3) <= m - 3:
        sets["f_rho_ge_0.3"] = ge3
    matched = [v for v in ("b_top_half", "c_top_quartile", "d_drop_bottom_quartile", "f_rho_ge_0.3") if v in sets]
    rng = np.random.default_rng([20261213, int(hashlib.md5(task.encode()).hexdigest()[:8], 16)])
    rand = {v: [np.sort(rng.choice(m, size=len(sets[v]), replace=False)) for _ in range(a.n_rand)]
            for v in matched}
    if weak_alt:
        o2 = np.argsort(-r_weak_alt, kind="stable")[:k_half]
        task2["sensitivity_second_weak_judge"] = {
            "alt_pair": weak_alt, "spearman_with_primary": float(spearmanr(r_weak, r_weak_alt).statistic),
            "top_half_jaccard": float(len(set(o2) & set(sets["b_top_half"])) / len(set(o2) | set(sets["b_top_half"])))}

    # ---- pool stage 1: fits, reproduction, univariate, permutation, family-1
    G.update(y=y, groups=groups, V=V, A=A, A_ungated=A_rec)
    fit_jobs = [("V", "V", None)]
    for frame in ("VA", "A"):
        for v, cols in sets.items():
            fit_jobs.append((f"{frame}|{v}", frame, cols))
        for v in matched:
            for r, cols in enumerate(rand[v]):
                fit_jobs.append((f"{frame}|rand:{v}:{r}", frame, cols))
    t0 = time.time()
    repro = dict(run_pool(job_repro, [("V", "V", None), ("A", "A", sets["a_all"]), ("VA", "VA", sets["a_all"])],
                          a.procs, "reproduce stored"))
    fam1 = run_pool(job_family1, [("lin", 0)] + [("gbm", s) for s in (0, 1, 2)], a.procs, "family-1") \
        if task in ("mathse_bounty", "so_bounty") else []
    fits = run_pool(job_fit, fit_jobs, a.procs, "fits")
    preds = {}
    for key, lin, gb in fits:
        preds[key + "|lin"] = lin
        for k in range(gb.shape[0]):
            preds[f"{key}|gbm{k}"] = gb[k]
    uni = {}
    for chunk in run_pool(job_uni, [list(c) for c in np.array_split(np.arange(m), min(m, a.procs * 2))],
                          a.procs, "univariate"):
        uni.update(dict(chunk))
    uni_auc = np.array([uni[j] for j in range(m)])
    nf = len(folds_of(y, groups))
    perm_res = run_pool(job_perm, [(fi, a.n_perm) for fi in range(nf)], a.procs, "permutation")
    log(f"[{task}] fits done in {time.time() - t0:.0f}s")

    def point(key, head):
        if head == "lin":
            return float(roc_auc_score(y, preds[key + "|lin"]))
        return float(np.mean([roc_auc_score(y, preds[f"{key}|gbm{k}"]) for k in range(len(R.SEEDS))]))

    # reproduction: (i) my prediction-returning copy equals the readout's function exactly,
    # (ii) the readout's function against the stored number
    repro_out = {"own_copy_vs_readout_function_max_abs_diff": max(
        abs(point(k, h) - repro[fr][h]) for k, fr in (("V", "V"), ("A|a_all", "A"), ("VA|a_all", "VA"))
        for h in ("lin", "gbm"))}
    assert repro_out["own_copy_vs_readout_function_max_abs_diff"] < 1e-9, repro_out
    stored = {}
    if "stored_record_FULL" in info:  # jokes / N&C: rob1e_<task>_judges.json, record_sk3, FULL frame
        s = info["stored_record_FULL"]
        stored = {"V_gbm": s["V_gbm"], "V_lin": s["V_lin"], "A_lin": s["A_full_lin"], "A_gbm": s["A_full_gbm"],
                  "VA_lin": s["VA_full_lin"], "VA_gbm": s["VA_full_gbm"]}
        assert A_rec.shape[1] - m == info["stored_n_gated_out"], "collapse gate differs from the stored readout"
    elif "stored_record" in info:  # story upvotes: rob1e_cw_judges.json, gemma4_record
        s = info["stored_record"]
        stored = {k: s[k] for k in ("V_lin", "A_lin", "A_gbm", "VA_lin", "VA_gbm")}
    now = {f"{fr}_{h}": repro[fr][h] for fr in ("V", "A", "VA") for h in ("lin", "gbm")}
    repro_out.update({"stored_source": info.get("stored_readout"), "stored": stored, "recomputed": now,
                      "diff_recomputed_minus_stored": {k: round(now[k] - stored[k], 5) for k in stored if k in now}})
    refs = json.loads(Path(a.refs).read_text()) if a.refs else {}
    if fam1:
        lin_oof = [o for k, s, o in fam1 if k == "lin"][0]
        gb_oof = np.mean([o for k, s, o in fam1 if k == "gbm"], axis=0)
        f1 = {"VA_linear": float(roc_auc_score(y, lin_oof)), "VA_nl": float(roc_auc_score(y, gb_oof))}
        st = refs.get(task, {}).get("rob1_ensemble_judge_record", {})
        repro_out["family1_ladder"] = {
            "what": "the head behind the paper's VA for this task (rob1_ensemble_judge.py, model 'record'); "
                    "the rob1e head is used for every variant below",
            "recomputed": f1, "stored": st,
            "diff_recomputed_minus_stored": {k: round(f1[k] - st[k], 5) for k in f1 if k in st}}
    repro_out["paper_table"] = refs.get(task, {}).get("paper_table")
    f1d = repro_out["family1_ladder"]["diff_recomputed_minus_stored"] if "family1_ladder" in repro_out else None
    log(f"[{task}] reproduction (recomputed - stored): {json.dumps(repro_out['diff_recomputed_minus_stored'])} "
        f"family-1 ladder: {json.dumps(f1d)}")

    # ---- pool stage 2: grouped bootstrap of every prediction vector
    ug, gi = np.unique(groups, return_inverse=True)
    rngb = np.random.default_rng(20261213)
    WB = np.empty((a.n_boot, n), dtype=np.uint16)
    for b in range(a.n_boot):
        WB[b] = np.bincount(rngb.integers(0, len(ug), len(ug)), minlength=len(ug))[gi]
    G.update(preds=preds, WB=WB)
    # self-test of the weighted AUC against sklearn on one vector
    k0 = "VA|a_all|lin"
    assert abs(boot_auc(preds[k0])[0] - roc_auc_score(y, preds[k0], sample_weight=WB[0])) < 1e-9
    keys = sorted(preds)
    boot = {}
    for chunk in run_pool(job_boot, [list(c) for c in np.array_split(np.array(keys, dtype=object),
                                                                    min(len(keys), a.procs * 6))],
                          a.procs, "bootstrap"):
        boot.update(dict(chunk))

    def bvec(key, head):
        if head == "lin":
            return boot[key + "|lin"]
        return np.mean([boot[f"{key}|gbm{k}"] for k in range(len(R.SEEDS))], axis=0)

    # ---- 3 / 5: variants against matched random subsets
    task3 = {}
    for frame in ("VA", "A"):
        for head in ("lin", "gbm"):
            pa, ba = point(f"{frame}|a_all", head), bvec(f"{frame}|a_all", head)
            pv_, bv_ = point("V", head), bvec("V", head)
            res = {"V_alone": {"auc": pv_, "ci95": ci(bv_)},
                   "a_all": {"k": m, "auc": pa, "ci95": ci(ba),
                             "gain_over_V": pa - pv_, "gain_over_V_ci95": ci(ba - bv_)}}
            for v, cols in sets.items():
                if v == "a_all":
                    continue
                p, b = point(f"{frame}|{v}", head), bvec(f"{frame}|{v}", head)
                e = {"k": int(len(cols)), "auc": p, "ci95": ci(b),
                     "all_minus_variant": pa - p, "all_minus_variant_ci95": ci(ba - b)}
                if v in matched:
                    pr = np.array([point(f"{frame}|rand:{v}:{r}", head) for r in range(a.n_rand)])
                    br = np.mean([bvec(f"{frame}|rand:{v}:{r}", head) for r in range(a.n_rand)], axis=0)
                    mc_se = float(pr.std(ddof=1) / np.sqrt(len(pr)))
                    d, db = p - float(pr.mean()), b - br
                    half = 1.96 * float(np.sqrt(db.std(ddof=1) ** 2 + mc_se ** 2))
                    e.update({
                        "random_subsets": {"n": int(len(pr)), "mean": float(pr.mean()), "sd": float(pr.std(ddof=1)),
                                           "min": float(pr.min()), "max": float(pr.max())},
                        "all_minus_random_mean": pa - float(pr.mean()), "all_minus_random_mean_ci95": ci(ba - br),
                        "variant_minus_random_mean": d, "variant_minus_random_mean_ci95_boot": ci(db),
                        "variant_minus_random_mean_mc_se": mc_se,
                        "variant_minus_random_mean_ci95_boot_plus_mc": [d - half, d + half],
                        "share_of_random_subsets_at_or_above_variant": float(np.mean(pr >= p)),
                        # 5. leakage bound, net of the loss from simply having fewer criteria
                        "leakage_net": -d, "leakage_net_ci95_boot": [-x for x in ci(db)][::-1],
                        "leakage_net_ci95_boot_plus_mc": [-d - half, -d + half],
                        "leakage_net_as_share_of_gain_over_V": (-d / (pa - pv_)) if frame == "VA" and pa > pv_ else None})
                res[v] = e
            pt, pb = point(f"{frame}|b_top_half", head), point(f"{frame}|g_bottom_half", head)
            res["top_half_minus_bottom_half"] = {
                "diff": pt - pb,
                "ci95": ci(bvec(f"{frame}|b_top_half", head) - bvec(f"{frame}|g_bottom_half", head))}
            task3[f"{frame}_{head}"] = res
    ph = PRIMARY_HEAD.get(task, "gbm")
    for v in ("b_top_half", "c_top_quartile", "d_drop_bottom_quartile", "f_rho_ge_0.3"):
        if v in task3[f"VA_{ph}"]:
            e = task3[f"VA_{ph}"][v]
            log(f"  VA {ph} {v:24s} k={e['k']:3d} auc {e['auc']:.4f} all-variant {e['all_minus_variant']:+.4f} "
                f"rand {e['random_subsets']['mean']:.4f} net leakage {e['leakage_net']:+.4f} "
                f"{[round(x, 4) for x in e['leakage_net_ci95_boot_plus_mc']]}")

    # ---- 4. importance vs reproducibility
    nh = 1 + len(R.SEEDS)
    base_full = np.zeros((nh, n), dtype=np.float32)
    perm_full = np.zeros((m, a.n_perm, nh, n), dtype=np.float32)
    for fi, te, base, perm in perm_res:
        base_full[:, te] = base
        perm_full[:, :, :, te] = perm
    assert np.allclose(base_full[0], preds["VA|a_all|lin"], atol=1e-5), "permutation folds != fit folds"
    base_auc = [auc_fast(y, base_full[h]) for h in range(nh)]
    perm_lin, perm_gbm = np.zeros(m), np.zeros(m)
    for j in range(m):
        dl = [base_auc[0] - auc_fast(y, perm_full[j, r, 0]) for r in range(a.n_perm)]
        dg = [np.mean([base_auc[h] - auc_fast(y, perm_full[j, r, h]) for h in range(1, nh)])
              for r in range(a.n_perm)]
        perm_lin[j], perm_gbm[j] = float(np.mean(dl)), float(np.mean(dg))
    modal = np.array([np.unique(c[np.isfinite(c)], return_counts=True)[1].max() / np.isfinite(c).sum()
                      for c in A.T])
    task4 = {"n_criteria": m, "note": "importance = univariate OOF AUC (linear head of the readout, one "
             "criterion, no V) and permutation importance (drop in pooled OOF AUC when the criterion is "
             f"shuffled within each test fold, mean of {a.n_perm} shuffles) in the all-criteria VA head"}
    for iname, imp in (("univariate_auc", uni_auc), ("perm_gbm", perm_gbm), ("perm_lin", perm_lin)):
        for rname, rv in (("weak", r_weak), ("any", r_any)):
            task4[f"spearman_{iname}_vs_{rname}"] = spearman_ci(imp, rv)
            task4[f"partial_spearman_{iname}_vs_{rname}_given_record_modal_share"] = \
                partial_spearman_ci(imp, rv, modal)
    task4["spearman_weak_vs_record_modal_share"] = spearman_ci(r_weak, modal)
    for iname, imp in (("univariate_auc", uni_auc), ("perm_gbm", perm_gbm), ("perm_lin", perm_lin)):
        top = np.argsort(-imp, kind="stable")[:max(5, int(round(m / 10)))]
        posimp = np.clip(imp - (0.5 if iname == "univariate_auc" else 0.0), 0, None)
        bottom_half, bottom_q = np.zeros(m, bool), np.zeros(m, bool)
        bottom_half[sets["g_bottom_half"]] = True
        bottom_q[order[m - k_q:]] = True
        task4[f"top_decile_by_{iname}"] = {
            "k": int(len(top)), "mean_weak_reproducibility": float(r_weak[top].mean()),
            "all_criteria_mean_weak_reproducibility": float(r_weak.mean()),
            "share_in_bottom_half_of_reproducibility": float(bottom_half[top].mean()),
            "share_in_bottom_quartile_of_reproducibility": float(bottom_q[top].mean())}
        task4[f"share_of_positive_{iname}_on_bottom_half"] = float(posimp[bottom_half].sum() / posimp.sum()) \
            if posimp.sum() > 0 else None
        task4[f"share_of_positive_{iname}_on_bottom_quartile"] = float(posimp[bottom_q].sum() / posimp.sum()) \
            if posimp.sum() > 0 else None
    log(f"  importance vs weak reproducibility: uni {task4['spearman_univariate_auc_vs_weak']['rho']:+.3f} "
        f"{[round(x, 3) for x in task4['spearman_univariate_auc_vs_weak']['ci95']]} | perm gbm "
        f"{task4['spearman_perm_gbm_vs_weak']['rho']:+.3f} "
        f"{[round(x, 3) for x in task4['spearman_perm_gbm_vs_weak']['ci95']]}")

    in_set = {v: set(int(i) for i in cols) for v, cols in sets.items()}
    per_crit = [{
        "criterion": names_g[j], "block": blocks_g[j],
        "rho": {t: (None if not np.isfinite(rho[t][j]) else round(float(rho[t][j]), 4)) for t in tags},
        "n_both": {t: int(nboth[t][j]) for t in tags},
        "weak_reproducibility": round(float(r_weak[j]), 4), "any_reproducibility": round(float(r_any[j]), 4),
        "record_modal_share": round(float(modal[j]), 4), "univariate_auc": round(float(uni_auc[j]), 4),
        "perm_importance_gbm": round(float(perm_gbm[j]), 5), "perm_importance_lin": round(float(perm_lin[j]), 5),
        "in": [v for v in sets if v != "a_all" and j in in_set[v]]} for j in range(m)]

    result = {
        "task": task, "n": n, "n_groups": int(len(ug)), "pos_rate": float(y.mean()),
        "n_V": int(V.shape[1]), "n_criteria_bank": int(A_rec.shape[1]), "n_criteria_after_gate": m,
        "frame": info.get("frame"), "group_column": info.get("group_column"), "sources": info.get("sources"),
        "record_judge": "google/gemma-4-31b-it", "primary_head": ph,
        "protocol": {
            "head": "rob1e_readout_cells.oof_auc: GroupKFold(5) out-of-fold; closure_core.clean_fit / "
                    "clean_apply on the train fold; linear = StandardScaler + LogReg(C=1, max_iter 2000); "
                    "GBM = HistGB(31 leaves, lr .06, 400 iters, early stop), AUC = mean over seeds 0,1,2",
            "criterion_universe": "record columns passing rob1e_readout_cells.gate_columns",
            "rho": "Spearman on rows finite under both judges; undefined (constant alternative column or "
                   "<= 50 common rows) set to 0 for reproducibility",
            "weak_judges_rule": "the two alternatives with the fewest parameters",
            "selections": {"b_top_half": "weak reproducibility at or above the median (top ceil(m/2) by rank)",
                           "c_top_quartile": "top round(m/4)", "d_drop_bottom_quartile": "all but bottom round(m/4)",
                           "f_rho_ge_0.3": "weak reproducibility >= .3 (absolute threshold; extra)",
                           "g_bottom_half": "complement of b (extra; no random reference of its own)"},
            "random_subsets": f"{a.n_rand} uniform subsets of the gated criteria per matched variant, same size",
            "bootstrap": f"{a.n_boot} resamples of groups with replacement; percentile 95% intervals on the "
                         "stored out-of-fold predictions (models are not refit inside the bootstrap); "
                         "boot_plus_mc adds the Monte Carlo error of the random-subset mean",
            "leakage_net": "[AUC(all) - AUC(selection)] - [AUC(all) - mean AUC(random subsets of that size)]"},
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__,
                     "sklearn": __import__("sklearn").__version__, "scipy": __import__("scipy").__version__},
        "code_md5": {"rob1e_readout_cells.py": md5(Path(a.code_dir) / "rob1e_readout_cells.py"),
                     "closure_core.py": md5(Path(L.__file__)), "judge_leakage_analysis.py": md5(__file__)},
        "reproduction": repro_out,
        "task1_rho_vs_record_by_judge": task1, "task2_reproducibility": task2,
        "task3_variants": task3, "task4_importance_vs_reproducibility": task4,
        "per_criterion": per_crit,
    }
    out_json.write_text(json.dumps(result, indent=1))
    keep_keys = [k for k in preds if "rand:" not in k]
    np.savez_compressed(out_npz, y=y, groups=groups, ids=z["ids"],
                        **{k.replace("|", "__"): preds[k].astype(np.float32) for k in keep_keys})
    log(f"[{task}] wrote {out_json} and {out_npz}")
    print("JUDGE_LEAKAGE_DONE", task, flush=True)


if __name__ == "__main__":
    main()
