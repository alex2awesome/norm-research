#!/usr/bin/env python3
"""Convergent validity on HUMAN text (2026-11-22, CPU): does the tacit measure of the preference plane agree, across tasks, with the
Figure 1 gap (VAT - VA of tab:master-results, typed from the Nature main.tex)?

Per task, on the human reference rows of the plane (criteria score = out-of-fold bank_score, full-model score = dense_prob, outcome label
from the task's frame as select_ext.py reads it):
  r            correlation of the two normal scores; 1 - r^2 = share of the full model's score that the criteria do not express
  auc_a/auc_d  outcome AUC of the criteria score and of the full-model score; plane gap = auc_d - auc_a
  auc_tau      outcome AUC of the tacit value tau (full-model score minus what the criteria score predicts): above .5 = the tacit part
               carries outcome signal that the criteria score does not
  gain_both    outcome AUC of a five-fold logistic model on both scores, minus auc_a
Across tasks: Spearman of each with the Figure 1 gap, bootstrap interval over tasks.
Sources of the human rows: 31 tasks = the reference rows of the plane files (select_scores_/dense_scores_, family "real", 150 to 400 rows);
ICLR accept/reject the same, its ids joined to the frame through peer_verdict_population.csv (as select_ext.pool_key does); Math.SE votes,
WritingPrompts upvotes and joke upvotes (no plane files in this folder) = all held-out human rows of results/goodhart_v2/<task>.npz
(fusion/goodhart_v2_dump.py: T = full-model score, VA = grouped out-of-fold criteria score), the human reference of their plane.
Cross-check printed at the end: the same measures on the dump rows for every task that has both sources.
  python3 human_plane_vs_fig1_gap_20261122.py -> ../../results/goodhart_v2/human_plane_vs_fig1_gap.json
"""
import csv, glob, json, os, sys, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); os.chdir(HERE)
from scipy.stats import spearmanr  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_predict  # noqa: E402
import select_ext as SE  # noqa: E402
import tasks2 as T2  # noqa: E402
from sizes_readout_lib import VP  # noqa: E402
RES = HERE.parents[1] / "results" / "goodhart_v2"; PART = os.environ.get("HP_PART", ""); OUT = RES / f"human_plane_vs_fig1_gap{PART}.json"   # HP_PART: one worker's part file; HP_MERGE=1: read all parts, summarise
# task key -> (VA, +mined or None, T or None, VAT or None), typed from tab:master-results on 2026-11-22 (same values as fig1_gap_vs_generated_20261122.py)
M = {"code_v3": (.631, .638, None, .692), "so_accepted": (.733, None, .743, .764), "compet_editorial": (.734, None, .724, .737), "so_bounty": (.787, None, .804, .811),
     "so_votes": (.710, None, .723, .728), "mathse_accepted_verdict": (.632, .618, .644, .630), "aops_curation": (.771, .772, .781, .785), "mathse_bounty": (.714, None, .733, .738),
     "mathse": (.611, .640, .654, .688), "nc_responded": (.775, .791, .817, .832), "nc_outcome": (.612, .616, .624, .636), "peer_verdict": (.654, .668, .777, .747),
     "peer_curation": (.529, .589, .594, .639), "peer_revealed": (.655, .724, .884, .888), "press_verdict": (.658, .749, .774, .750), "homepage_curation_storygrouped": (.729, None, .740, .740),
     "bbc_mostread": (.737, .778, .823, .817), "journalism_tweets": (.600, None, .643, .646), "kindle_scout": (.744, None, .744, .792), "cw_wigleaf_curation": (.605, None, .559, .593),
     "CW402": (.650, .665, .792, .790), "rr_community": (.632, None, .699, .698), "chandra_cw_v2": (.606, None, .889, .889), "jokes_removal_v2": (.904, None, .922, .923),
     "chandra_humor_v2": (.714, None, .816, .816), "hashtagwars_verdict": (.529, .703, .732, .706), "si_v2": (.601, None, .624, None), "jokes": (.689, .721, .747, .760)}
TASKS = sys.argv[1:] or [r["task"] for r in csv.DictReader(open(RES / "pool_plane_patterns.csv"))]


LEG = {"CW402": "cw_community", "jokes": "jokes_community", "mathse": "mathse_vote_score"}     # task key -> name of its held-out dump


def dump_rows(task):
    f = RES / f"{LEG.get(task, task)}.npz"
    if not f.exists(): return None
    z = np.load(f, allow_pickle=True); return z["y"].astype(int), z["VA"].astype(float), z["T"].astype(float)


def measures(y, A_, D_):
    a = VP.ecdf_z(A_, A_); zd = VP.ecdf_z(D_, D_); b = np.cov(a, zd)[0, 1] / a.var(); tau = zd - b * a; r = float(np.corrcoef(a, zd)[0, 1])
    X = np.c_[a, zd]; both = []
    for s in range(5):
        p = cross_val_predict(LogisticRegression(C=10.0), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=s), method="predict_proba")[:, 1]; both.append(roc_auc_score(y, p))
    return dict(n=int(len(y)), pos=float(y.mean()), r=r, auc_a=float(roc_auc_score(y, a)), auc_d=float(roc_auc_score(y, zd)), auc_tau=float(roc_auc_score(y, tau)), auc_both=float(np.mean(both)))


def labels(task):
    if task == "peer_verdict":                       # ledger ids are normalised titles; the plane's ids are peer<i> of the population file
        import pandas as pd
        _meta, ids_E, y, *_ = SE.real_frame(task); pos = {i: k for k, i in enumerate(map(str, ids_E))}; pop = pd.read_csv(SE.CL / "peer_verdict_population.csv", dtype=str)
        for col in (pop.i, pop.ntitle):
            if sum(c in pos for c in col) > 100: return {f"peer{i}": int(np.asarray(y)[pos[c]]) for i, c in zip(pop.i, col) if c in pos}
        raise RuntimeError("peer_verdict: ledger ids match neither i nor ntitle")
    if task in T2.REG:
        T = T2.get(task); fr = T["frame"](); y = np.asarray(fr["y"]).astype(int)
        return dict(zip(map(str, fr["ids"]), (1 - y) if T.get("flip") else y))
    _meta, ids_E, y, *_ = SE.real_frame(task); return dict(zip(map(str, ids_E), np.asarray(y).astype(int)))


def ref_scores(task):
    fs = sorted(glob.glob(f"select_scores_{task}__*.csv")); f = f"select_scores_{task}__open.csv" if f"select_scores_{task}__open.csv" in fs else (fs[0] if fs else None)
    if f is None or not os.path.exists(f.replace("select_scores_", "dense_scores_")): return None
    A = {r["id"]: float(r["bank_score"]) for r in csv.DictReader(open(f)) if r["family"] == "real"}       # human reference rows, as readout_ext.py (family "real")
    D = {r["id"]: float(r["dense_prob"]) for r in csv.DictReader(open(f.replace("select_scores_", "dense_scores_"))) if r["family"] == "real"}
    return A, D, f


res = json.load(open(OUT)) if OUT.exists() else {}; per = res.get("tasks", {})
if os.environ.get("HP_MERGE"):
    for pf in sorted(glob.glob(str(RES / "human_plane_vs_fig1_gap_part*.json"))): per.update(json.load(open(pf)).get("tasks", {}))
    TASKS = []
for t in TASKS:
    if t in per: continue
    try:
        if t in LEG:
            y, A_, D_ = dump_rows(t); per[t] = dict(measures(y, A_, D_), file=f"results/goodhart_v2/{LEG[t]}.npz (all held-out human rows)")
        else:
            sc = ref_scores(t)
            if sc is None: print(f"{t}: no reference score files", flush=True); continue
            A, D, f = sc; Y = labels(t); ids = [i for i in A if i in D and i in Y]
            if len(ids) < 100: print(f"{t}: {len(ids)} reference rows with a label (of {len(A)})", flush=True); continue
            y = np.array([Y[i] for i in ids]); A_ = np.array([A[i] for i in ids]); D_ = np.array([D[i] for i in ids])
            if t in T2.REG and T2.get(t).get("flip"): D_ = 1 - D_      # label 1 = removed: the full model is read as P(kept), as readout_ext.py does
            per[t] = dict(measures(y, A_, D_), file=f)
        r = per[t]["r"]
        e = per[t]; print(f"{t:32s} n {e['n']:4d} pos {e['pos']:.2f} r {r:.2f}  auc a {e['auc_a']:.3f} full {e['auc_d']:.3f} tau {e['auc_tau']:.3f} both {e['auc_both']:.3f}", flush=True)
        json.dump(dict(tasks=per), open(OUT, "w"), indent=1)
    except Exception as ex:  # one task's frame failing must not stop the rest
        print(f"{t}: FAILED {type(ex).__name__}: {str(ex)[:160]}", flush=True)

rng = np.random.default_rng(0); T = [t for t in per if t in M]; fig1 = np.array([(M[t][3] if M[t][3] is not None else M[t][2]) - M[t][0] for t in T])
vat = np.array([(M[t][3] if M[t][3] is not None else M[t][2]) for t in T]); rel = fig1 / (vat - .5)
meas = {"plane gap, auc_d - auc_a": [per[t]["auc_d"] - per[t]["auc_a"] for t in T], "tacit value's own outcome AUC minus .5": [per[t]["auc_tau"] - .5 for t in T],
        "gain from adding the full-model score to the criteria score": [per[t]["auc_both"] - per[t]["auc_a"] for t in T], "share of the full model's score not expressed, 1 - r^2": [1 - per[t]["r"] ** 2 for t in T],
        "level check: criteria AUC against VA": [per[t]["auc_a"] for t in T], "level check: full-model AUC against VAT": [per[t]["auc_d"] for t in T]}
summ = {}
print(f"\n{len(per)} tasks read, {len(T)} of them in the master table. Figure 1 gap mean {fig1.mean():.3f}; plane gap mean {np.mean(meas['plane gap, auc_d - auc_a']):.3f}; tau AUC mean {np.mean([per[t]['auc_tau'] for t in T]):.3f}, above .5 in {sum(per[t]['auc_tau'] > .5 for t in T)} of {len(T)}")
for name, v in meas.items():
    v = np.array(v); x = {"level check: criteria AUC against VA": np.array([M[t][0] for t in T]), "level check: full-model AUC against VAT": vat}.get(name)
    for xn, xv in ((("its master-table value", x),) if x is not None else (("Figure 1 gap", fig1), ("relative gap", rel))):
        rho, p = spearmanr(xv, v); bs = []
        for _ in range(4000):
            i = rng.integers(0, len(T), len(T)); bs.append(spearmanr(xv[i], v[i])[0])
        lo, hi = np.nanpercentile(bs, [2.5, 97.5]); summ[f"{name} | {xn}"] = [round(float(rho), 3), round(float(lo), 3), round(float(hi), 3), round(float(p), 4), len(T)]
        print(f"  {name:62s} vs {xn:22s} rho {rho:+.2f} [{lo:+.2f}, {hi:+.2f}] p = {p:.3f}")
chk = {}                                                 # the same measures on all held-out rows of the dump, where a task has both sources
for t in per:
    if t in LEG or dump_rows(t) is None: continue
    chk[t] = measures(*dump_rows(t))
if chk:
    K = sorted(chk); g1 = np.array([per[t]["auc_d"] - per[t]["auc_a"] for t in K]); g2 = np.array([chk[t]["auc_d"] - chk[t]["auc_a"] for t in K])
    print(f"\ncross-check, {len(K)} tasks with both sources: plane gap on reference rows mean {g1.mean():+.3f}, on all held-out rows {g2.mean():+.3f}; Spearman {spearmanr(g1, g2)[0]:+.2f}, Pearson {np.corrcoef(g1, g2)[0, 1]:+.2f}, mean absolute difference {np.abs(g1 - g2).mean():.3f}")
    for t in K: print(f"  {t:32s} reference rows n {per[t]['n']:4d} gap {per[t]['auc_d'] - per[t]['auc_a']:+.3f} tau AUC {per[t]['auc_tau']:.3f} r {per[t]['r']:.2f} | all held-out n {chk[t]['n']:5d} gap {chk[t]['auc_d'] - chk[t]['auc_a']:+.3f} tau AUC {chk[t]['auc_tau']:.3f} r {chk[t]['r']:.2f}")
    KM = [t for t in T if t in chk or t in LEG]; v = np.array([(chk[t] if t in chk else per[t])["auc_d"] - (chk[t] if t in chk else per[t])["auc_a"] for t in KM]); x = np.array([fig1[T.index(t)] for t in KM])
    rho, p = spearmanr(x, v); print(f"  all-held-out plane gap against the Figure 1 gap, {len(KM)} tasks with a dump: rho {rho:+.2f} (p = {p:.3f}), Pearson {np.corrcoef(x, v)[0, 1]:+.2f}")
    summ["cross-check: all-held-out plane gap | Figure 1 gap"] = [round(float(rho), 3), round(float(p), 4), len(KM)]
json.dump(dict(tasks=per, master_table_tasks=T, fig1_gap=dict(zip(T, map(float, fig1))), spearman=summ, all_heldout_rows=chk), open(OUT, "w"), indent=1); print("wrote", OUT)
