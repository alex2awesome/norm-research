#!/usr/bin/env python3
"""Standard robustness battery (2026-09-11; bootstrap
resamples, sensitivity analyses and other standard robustness metrics).

Part A — every task with per-item out-of-fold scores on disk
  (results/*_va_oof.npz and *_oof.npz; caption-contest cells excluded, retired):
  for each arm (V, A, VA, VA_nl, T where present):
    bootstrap    2,000-draw grouped bootstrap AUC CI (groups resampled with
                 replacement; paired within draw for VA−V and T−VA)
    influence    leave-one-group-out: max |ΔAUC| over groups; number of groups
                 whose removal flips the sign of VA−V
    subsampling  AUC at 25 / 50 / 75 % of groups (30 draws each): mean and sd,
                 i.e. how fast the estimate stabilizes with data
    metric       Spearman ρ and within-group pairwise AUC as alternative
                 readouts of the same scores (ordering preserved?)
Part B — tasks with feature matrices on disk (math.SE bounty, SO bounty,
  creative writing ext): sensitivity of V / VA to
    fold seed     GroupKFold with 5 different shuffles
    head hyper    logistic C ∈ {.1, 1, 10}; GBM depth ∈ {2, 3, 4}, lr ∈ {.03, .06}
    imputation    mean vs median vs zero
Output: results/robustness_battery.json (+ per-cell JSONs). CPU only.
"""
import glob, json, os, sys, warnings
import numpy as np
from pathlib import Path
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent; RES = HERE / "results"; REPO = HERE.parents[1]
OUT = RES / "robustness_battery"; OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(20260911)
EXCLUDE = ("cap_", "caption", "chandra")   # captions retired; chandra macro-norm cells reported elsewhere

def auc(y, s):
    ok = np.isfinite(s)
    if ok.sum() < 10 or len(np.unique(y[ok])) < 2: return np.nan
    return roc_auc_score(y[ok], s[ok])

def group_boot(y, arms, g, B=2000):
    ug = np.unique(g); idx = {k: np.where(g == k)[0] for k in ug}
    draws = {a: [] for a in arms}; pairs = {}
    names = list(arms)
    for _ in range(B):
        pick = rng.choice(ug, len(ug), replace=True); ii = np.concatenate([idx[k] for k in pick])
        if len(np.unique(y[ii])) < 2: continue
        for a in names: draws[a].append(auc(y[ii], arms[a][ii]))
    ci = {a: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for a, v in draws.items()}
    for a, b in (("VA", "V"), ("T", "VA"), ("VAT", "VA"), ("A", "V")):
        if a in draws and b in draws:
            d = np.array(draws[a]) - np.array(draws[b]); pairs[f"{a}-{b}"] = [float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))]
    return ci, pairs

def influence(y, arms, g):
    ug = np.unique(g); base = {a: auc(y, s) for a, s in arms.items()}; out = {}
    if len(ug) > 3000: return {"note": f"{len(ug)} groups; LOGO skipped (bootstrap covers it)"}
    for a, s in arms.items():
        deltas = []
        for k in ug:
            m = g != k; deltas.append(auc(y[m], s[m]) - base[a])
        deltas = np.array(deltas); out[a] = {"max_abs_delta": float(np.nanmax(np.abs(deltas))), "n_groups": int(len(ug))}
    if "VA" in arms and "V" in arms:
        gap = base["VA"] - base["V"]; flips = 0
        for k in ug:
            m = g != k
            if np.sign(auc(y[m], arms["VA"][m]) - auc(y[m], arms["V"][m])) != np.sign(gap): flips += 1
        out["VA-V_sign_flips_LOGO"] = int(flips)
    return out

def subsample(y, arms, g, fracs=(.25, .5, .75), draws=30):
    ug = np.unique(g); out = {}
    for f in fracs:
        n = max(2, int(round(f * len(ug)))); vals = {a: [] for a in arms}
        for _ in range(draws):
            pick = rng.choice(ug, n, replace=False); ii = np.isin(g, pick)
            if len(np.unique(y[ii])) < 2: continue
            for a in arms: vals[a].append(auc(y[ii], arms[a][ii]))
        out[str(f)] = {a: {"mean": float(np.nanmean(v)), "sd": float(np.nanstd(v))} for a, v in vals.items()}
    return out

def alt_metrics(y, arms, g):
    out = {}
    for a, s in arms.items():
        ok = np.isfinite(s); r = spearmanr(y[ok], s[ok]).correlation
        # within-group pairwise AUC (pairs of pos/neg inside a group)
        num = den = 0
        for k in np.unique(g):
            ii = np.where(g == k)[0]; p = ii[y[ii] == 1]; n = ii[y[ii] == 0]
            if len(p) == 0 or len(n) == 0: continue
            sp, sn = s[p], s[n]; sp = sp[np.isfinite(sp)]; sn = sn[np.isfinite(sn)]
            if len(sp) == 0 or len(sn) == 0: continue
            num += (sp[:, None] > sn[None, :]).sum() + .5 * (sp[:, None] == sn[None, :]).sum(); den += len(sp) * len(sn)
        out[a] = {"spearman": float(r), "within_group_pairwise_auc": float(num / den) if den else None}
    return out

def load_arms(f):
    z = np.load(f, allow_pickle=True); keys = set(z.files)
    y = z["y"].astype(int); g = np.array([str(x) for x in z["groups"]]) if "groups" in keys else np.arange(len(y)).astype(str)
    arms = {}
    for name, cands in (("V", ["V_lin", "V", "V_oof", "V_nl_seed0"]), ("A", ["A_lin", "A", "A_oof"]), ("VA", ["VA_lin", "VA", "VA_oof"]),
                        ("VA_nl", ["VA_nl_mean3", "VA_nl", "VA_nl_seed0"]), ("T", ["T", "dense", "T_oof", "dense_prob"]), ("VAT", ["VAT", "fused", "VAT_oof"])):
        for c in cands:
            if c in keys and z[c].ndim == 1 and len(z[c]) == len(y): arms[name] = z[c].astype(float); break
    return y, g, arms

def part_a():
    out = {}
    files = sorted(set(glob.glob(str(RES / "*_va_oof.npz")) + glob.glob(str(RES / "*_oof.npz"))))
    for f in files:
        cell = os.path.basename(f).replace("_va_oof.npz", "").replace("_oof.npz", "")
        if any(t in cell for t in EXCLUDE): continue
        try:
            y, g, arms = load_arms(f)
        except Exception as e:
            print(f"[{cell}] load failed {e}"); continue
        if not arms: continue
        print(f"[{cell}] n={len(y)} groups={len(np.unique(g))} arms={list(arms)}", flush=True)
        r = {"file": os.path.relpath(f, REPO), "n": int(len(y)), "n_groups": int(len(np.unique(g))), "pos_rate": float(y.mean()),
             "point": {a: float(auc(y, s)) for a, s in arms.items()}}
        r["bootstrap_ci"], r["paired_diff_ci"] = group_boot(y, arms, g)
        r["influence_LOGO"] = influence(y, arms, g)
        r["subsampling"] = subsample(y, arms, g)
        r["alt_metrics"] = alt_metrics(y, arms, g)
        out[cell] = r; json.dump(r, open(OUT / f"{cell}.json", "w"), indent=1)
    return out

def part_b():
    sys.path.insert(0, str(HERE))
    import scaleupC_layer1 as SC, so_votes_layer1 as SV
    from sklearn.model_selection import GroupKFold
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.pipeline import make_pipeline
    def oof(model, X, y, groups, seed, imp="mean"):
        # fold-seed sensitivity: random group->fold assignment (GroupKFold itself is deterministic)
        ug = np.unique(groups); rng_ = np.random.default_rng(seed); fold_of = dict(zip(ug, rng_.permutation(len(ug)) % 5))
        fid = np.array([fold_of[g] for g in groups]); p = np.zeros(len(y)); Xs, ys, gs = X, y, groups
        for k in range(5):
            tr, te = np.where(fid != k)[0], np.where(fid == k)[0]
            im = SimpleImputer(strategy=imp if imp != "zero" else "constant", fill_value=0).fit(Xs[tr])
            m = model.fit(im.transform(Xs[tr]), ys[tr]); p[te] = m.predict_proba(im.transform(Xs[te]))[:, 1]
        return float(roc_auc_score(ys, p))
    cells = []
    for cell in ("mathse_bounty", "so_bounty"):
        meta, A, V, groups, shard, ids = SC.load_scaleupC_bank(cell, out=REPO / f"outputs/va_gemma_banks_{cell}")
        y = np.array(meta["ys"]["bounty"], dtype=float).astype(int)
        shares = np.array([SV.modal_share(A[:, c]) for c in range(A.shape[1])]); A = A[:, shares <= SV.COLLAPSE_MODAL_MAX]
        cells.append((cell, V.astype(float), np.column_stack([V, A]).astype(float), y, np.array([str(g) for g in groups])))
    try:
        z = np.load(HERE / "closure/cw_community/cw_ext_scores.npz", allow_pickle=True)
        cells.append(("cw_community_ext6600", z["V"].astype(float), np.column_stack([z["V"], z["X"]]).astype(float), z["y"].astype(int), np.array([str(g) for g in z["groups"]])))
    except Exception as e: print("cw skipped", e)
    out = {}
    for cell, V, VA, y, g in cells:
        r = {"n": int(len(y)), "fold_seed": {}, "head_hyper": {}, "imputation": {}}
        lin = lambda C=1.0: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=C))
        gbm = lambda d=3, lr=.06: HistGradientBoostingClassifier(max_depth=d, learning_rate=lr, max_iter=400, random_state=0)
        for seed in range(5):
            r["fold_seed"][seed] = {"V_lin": oof(lin(), V, y, g, seed), "VA_lin": oof(lin(), VA, y, g, seed), "VA_gbm": oof(gbm(), VA, y, g, seed)}
            print(f"[{cell}] seed {seed} {r['fold_seed'][seed]}", flush=True)
        for C in (.1, 1.0, 10.0): r["head_hyper"][f"lin_C{C}"] = {"V": oof(lin(C), V, y, g, 0), "VA": oof(lin(C), VA, y, g, 0)}
        for d in (2, 3, 4):
            for lr in (.03, .06): r["head_hyper"][f"gbm_d{d}_lr{lr}"] = {"VA": oof(gbm(d, lr), VA, y, g, 0)}
        for imp in ("mean", "median", "zero"): r["imputation"][imp] = {"VA_lin": oof(lin(), VA, y, g, 0, imp)}
        fs = np.array([[v["V_lin"], v["VA_lin"], v["VA_gbm"]] for v in r["fold_seed"].values()])
        r["fold_seed_sd"] = {"V_lin": float(fs[:, 0].std()), "VA_lin": float(fs[:, 1].std()), "VA_gbm": float(fs[:, 2].std())}
        r["head_hyper_range_VA"] = [float(min(v["VA"] for v in r["head_hyper"].values())), float(max(v["VA"] for v in r["head_hyper"].values()))]
        print(f"[{cell}] fold-seed sd {r['fold_seed_sd']} | VA hyper range {r['head_hyper_range_VA']}", flush=True)
        out[cell] = r; json.dump(r, open(OUT / f"featurematrix_{cell}.json", "w"), indent=1)
    return out

if __name__ == "__main__":
    if "--part-b-only" in sys.argv:
        prev = json.load(open(RES / "robustness_battery.json")); B = part_b(); prev["part_b"] = B
        json.dump(prev, open(RES / "robustness_battery.json", "w"), indent=1); print("PART_B_DONE"); sys.exit(0)
    A = part_a(); print("PART_A_DONE", len(A), flush=True)
    B = part_b(); print("PART_B_DONE", flush=True)
    json.dump({"part_a": A, "part_b": B}, open(RES / "robustness_battery.json", "w"), indent=1)
    print("ROBUSTNESS_BATTERY_DONE", flush=True)
