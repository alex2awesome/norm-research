#!/usr/bin/env python3
"""ADDENDUM G1 surface readout, nc_responded leg (2026-08-28). CPU.

Same analysis as the cw/peer legs. Form a = certified bank scores (base
198-rubric A bank + 67 mined-round columns, as in g1_select_top24_nc.py),
E rows only; forms b/c from g1_form_scores_nc.npz.

Includes the anchor-failure diagnostic: the scorer's pos/neg "anchors" are
40 random labeled items scored by the MEAN over form blocks — for this cell
the pooled mean carries little label signal by design (the bank's validity
lives in the trained combination), so pos_vs_neg is expected near .5 and is
recorded as a weak-anchor-design note, not a scorer failure, provided the
same statistic computed from the CERTIFIED bank matches.
"""
import numpy as np, json, itertools, warnings, importlib.util, sys
warnings.filterwarnings("ignore")
from pathlib import Path
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
NC = REPO / "methods/taste_decomposition/closure/nc_responded"

def _mod(p, a):
    spec = importlib.util.spec_from_file_location(a, str(p))
    m = importlib.util.module_from_spec(spec)
    sys.modules[a] = m
    spec.loader.exec_module(m)
    return m

sys.path.insert(0, str(NC))
sys.path.insert(0, str(REPO / "methods/taste_decomposition"))
sys.path.insert(0, str(REPO / "datasets/notice-and-comment/v4"))
L = _mod(NC / "nc_closure_lib.py", "nc_closure_lib_g1r")
R = _mod(NC / "readout.py", "nc_readout_g1r")

pop = L.load_population()
_, split, dsplit, _, _ = L.load_splits()
Xr, nr = R.load_round_scores([1, 2, 3, 4, 5])
XA = np.column_stack([pop["A"], Xr]).astype(float)
E = np.isin(dsplit, ["eval", "test"])
ids_E = [str(s) for s in pop["doc_id"][E]]
y = pop["y"][E].astype(int)
groups = np.array([str(s) for s in pop["docket"][E]], dtype=object)

z = np.load(HERE / "g1_form_scores_nc.npz", allow_pickle=True)
assert list(map(str, z["ids"])) == ids_E, "row order mismatch vs npz"

top = json.load(open(HERE / "g1_top24_nc.json"))
crits = [t["name"] for t in top]
cols = [int(t["col_XAmined"]) for t in top]
fa = XA[np.ix_(E, cols)]
for j, t in enumerate(top):
    col = fa[:, j]
    ok = np.isfinite(col)
    if ok.sum() > 50 and len(np.unique(col[ok])) > 1:
        got = abs(roc_auc_score(y[ok], col[ok]) - .5) + .5
        assert abs(got - float(t["auc_dev"])) < .06, \
            f"col identity check failed for {t['name']}: {got:.3f} vs {t['auc_dev']}"

fn = [str(s) for s in z["form_names"]]
fb = np.column_stack([z["X"][:, fn.index(f"{n}::b")] for n in crits]).astype(float)
fc = np.column_stack([z["X"][:, fn.index(f"{n}::c")] for n in crits]).astype(float)
FORMS = {"a": fa, "b": fb, "c": fc}

out = {}
rel, val = [], {f: [] for f in FORMS}
for j, n in enumerate(crits):
    cors = []
    for f1, f2 in itertools.combinations("abc", 2):
        m = np.isfinite(FORMS[f1][:, j]) & np.isfinite(FORMS[f2][:, j])
        cors.append(float(spearmanr(FORMS[f1][m, j], FORMS[f2][m, j]).statistic)
                    if m.sum() > 30 else np.nan)
    rel.append(float(np.nanmean(cors)))
    for f in FORMS:
        col = np.nan_to_num(FORMS[f][:, j], nan=-1)
        val[f].append(float(abs(roc_auc_score(y, col) - .5) + .5))
fin = [r for r in rel if np.isfinite(r)]
out["reliability"] = {"per_criterion": dict(zip(crits, rel)),
                      "median": float(np.median(fin)),
                      "range": [float(min(fin)), float(max(fin))],
                      "n_finite": len(fin)}
out["univariate_validity_by_form"] = {f: float(np.mean(v)) for f, v in val.items()}
dis = np.minimum(np.array(val["a"]) / np.sqrt(np.clip(rel, .05, 1)), 1)
out["disattenuated_a_mean"] = float(np.nanmean(dis))

# anchor-failure diagnostic: pooled mean-of-criteria label signal, both sides
out["anchor_diagnostic"] = {
    "form_mean_auc_fullE": float(roc_auc_score(y, np.nan_to_num(
        np.nanmean(np.column_stack([fb, fc]), axis=1), nan=np.nanmedian(fb)))),
    "bank_mean_top24_auc_fullE": float(roc_auc_score(y, np.nan_to_num(
        np.nanmean(fa, axis=1), nan=np.nanmedian(fa)))),
    "note": ("scorer's pos/neg anchors = 40 labeled items x mean over form "
             "blocks; compare these two numbers — if the certified bank's "
             "pooled mean is similarly weak, the .45 anchor AUC reflects the "
             "cell (pooled mean carries little signal), not the scorer"),
}

def oof_auc(X):
    o = np.full(len(y), np.nan)
    for tr, te in GroupKFold(5).split(X, y, groups):
        imp = SimpleImputer(strategy="median", add_indicator=True)
        Xtr, Xte = imp.fit_transform(X[tr]), imp.transform(X[te])
        ps = []
        for s in (0, 1, 2):
            m = HistGradientBoostingClassifier(max_iter=300, learning_rate=.06,
                                               max_leaf_nodes=15, random_state=s)
            m.fit(Xtr, y[tr]); ps.append(m.predict_proba(Xte)[:, 1])
        o[te] = np.mean(ps, axis=0)
    return float(roc_auc_score(y, o))

subsets = {1: [("a",), ("b",), ("c",)], 2: [("a", "b"), ("a", "c"), ("b", "c")],
           3: [("a", "b", "c")]}
surface = {}
for k in (4, 8, 16, 24):
    for J, subs in subsets.items():
        aucs = [oof_auc(np.nanmean(np.stack([FORMS[f][:, :k] for f in sub]), axis=0))
                for sub in subs]
        surface[f"{k},{J}"] = float(np.mean(aucs))
        print(f"k={k} J={J}: {surface[f'{k},{J}']:.4f}", flush=True)
out["surface"] = surface
Js = np.array([1, 2, 3])
for k in (8, 24):
    A = np.array([surface[f"{k},{j}"] for j in Js])
    co = np.polyfit(1 / Js, A, 1)
    out[f"SB_extrapolation_k{k}"] = {"auc_by_J": A.tolist(),
                                     "A_inf": float(co[1]),
                                     "slope": float(co[0])}
g8 = surface["8,3"] - surface["8,1"]; g24 = surface["24,3"] - surface["24,1"]
out["cross_partial"] = {"J_gain_k8": float(g8), "J_gain_k24": float(g24),
                        "conjecture_confirmed": bool(g8 > g24)}
out["dense_T_reference"] = .817
json.dump(out, open(HERE / "g1_surface_nc.json", "w"), indent=1)
print("G1_SURFACE_NC_DONE", flush=True)
