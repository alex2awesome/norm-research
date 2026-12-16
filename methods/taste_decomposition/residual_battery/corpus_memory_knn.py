"""Corpus-memory ablation (exploratory; field-level tacitness question, 2026-09-22).

Question: how much of the articulability gap (full model - VA) is closed by giving the
articulated model a *memory of the corpus* -- the mean label of an item's nearest
neighbours in the training folds -- with no new criteria at all?  If the gap is
largely "the dense model has read the corpus and the rubric bank has not"
(enculturation-by-immersion), a kNN label feature should close a sizeable share.

Design (per E-frame cell in fusion/t0_rows):
  * outer GroupKFold(5) on `groups` (same fold family as the frozen Layer-1 stack);
  * for each outer split, the kNN feature is computed with TRAIN rows only:
      - test rows: mean label of their k nearest train rows (tf-idf cosine);
      - train rows: same, but excluding neighbours from the row's own group
        (leave-own-group-out), so no row sees its own label;
  * three arms fit with the same HistGB recipe as the frozen stack
    (31 leaves, lr .06, 400 iters, seeds 0-2, per-fold median imputation):
      VA        = [VA_raw]
      VA+kNN    = [VA_raw, knn25, knn5, sim_to_pos - sim_to_neg]
      VAT       = [VA_raw, dense]
      VAT+kNN   = [VA_raw, dense, knn...]
  * readout: share of (max(T, VAT) - VA) closed by VA+kNN.
Nothing here touches the paper.
"""
from __future__ import annotations
import gzip, json, sys, time
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

TD = Path(__file__).resolve().parents[1]
F = TD / "fusion" / "t0_rows"
OUT = TD / "results" / "residual_battery" / "corpus_memory_knn.json"
SEEDS = (0, 1, 2)


def load(cell):
    z = np.load(F / f"{cell}.npz", allow_pickle=True)
    ids = [str(i) for i in z["ids"]]
    txt = {}
    with gzip.open(F / f"{cell}.texts.jsonl.gz", "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            txt[str(r["id"])] = r["text"]
    T = [txt[i] for i in ids]
    return T, z["y"].astype(int), z["groups"].astype(str), z["dense"].astype(float), z["VA_raw"].astype(float)


def knn_feats(X, y, groups, tr, te, k_big=25, k_small=5):
    """Return (feat_train, feat_test); each n x 3.  Cosine on L2-normalised tf-idf."""
    Xtr = X[tr]
    ytr = y[tr].astype(float)
    gtr = groups[tr]

    def feats_for(rows, exclude_own_group):
        S = (X[rows] @ Xtr.T).toarray()  # cosine sims (rows are L2-normalised)
        if exclude_own_group:
            same = groups[rows][:, None] == gtr[None, :]
            S[same] = -1.0
        order = np.argsort(-S, axis=1)
        top_big = order[:, :k_big]
        top_small = order[:, :k_small]
        f_big = ytr[top_big].mean(axis=1)
        f_small = ytr[top_small].mean(axis=1)
        # mean similarity to positives minus negatives (prototype contrast)
        pos = ytr == 1
        Sm = np.where(S < 0, np.nan, S)
        contrast = np.nanmean(Sm[:, pos], axis=1) - np.nanmean(Sm[:, ~pos], axis=1)
        return np.column_stack([f_big, f_small, np.nan_to_num(contrast)])

    return feats_for(tr, True), feats_for(te, False)


def fit_oof(mats_by_fold, y, folds, seed):
    """mats_by_fold: list of (Mtr, Mte) per fold. Returns OOF probs."""
    oof = np.full(len(y), np.nan)
    for (tr, te), (Mtr, Mte) in zip(folds, mats_by_fold):
        med = np.nanmedian(Mtr, axis=0)
        med = np.where(np.isnan(med), 0.0, med)
        Mtr_i = np.where(np.isnan(Mtr), med, Mtr)
        Mte_i = np.where(np.isnan(Mte), med, Mte)
        clf = HistGradientBoostingClassifier(max_leaf_nodes=31, learning_rate=0.06, max_iter=400, random_state=seed)
        clf.fit(Mtr_i, y[tr])
        oof[te] = clf.predict_proba(Mte_i)[:, 1]
    return oof


def run_cell(cell):
    t0 = time.time()
    T, y, groups, dense, VA = load(cell)
    if len(np.unique(y)) != 2 or VA.shape[0] < 200:
        return None
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=200000, sublinear_tf=True, norm="l2")
    X = vec.fit_transform(T)  # unsupervised; fit on all texts is label-free
    folds = list(GroupKFold(n_splits=5).split(np.zeros(len(y)), y, groups))
    knn = [knn_feats(X, y, groups, tr, te) for tr, te in folds]
    arms = {
        "VA": [(VA[tr], VA[te]) for tr, te in folds],
        "kNN_only": [(ktr, kte) for ktr, kte in knn],
        "VA+kNN": [(np.column_stack([VA[tr], ktr]), np.column_stack([VA[te], kte])) for (tr, te), (ktr, kte) in zip(folds, knn)],
        "VAT": [(np.column_stack([VA[tr], dense[tr]]), np.column_stack([VA[te], dense[te]])) for tr, te in folds],
        "VAT+kNN": [(np.column_stack([VA[tr], dense[tr], ktr]), np.column_stack([VA[te], dense[te], kte])) for (tr, te), (ktr, kte) in zip(folds, knn)],
    }
    res = {"cell": cell, "n": int(len(y)), "n_groups": int(len(np.unique(groups))), "T_auc": float(roc_auc_score(y, dense))}
    for name, mats in arms.items():
        aucs = [float(roc_auc_score(y, fit_oof(mats, y, folds, s))) for s in SEEDS]
        res[name] = float(np.mean(aucs))
        res[name + "_seeds"] = aucs
    full = max(res["T_auc"], res["VAT"])
    gap = full - res["VA"]
    res["full"] = full
    res["gap_VA"] = gap
    res["gap_VA+kNN"] = full - res["VA+kNN"]
    res["share_closed_by_kNN"] = float((res["VA+kNN"] - res["VA"]) / gap) if gap > 0.005 else None
    res["VAT+kNN_minus_VAT"] = res["VAT+kNN"] - res["VAT"]
    res["runtime_sec"] = round(time.time() - t0, 1)
    return res


if __name__ == "__main__":
    cells = sorted(p.stem for p in F.glob("*.npz") if (F / f"{p.stem}.texts.jsonl.gz").exists())
    if len(sys.argv) > 1:
        cells = sys.argv[1:]
    out = {}
    if OUT.exists():
        out = json.load(open(OUT))
    for c in cells:
        if c in out:
            continue
        try:
            r = run_cell(c)
        except Exception as e:  # keep going; record the failure
            r = {"cell": c, "error": repr(e)}
        if r is None:
            continue
        out[c] = r
        json.dump(out, open(OUT, "w"), indent=1)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if not k.endswith("_seeds")}), flush=True)
