#!/usr/bin/env python3
"""H4 subfield-mixture test, v2 (audit fixes, 2026-09-08).

Changes vs v1 (h4_subfield_mixture.py / h4_subfield_press_peer.py):
  * cw_community added (subfield = r/WritingPrompts prompt tag [WP]/[EU]/...)
  * FAIR arms: the dense model T reads only text, so a subfield one-hot
    built from docket/venue METADATA can hand the articulated arm
    information T never had. We add two text-only arms:
      bt = bank + OOF text-PREDICTED subfield probabilities (TF-IDF logistic,
           GroupKFold; what T could infer about the subfield)
      k  = bank + unsupervised text clusters (TF-IDF -> SVD-50 -> KMeans-10,
           label-free; a subfield notion that needs no metadata at all)
    plus the metadata arms b (true one-hot) and c (b + top-8 criteria x
    subfield interactions, top-8 now selected INSIDE each training fold).
  * two-sided group-bootstrap p per contrast (Holm applied in the summary).
Same E-frames, GroupKFold-5, 3-seed GBM as F2 / v1.

GEMMA COPY (2026-10-01). Identical to h4_subfield_v2.py except: PP is
h4_subfield_press_peer_gemma.py, which defaults PRESS_A_CACHE to the 2026-09-29
Gemma-rescored press base bank (results/press_verdict_A_gemma_base.npz; honored by
closure/press_verdict/cells.py via F2.F2C.ADAPTERS) and reads the topic from it;
output is <H4_OUT_DIR or results>/h4v2_<cell><H4_OUT_SUFFIX or _gemma>.json with
the bank provenance; default cell list is press_verdict only.
"""
import argparse, importlib.util, json, re, sys
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans

HERE = Path(__file__).resolve().parent
TD = HERE.parent
RESULTS = TD / "results"
REPO = TD.parents[1]
MIN_ROWS, N_BOOT, KCLUST = 40, 500, 10


def _mod(p, a):
    spec = importlib.util.spec_from_file_location(a, str(p))
    m = importlib.util.module_from_spec(spec); sys.modules[a] = m
    spec.loader.exec_module(m); return m


PP = _mod(HERE / "h4_subfield_press_peer_gemma.py", "h4pp_v2_gemma")   # sets PRESS_A_CACHE default first
F2 = _mod(HERE / "f2_deconf.py", "f2_deconf_h4v2")


def load_texts_and_subfield(cell, ids_E):
    """Return (texts or None, true-subfield array or None, source note)."""
    ids = [str(i) for i in ids_E]
    if cell == "cw_community":
        import pandas as pd
        df = pd.read_csv(TD / "closure/cw_community/cw_honest_population.csv")
        tmap = dict(zip(df["id"].astype(str), df["text"].astype(str)))
        tag = df["prompt"].astype(str).str.extract(r"^\s*\[([A-Za-z]{2,3})\]")[0].str.upper().fillna("NOTAG")
        smap = dict(zip(df["id"].astype(str), tag))
        return [tmap[i] for i in ids], np.array([smap[i] for i in ids], dtype=object), "prompt tag [XX] from cw_honest_population.csv"
    if cell.startswith("nc_"):
        L = _mod(TD / "closure/nc_responded/nc_closure_lib.py", "ncl_h4v2")
        pop = L.load_population()
        did = [str(i) for i in pop["doc_id"]]
        tmap = dict(zip(did, [str(t) for t in pop["texts"]]))
        amap = dict(zip(did, [str(a) for a in pop["agency"]]))
        return [tmap[i] for i in ids], np.array([amap[i] for i in ids], dtype=object), "agency via nc_closure_lib population"
    if cell == "peer_verdict":
        CL = _mod(TD / "closure/closure_lib.py", "cl_h4v2")
        pop = CL.load_population()
        tmap = dict(zip([str(s) for s in pop["ntitle"]], [str(t) for t in pop["texts"]]))
        sub, _n, cov = PP.subfield_for_cell(cell, ids_E)
        return [tmap[i] for i in ids], sub, cov["source"]
    if cell in ("peer_curation", "peer_revealed"):
        import pandas as pd
        P = pd.read_parquet(PP.PARQUET, columns=["title", "abstract"])
        by_nt = {}
        for t, ab in zip(P["title"], P["abstract"]):
            by_nt.setdefault(PP.norm(t), str(ab))
        texts = [by_nt.get(i, "") for i in ids]
        sub, _n, cov = PP.subfield_for_cell(cell, ids_E)
        return texts, sub, cov["source"] + "; abstracts by normalized title"
    if cell == "press_verdict":
        sub, _n, cov = PP.subfield_for_cell(cell, ids_E)
        return None, sub, cov["source"]
    raise ValueError(cell)


def onehot(sub):
    counts = {l: int((sub == l).sum()) for l in set(sub)}
    sub = np.array([s if counts[s] >= MIN_ROWS else "OTHER" for s in sub], dtype=object)
    levels = sorted(set(sub))
    return np.column_stack([(sub == l).astype(float) for l in levels]), levels, sub


def run_cell(cell, seed=0):
    meta, ids_E, y, groups, dense, _ = F2.load_E(cell)
    a = F2.F2C.ADAPTERS[cell]()
    bank, _nuis, _join = F2.align(cell, a, ids_E, y, groups)
    prov = PP.press_bank_provenance() if cell == "press_verdict" else {}
    print(f"[{cell}] bank shape {bank.shape} | {prov}", flush=True)
    y = np.asarray(y).astype(int); groups = np.asarray([str(g) for g in groups])
    T = np.asarray(dense, float); auc_T = float(roc_auc_score(y, T))
    Bf = np.nan_to_num(bank, nan=np.nanmedian(bank))
    texts, sub, src = load_texts_and_subfield(cell, ids_E)
    gkf = list(GroupKFold(5).split(Bf, y, groups))

    arms = {"a_bank": Bf}
    info = {"subfield_source": src}
    if sub is not None:
        S, levels, subc = onehot(sub)
        info["n_levels"] = len(levels); info["levels"] = levels
        arms["b_true_sub"] = np.column_stack([Bf, S])
        # arm c: top-8 criteria chosen inside each training fold (no full-frame peeking)
        arms["c_true_inter"] = ("c", S)
    if texts is not None and any(t.strip() for t in texts):
        # bt: OOF text-predicted true-subfield probabilities
        if sub is not None:
            P = np.zeros((len(y), len(levels)))
            for tr, te in gkf:
                v = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=3, sublinear_tf=True)
                Xtr = v.fit_transform([texts[i] for i in tr]); Xte = v.transform([texts[i] for i in te])
                if len(set(subc[tr])) < 2:
                    continue
                lr = LogisticRegression(max_iter=1000, C=1.0).fit(Xtr, subc[tr])
                pr = lr.predict_proba(Xte); cols = {c: k for k, c in enumerate(lr.classes_)}
                for k, l in enumerate(levels):
                    if l in cols: P[te, k] = pr[:, cols[l]]
            info["text_to_subfield_oof_acc"] = float(np.mean(
                [levels[j] == s for j, s in zip(P.argmax(1), subc)]))
            info["subfield_majority_rate"] = float(max((subc == l).mean() for l in levels))
            arms["bt_text_pred_sub"] = np.column_stack([Bf, P])
        # k: unsupervised text clusters (label-free, metadata-free)
        v = TfidfVectorizer(max_features=30000, ngram_range=(1, 2), min_df=3, sublinear_tf=True)
        Xt = v.fit_transform(texts)
        Z = TruncatedSVD(50, random_state=seed).fit_transform(Xt)
        Z /= (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)
        cl = KMeans(KCLUST, n_init=10, random_state=seed).fit_predict(Z)
        K = np.column_stack([(cl == c).astype(float) for c in range(KCLUST)])
        arms["k_text_clusters"] = np.column_stack([Bf, K])
        info["cluster_sizes"] = [int((cl == c).sum()) for c in range(KCLUST)]

    def oof(spec):
        o = np.zeros(len(y))
        for tr, te in gkf:
            if isinstance(spec, tuple):        # arm c, fold-internal top-8
                S = spec[1]
                uni = np.array([abs(roc_auc_score(y[tr], Bf[tr, j]) - .5) if Bf[tr, j].std() > 0 else 0
                                for j in range(Bf.shape[1])])
                top8 = np.argsort(-uni)[:8]
                inter = np.column_stack([Bf[:, j:j + 1] * S for j in top8])
                Xm = np.column_stack([Bf, S, inter])
            else:
                Xm = spec
            ps = []
            for s in (0, 1, 2):
                m = HistGradientBoostingClassifier(max_iter=300, learning_rate=.06,
                                                   max_leaf_nodes=15, random_state=s)
                m.fit(Xm[tr], y[tr]); ps.append(m.predict_proba(Xm[te])[:, 1])
            o[te] = np.mean(ps, axis=0)
        return o

    oofs = {k: oof(v) for k, v in arms.items()}
    aucs = {k: float(roc_auc_score(y, o)) for k, o in oofs.items()}
    gap_a = auc_T - aucs["a_bank"]

    rng = np.random.default_rng(seed)
    uniq = np.unique(groups); gidx = {g: np.flatnonzero(groups == g) for g in uniq}
    boots = {k: [] for k in arms if k != "a_bank"}
    for _ in range(N_BOOT):
        ix = np.concatenate([gidx[g] for g in rng.choice(uniq, len(uniq), replace=True)])
        if y[ix].min() == y[ix].max(): continue
        aa = roc_auc_score(y[ix], oofs["a_bank"][ix])
        for k in boots: boots[k].append(roc_auc_score(y[ix], oofs[k][ix]) - aa)
    contrasts = {}
    for k, d in boots.items():
        d = np.array(d)
        contrasts[k] = dict(delta=aucs[k] - aucs["a_bank"],
                            ci95=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                            p_two_sided=float(2 * min((d <= 0).mean(), (d >= 0).mean())),
                            share_of_gap=float((aucs[k] - aucs["a_bank"]) / gap_a) if gap_a > .005 else None)
    out = dict(cell=cell, design="H4 v2 (2026-09-08 audit)", n=int(len(y)), auc_T=auc_T,
               aucs=aucs, gap_over_bank=float(gap_a), contrasts=contrasts, **info,
               bank_shape=list(bank.shape), provenance=prov)
    PP.OUT_DIR.mkdir(parents=True, exist_ok=True)
    (PP.OUT_DIR / f"h4v2_{cell}{PP.OUT_SUFFIX}.json").write_text(json.dumps(out, indent=1))
    line = " ".join(f"{k}={v:.4f}" for k, v in aucs.items())
    print(f"[{cell}] T={auc_T:.4f} {line}", flush=True)
    for k, c in contrasts.items():
        print(f"   {k:18s} d={c['delta']:+.4f} CI{c['ci95'][0]:+.4f},{c['ci95'][1]:+.4f} p={c['p_two_sided']:.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", nargs="*", default=["press_verdict"])
    for c in ap.parse_args().cell:
        try:
            run_cell(c)
        except Exception as e:
            import traceback; traceback.print_exc()
            print(f"[{c}] FAILED {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()
