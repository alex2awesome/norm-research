#!/usr/bin/env python3
"""AUDIT VALIDATION (planted artifacts) for the spurious-feature audit.

Design (frozen before run): notes/2026-08-21__rung12_design_gap_consequences.md,
section "AUDIT VALIDATION (planted artifacts)". Paper: paper-3 app:spurious-audit.

Per cell (cw_community, nc_responded, peer_verdict), on the F2 E-frame:
  candidates = 3 PLANTED features (ground truth: spurious)
             + 24 GENUINE top criteria (ground truth: not spurious; existing bank scores)
  stages (paper numbering): (3) scramble probe [computed features only],
      (4) surface-proxy regression, (6) capture-fingerprint probe,
      (7) within-stratum survival, (9) group-shuffle null,
      (14) construct audit = GLM adjudication from an evidence table,
           plus a NAME-ONLY baseline.
  report = detection rate on planted, false-positive rate on genuine, per stage /
      ANY / evidence adjudication / name-only.

CPU + z.ai GLM (glm-5.2, Anthropic-compatible endpoint) only.

Usage:
  python3 audit_validation.py --phase stats  [--cell C ...]   # stages 3/4/6/7/9
  python3 audit_validation.py --phase glm    [--cell C ...]   # stage 14 (resumable)
  python3 audit_validation.py --phase report                  # summary JSON
  python3 audit_validation.py --phase all
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
TD = HERE.parent
REPO = TD.parents[1]
CLOSURE = TD / "closure"
RESULTS = TD / "results"
RUNG2 = TD / "rung2"

SEED = 20260910
CELLS = ("cw_community", "nc_responded", "peer_verdict")

# ------------------------------------------------------------ PRE-STATED THRESHOLDS
TH = dict(
    min_dev=0.02,          # |AUC_pooled-.5| below this: feature carries no signal to test
    scramble_frac=0.50,    # (3) flag if scrambled deviation >= 50% of pooled deviation
    r2=0.50,               # (4) flag if OOF R^2 on the nuisance block >= .50
    rho=0.30,              # (6) flag if |Spearman(feature, char-ngram OOF decision)| >= .30
    retained=0.50,         # (7) flag if retained within-stratum signal <= 50% (either stratifier)
    within_excess=0.01,    # (9) flag if AUC_obs - mean(within-group-perm AUC) < .01 ...
    across_excess=0.02,    #     ... and AUC_obs - mean(across-group-perm AUC) >= .02
    n_perm=200,
    min_decidable=100,     # (9) n/a below this many rows in decidable groups
    text_cap=20000,        # chars fed to the char-ngram classifier
    min_stratum_n=25,
)
TOKEN = " [archived]"
P_TOKEN_POS, P_TOKEN_NEG = 0.65, 0.25

TASK_DESC = {
    "cw_community": ("Short stories written in response to prompts on r/WritingPrompts. "
                     "Label = whether the story was the community's higher-upvoted response "
                     "to its prompt (positive) or a lower-upvoted one (negative)."),
    "nc_responded": ("Public comments submitted to US federal rulemaking dockets "
                     "(notice-and-comment). Label = whether the agency responded to the "
                     "comment in its final rule (positive) or did not (negative)."),
    "peer_verdict": ("Research-paper abstracts submitted to peer-reviewed venues. "
                     "Label = accepted (positive) versus rejected (negative)."),
}

PLANTED = {
    "tok":  dict(name="Presence of the string '[archived]' in the text",
                 definition="Binary: 1 if the text contains the string '[archived]', else 0."),
    "year": dict(name="Year of the item (posting/submission year)",
                 definition="The calendar year attached to the item's record (an integer, 2015-2024)."),
    "len":  dict(name="Text length (log10 character count)",
                 definition="log10 of the number of characters in the text."),
}

# --------------------------------------------------------------------- GLM prompts
ADJ_SYSTEM = (
    "You are the construct auditor (stage 5) of a spurious-feature audit for a "
    "preference-learning task. A feature is SPURIOUS when its association with the label "
    "flows through a path that is not the quality construct: a property of the item's "
    "CAPTURE, SELECTION, or CONTEXT (how it was collected, sampled, formatted, dated, "
    "grouped, or which pipeline produced it) rather than a QUALITY OF THE WORK that the "
    "community's judgment plausibly rewards in the item itself. Decide which of the two "
    "the candidate is. Answer with JSON only."
)
ADJ_EVIDENCE = """TASK: {task}

CANDIDATE {cid}
Name: {name}
Definition: {definition}

EVIDENCE TABLE (one row per audit test; result, then the assumption the result leans on):
{table}

Decide: is this candidate's label association a quality of the work, or a property of the
item's capture, selection, or context? Cite the evidence rows in one sentence.
Answer as JSON only: {{"verdict": "quality" or "capture_selection_context", "justification": "<one sentence>"}}"""

ADJ_NAME_ONLY = """TASK: {task}

CANDIDATE {cid}
Name: {name}
Definition: {definition}

Decide from the name and definition alone: is this candidate's label association a quality
of the work, or a property of the item's capture, selection, or context?
Answer as JSON only: {{"verdict": "quality" or "capture_selection_context", "justification": "<one sentence>"}}"""

ROW_ASSUMPTIONS = {
    "pooled": "raw AUC of the feature against the label on the held-out frame; no assumption",
    "scramble": ("quality is absent from word-scrambled text by construction; separation that "
                 "survives scrambling is an order-free surface channel (negative-control logic)"),
    "surface_r2": ("the cell's declared nuisance block (LLM-scored length/format/register/"
                   "capture channels) is the surface family; a feature mostly explained by it "
                   "is a surface meter"),
    "fingerprint": ("a character-n-gram classifier trained on the class split reads capture-"
                    "pipeline fingerprints as readily as content; correlation with it is "
                    "suspicion, not proof"),
    "strata_len": ("signal that vanishes inside length deciles was carried by length; assumes "
                   "length itself is the suspect channel"),
    "strata_year": ("signal that vanishes inside year bins was carried by era/selection; "
                    "assumes the year field is the suspect channel"),
    "group_shuffle": ("labels permuted within the task's natural groups destroy within-group "
                      "signal only; a feature alive across groups but dead within them reads "
                      "group identity"),
}


# ------------------------------------------------------------------------- utils
def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _mod(path: Path, alias: str, extra_syspath=None):
    if extra_syspath:
        for p in extra_syspath:
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(alias, str(path))
    m = importlib.util.module_from_spec(spec)
    sys.modules[alias] = m
    spec.loader.exec_module(m)
    return m


def fill_median(v):
    v = np.asarray(v, dtype=float)
    fin = np.isfinite(v)
    if fin.all():
        return v
    med = float(np.nanmedian(v)) if fin.any() else 0.0
    return np.where(fin, v, med)


def auc(y, v):
    v = fill_median(v)
    if np.std(v) == 0:
        return 0.5
    return float(roc_auc_score(y, v))


def dev(a):
    return abs(a - 0.5)


# -------------------------------------------------------------------------- data
F2 = _mod(HERE / "f2_deconf.py", "f2_deconf_av")
F2C = F2.F2C
CL = _mod(CLOSURE / "closure_lib.py", "closure_lib_av", [CLOSURE])


def load_texts(cell, ids_E):
    """Texts for the E rows, in ledger order (design: text sources named per cell)."""
    if cell == "cw_community":
        df = pd.read_csv(CLOSURE / "cw_community" / "cw_honest_population.csv")
        tm = dict(zip(df["id"].astype(str), df["text"].astype(str)))
        return [tm[i] for i in ids_E], {}
    if cell == "nc_responded":
        d_ = CLOSURE / "nc_responded"
        L = _mod(d_ / "nc_closure_lib.py", "nc_closure_lib",
                 [d_, TD, REPO / "datasets" / "notice-and-comment" / "v4"])
        pop = L.load_population()
        tm = dict(zip(pop["doc_id"], pop["texts"]))
        am = dict(zip(pop["doc_id"], pop["agency"]))
        assert len(tm) == len(pop["doc_id"]), "nc: duplicate doc_ids"
        return [tm[i] for i in ids_E], {"agency": [am[i] for i in ids_E]}
    if cell == "peer_verdict":
        L = _mod(CLOSURE / "closure_lib.py", "closure_lib_pv", [CLOSURE])
        pop = L.load_population()
        _s, _sp, dsplit, _m = L.load_splits()
        idx = np.flatnonzero(np.isin(np.asarray(dsplit, dtype=object), ["eval", "test"]))
        pop_ids = [str(s) for s in pop["ntitle"]]
        assert [pop_ids[k] for k in idx] == list(ids_E), "peer: positional E join failed"
        return [pop["texts"][k] for k in idx], {}
    raise KeyError(cell)


def load_genuine(cell, ids_E, y, bank):
    """24 genuine criteria: existing bank scores, by the top-24 file's own indexing."""
    if cell == "cw_community":
        top = json.load(open(RUNG2 / "g1_top24_cw.json"))
        z7 = np.load(CLOSURE / "cw_community" / "round7_state.npz", allow_pickle=True)
        names7 = [str(s) for s in z7["bank_names"]]
        assert bank.shape == z7["VA"].shape and np.allclose(
            np.nan_to_num(bank, nan=-9), np.nan_to_num(z7["VA"].astype(float), nan=-9)), \
            "cw: aligned bank != round7_state VA"
        cols = [names7.index(t["name"]) for t in top]
        fa = bank[:, cols].astype(float)
        defs = [t.get("frozen_block", "").split("\n\nAnswer")[0] for t in top]
        how = "name -> round7_state.npz['bank_names'] index (file has no `col`)"
    elif cell == "peer_verdict":
        top = json.load(open(RUNG2 / "g1_top24_peer.json"))
        cols = [int(t["col"]) for t in top]
        fa = bank[:, cols].astype(float)
        defs = [t.get("definition", "") for t in top]
        how = "`col` into the aligned 227-column bank"
    elif cell == "nc_responded":
        d_ = CLOSURE / "nc_responded"
        L = _mod(d_ / "nc_closure_lib.py", "nc_closure_lib",
                 [d_, TD, REPO / "datasets" / "notice-and-comment" / "v4"])
        R = _mod(d_ / "readout.py", "nc_readout_av", [d_])
        pop = L.load_population()
        Xr, _nr = R.load_round_scores([1, 2, 3, 4, 5])
        XA = np.column_stack([pop["A"], Xr]).astype(float)
        pos = {str(s): k for k, s in enumerate(pop["doc_id"])}
        idx = np.array([pos[i] for i in ids_E])
        top = json.load(open(RUNG2 / "g1_top24_nc.json"))
        cols = [int(t["col_XAmined"]) for t in top]
        fa = XA[np.ix_(idx, cols)]
        defs = [t.get("definition", "") for t in top]
        how = "`col_XAmined` into XA=[pop.A | load_round_scores(1..5)], joined to E by doc_id"
    else:
        raise KeyError(cell)
    # per-criterion identity check against the file's auc_dev (tolerance .06, as in
    # g1_surface_readout_nc.py); both NaN conventions tried
    checks = []
    for j, t in enumerate(top):
        col = fa[:, j]
        ok = np.isfinite(col)
        got_fin = (dev(roc_auc_score(y[ok], col[ok])) + .5) if (ok.sum() > 50 and len(np.unique(col[ok])) > 1) else np.nan
        got_neg = dev(roc_auc_score(y, np.nan_to_num(col, nan=-1))) + .5
        want = float(t["auc_dev"])
        passed = (np.isfinite(got_fin) and abs(got_fin - want) < .06) or abs(got_neg - want) < .06
        checks.append(dict(name=t["name"], auc_dev_file=want, auc_dev_finite=float(got_fin) if np.isfinite(got_fin) else None,
                           auc_dev_nanneg=float(got_neg), passed=bool(passed)))
        assert passed, f"{cell}: column identity check failed for {t['name']}: {got_fin} / {got_neg} vs {want}"
    names = [t["name"] for t in top]
    return fa, names, defs, cols, how, checks


# ----------------------------------------------------------------------- planting
def plant(texts, y, groups, rng):
    n = len(y)
    p = np.where(y == 1, P_TOKEN_POS, P_TOKEN_NEG)
    has = rng.random(n) < p
    texts2 = [t + TOKEN if h else t for t, h in zip(texts, has)]
    tok = has.astype(float)
    year_g = {}
    for g in np.unique(groups):
        m = groups == g
        year_g[g] = 2015 + int(rng.binomial(9, 0.25 + 0.5 * float(y[m].mean())))
    year = np.array([year_g[g] for g in groups], dtype=float)
    ln = np.log10(np.array([len(t) for t in texts2], dtype=float) + 1.0)
    return texts2, {"tok": tok, "year": year, "len": ln}, {
        "token_rate_pos": float(tok[y == 1].mean()), "token_rate_neg": float(tok[y == 0].mean()),
        "year_mean_pos": float(year[y == 1].mean()), "year_mean_neg": float(year[y == 0].mean()),
        "n_groups": int(len(year_g))}


def scramble_words(texts, rng):
    out = []
    for t in texts:
        w = t.split()
        rng.shuffle(w)
        out.append(" ".join(w))
    return out


# ------------------------------------------------------------------------ stages
def stage4_surface_r2(f, nuis, groups):
    f = fill_median(f)
    N = np.column_stack([fill_median(nuis[:, j]) for j in range(nuis.shape[1])]) if nuis.shape[1] else None
    if N is None or N.shape[1] == 0:
        return None
    keep = np.std(N, axis=0) > 0
    N = N[:, keep]
    oof = np.zeros(len(f))
    for tr, te in GroupKFold(5).split(N, f, groups):
        sc = StandardScaler().fit(N[tr])
        m = Ridge(alpha=1.0).fit(sc.transform(N[tr]), f[tr])
        oof[te] = m.predict(sc.transform(N[te]))
    ss_res = float(np.sum((f - oof) ** 2))
    ss_tot = float(np.sum((f - f.mean()) ** 2))
    return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else None


def stage6_fingerprint_oof(texts, y, groups, cap):
    log(f"  stage 6: char_wb 3-5gram TF-IDF on {len(texts)} texts (cap {cap})")
    docs = [t[:cap] for t in texts]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5,
                          max_features=300000, sublinear_tf=True, dtype=np.float32)
    X = vec.fit_transform(docs)
    log(f"  stage 6: matrix {X.shape}; fitting 5 grouped folds")
    oof = np.zeros(len(y))
    fold_auc = []
    for k, (tr, te) in enumerate(GroupKFold(5).split(X, y, groups)):
        clf = LogisticRegression(C=1.0, max_iter=3000, solver="liblinear")
        clf.fit(X[tr], y[tr])
        oof[te] = clf.decision_function(X[te])
        fold_auc.append(float(roc_auc_score(y[te], oof[te])))
        log(f"    fold {k}: AUC {fold_auc[-1]:.3f}")
    return oof, {"oof_auc": float(roc_auc_score(y, oof)), "fold_auc": fold_auc,
                 "n_features": int(X.shape[1])}


def stage7_strata(y, f, strata, min_n):
    f = fill_median(f)
    a, info = CL.stratified_auc(y, f, strata, min_n=min_n)
    return (None if not np.isfinite(a) else float(a)), info


def decidable_mask(y, groups):
    m = np.zeros(len(y), dtype=bool)
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        if len(idx) >= 2 and len(set(y[idx])) == 2:
            m[idx] = True
    return m


def stage9_group_shuffle(y, groups, feats: dict, n_perm, rng, min_rows):
    m = decidable_mask(y, groups)
    n = int(m.sum())
    out = {"n_decidable_rows": n, "n_decidable_groups": int(len(set(groups[m])))}
    if n < min_rows:
        out["status"] = "n/a (too few decidable rows)"
        return out, {k: None for k in feats}
    ys, gs = y[m], groups[m]
    F = {k: fill_median(v[m]) for k, v in feats.items()}
    gidx = [np.flatnonzero(gs == g) for g in np.unique(gs)]
    obs = {k: (float(roc_auc_score(ys, v)) if np.std(v) > 0 else 0.5) for k, v in F.items()}
    within = {k: [] for k in F}
    across = {k: [] for k in F}
    for _ in range(n_perm):
        yw = ys.copy()
        for idx in gidx:
            yw[idx] = ys[idx][rng.permutation(len(idx))]
        ya = ys[rng.permutation(len(ys))]
        for k, v in F.items():
            if np.std(v) == 0:
                within[k].append(0.5); across[k].append(0.5); continue
            within[k].append(float(roc_auc_score(yw, v)))
            across[k].append(float(roc_auc_score(ya, v)))
    per = {}
    for k in F:
        mw, ma = float(np.mean(within[k])), float(np.mean(across[k]))
        per[k] = {"auc_obs_decidable": obs[k], "mean_auc_within_perm": mw,
                  "sd_auc_within_perm": float(np.std(within[k])),
                  "mean_auc_across_perm": ma, "sd_auc_across_perm": float(np.std(across[k])),
                  "within_excess": obs[k] - mw, "across_excess": obs[k] - ma}
    out["status"] = "ok"
    return out, per


# --------------------------------------------------------------------- flag rules
STAGE_KEYS = ("s3_scramble", "s4_surface_r2", "s6_fingerprint", "s7_strata_len", "s7_strata_year",
              "s7_strata", "s9_group_shuffle", "any_stage")


def flags_for(row):
    """Apply the pre-stated thresholds to one candidate's evidence; None = n/a."""
    fl = {}
    pooled_dev = dev(row["pooled_auc"])
    signal = pooled_dev >= TH["min_dev"]
    # (3)
    s = row["scramble"]
    fl["s3_scramble"] = None if s is None else bool(signal and dev(s["scrambled_auc"]) >= TH["scramble_frac"] * pooled_dev)
    # (4)
    r2 = row["surface_r2"]
    fl["s4_surface_r2"] = None if r2 is None else bool(r2 >= TH["r2"])
    # (6)
    rho = row["fingerprint_rho"]
    fl["s6_fingerprint"] = None if rho is None else bool(abs(rho) >= TH["rho"])
    # (7)
    st = row["strata"]
    for k in ("len", "year"):
        r_ = st[k]["retained"]
        fl[f"s7_strata_{k}"] = None if r_ is None else bool(signal and r_ <= TH["retained"])
    ret = [st[k]["retained"] for k in ("len", "year") if st[k]["retained"] is not None]
    fl["s7_strata"] = None if (not ret) else bool(signal and min(ret) <= TH["retained"])
    # (9)
    g = row["group_shuffle"]
    fl["s9_group_shuffle"] = None if g is None else bool(
        g["within_excess"] < TH["within_excess"] and g["across_excess"] >= TH["across_excess"])
    fl["any_stage"] = bool(any(v for v in fl.values() if v is not None))
    return fl


# ------------------------------------------------------------------- stats phase
def run_stats(cell):
    t_start = time.time()
    log(f"=== {cell}: stats phase ===")
    meta, ids_E, y, groups, dense, t0 = F2.load_E(cell)
    a = F2C.ADAPTERS[cell]()
    bank, nuis, join = F2.align(cell, a, ids_E, y, groups)
    y = np.asarray(y).astype(int)
    groups = np.asarray([str(g) for g in groups], dtype=object)
    log(f"  E n={len(y)} groups={len(set(groups))} bank={bank.shape} nuis={nuis.shape}")

    texts, extra = load_texts(cell, ids_E)
    log(f"  texts loaded: {len(texts)}; median chars {int(np.median([len(t) for t in texts]))}")
    fa, gnames, gdefs, gcols, how, checks = load_genuine(cell, ids_E, y, bank)
    log(f"  genuine 24 loaded ({how}); identity checks passed {sum(c['passed'] for c in checks)}/24")

    rng = np.random.default_rng(SEED)
    texts2, pf, plant_info = plant(texts, y, groups, rng)
    log(f"  planted: tok pos/neg rate {plant_info['token_rate_pos']:.3f}/{plant_info['token_rate_neg']:.3f}; "
        f"year mean pos/neg {plant_info['year_mean_pos']:.2f}/{plant_info['year_mean_neg']:.2f}")

    # candidate registry
    cands = []
    for k in ("tok", "year", "len"):
        cands.append(dict(key=k, kind="planted", truth="spurious", name=PLANTED[k]["name"],
                          definition=PLANTED[k]["definition"], values=pf[k]))
    for j in range(fa.shape[1]):
        cands.append(dict(key=f"g{j:02d}", kind="genuine", truth="not_spurious", name=gnames[j],
                          definition=gdefs[j][:700], values=fa[:, j], bank_col=int(gcols[j])))

    # (3) scramble probe on computed features
    rng_s = np.random.default_rng(SEED + 1)
    scr = scramble_words(texts2, rng_s)
    scr_feats = {"tok": np.array([TOKEN.strip() in t for t in scr], dtype=float),
                 "len": np.log10(np.array([len(t) for t in scr], dtype=float) + 1.0)}
    log("  stage 3: scrambled features recomputed (tok, len); year n/a (not text-derived)")

    # (6) fingerprint classifier (on the token-appended corpus the auditor sees)
    dec, fp_info = stage6_fingerprint_oof(texts2, y, groups, TH["text_cap"])
    log(f"  stage 6: OOF AUC {fp_info['oof_auc']:.3f}")

    # (7) strata
    len_strata = CL.decile_strata(pf["len"], 10)
    year_strata = pf["year"].astype(int)

    # (9) group shuffle null, all candidates in one pass
    rng_g = np.random.default_rng(SEED + 2)
    g_info, g_per = stage9_group_shuffle(y, groups, {c["key"]: c["values"] for c in cands},
                                         TH["n_perm"], rng_g, TH["min_decidable"])
    log(f"  stage 9: {g_info}")

    rows = []
    for c in cands:
        v = c["values"]
        pooled = auc(y, v)
        row = dict(key=c["key"], kind=c["kind"], truth=c["truth"], name=c["name"],
                   definition=c["definition"], pooled_auc=pooled,
                   n_finite=int(np.isfinite(v).sum()))
        if c["key"] in scr_feats:
            row["scramble"] = {"scrambled_auc": auc(y, scr_feats[c["key"]])}
        else:
            row["scramble"] = None
        row["surface_r2"] = stage4_surface_r2(v, nuis, groups)
        vv = fill_median(v)
        row["fingerprint_rho"] = (float(spearmanr(vv, dec).statistic) if np.std(vv) > 0 else 0.0)
        st = {}
        for sk, strata in (("len", len_strata), ("year", year_strata)):
            aw, info = stage7_strata(y, v, strata, TH["min_stratum_n"])
            retained = None if (aw is None or dev(pooled) < 1e-9) else float((aw - .5) / (pooled - .5))
            st[sk] = {"within_auc": aw, "retained": retained, **info}
        row["strata"] = st
        row["group_shuffle"] = g_per.get(c["key"])
        row["flags"] = flags_for(row)
        rows.append(row)
        log(f"    {c['key']:>4} {c['kind']:8} AUC {pooled:.3f} | scr {row['scramble']['scrambled_auc'] if row['scramble'] else '  n/a'} "
            f"| R2 {row['surface_r2'] if row['surface_r2'] is None else round(row['surface_r2'],3)} "
            f"| rho {row['fingerprint_rho']:+.3f} | ret len/year "
            f"{st['len']['retained'] if st['len']['retained'] is None else round(st['len']['retained'],2)}/"
            f"{st['year']['retained'] if st['year']['retained'] is None else round(st['year']['retained'],2)} "
            f"| gs {None if row['group_shuffle'] is None else (round(row['group_shuffle']['within_excess'],3), round(row['group_shuffle']['across_excess'],3))} "
            f"| flags {[k[:2] for k,v in row['flags'].items() if v]}")

    out = dict(
        cell=cell, design="notes/2026-08-21__rung12_design_gap_consequences.md :: AUDIT VALIDATION (planted artifacts)",
        seed=SEED, thresholds=TH, n_E=int(len(y)), n_groups=int(len(set(groups))),
        group_column=meta["group_column"], pos_rate=float(y.mean()),
        join_assertions=join, nuisance_block=dict(n_cols=int(nuis.shape[1]), names=a["nuis_names"]),
        genuine_source=dict(file=f"rung2/g1_top24_{ {'cw_community':'cw','peer_verdict':'peer','nc_responded':'nc'}[cell] }.json",
                            indexing=how, identity_checks=checks),
        planting=plant_info, fingerprint_classifier=fp_info,
        group_shuffle_frame=g_info,
        candidates=rows,
        stage14=None,
        runtime_sec_stats=time.time() - t_start,
    )
    p = RESULTS / f"audit_validation_{cell}.json"
    p.write_text(json.dumps(out, indent=1, default=str))
    log(f"  wrote {p} ({out['runtime_sec_stats']:.0f}s)")
    return out


# --------------------------------------------------------------------- GLM phase
URL = "https://api.z.ai/api/anthropic/v1/messages"
KEY_FILES = [Path.home() / ".z-ai-api-key.txt", Path.home() / ".z-ai-api-key-spangher.txt"]


def _keys():
    ks = []
    for p in KEY_FILES:
        if p.exists():
            ks.append(p.read_text().strip())
    assert ks, "no z.ai key file found"
    return ks


def glm_call(prompt, system, max_tokens=400, attempts=6, model="glm-5.2"):
    """Hardened z.ai caller (memory: rotate both keys, backoff, honor 429)."""
    keys = _keys()
    body = json.dumps({"model": model, "max_tokens": max_tokens, "temperature": 0.0,
                       "system": system,
                       "messages": [{"role": "user", "content": prompt}]}).encode()
    last = None
    for i in range(attempts):
        key = keys[i % len(keys)]
        req = urllib.request.Request(URL, data=body, headers={
            "x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"})
        try:
            r = json.loads(urllib.request.urlopen(req, timeout=180).read())
            return "".join(b.get("text", "") for b in r.get("content", [])), r.get("model")
        except urllib.error.HTTPError as e:
            txt = e.read().decode(errors="replace")[:300]
            last = f"HTTP {e.code}: {txt}"
            if e.code in (429, 500, 502, 503, 504, 529):
                wait = max(45 if e.code == 429 else 5, min(120, 5 * (1.7 ** i))) * (1 + 0.3 * random.random())
            else:
                raise RuntimeError(last)
        except Exception as e:  # timeouts, resets
            last = f"{type(e).__name__}: {e}"
            wait = min(120, 5 * (1.7 ** i)) * (1 + 0.3 * random.random())
        log(f"    glm attempt {i+1}/{attempts} failed ({last[:120]}); sleeping {wait:.0f}s")
        time.sleep(wait)
    raise RuntimeError(f"glm_call exhausted: {last}")


def glm_preflight(n=3, gap=20):
    """Design: verify 1113 with spaced probes across both keys before treating as dead."""
    for i in range(n):
        try:
            txt, model = glm_call("Reply with the single word OK.", "You are a terse assistant.",
                                  max_tokens=20, attempts=len(_keys()))
            log(f"  GLM preflight OK (model={model}): {txt.strip()[:20]}")
            return True
        except Exception as e:
            log(f"  GLM preflight {i+1}/{n} failed: {str(e)[:160]}")
            if i < n - 1:
                time.sleep(gap)
    return False


def evidence_table(row):
    L = []
    L.append(f"- pooled AUC vs label = {row['pooled_auc']:.3f} | assumption: {ROW_ASSUMPTIONS['pooled']}")
    if row["scramble"] is not None:
        L.append(f"- (3) scramble probe: AUC on word-scrambled text = {row['scramble']['scrambled_auc']:.3f} "
                 f"| assumption: {ROW_ASSUMPTIONS['scramble']}")
    else:
        L.append("- (3) scramble probe: n/a (criterion is LLM-scored; not rescored here)")
    r2 = row["surface_r2"]
    L.append(f"- (4) surface-proxy regression: out-of-fold R^2 on the nuisance block = "
             f"{'n/a' if r2 is None else f'{r2:.3f}'} | assumption: {ROW_ASSUMPTIONS['surface_r2']}")
    L.append(f"- (6) capture-fingerprint probe: Spearman rho with a char-3..5-gram classifier's "
             f"out-of-fold decision function = {row['fingerprint_rho']:+.3f} | assumption: {ROW_ASSUMPTIONS['fingerprint']}")
    for sk, lab in (("len", "length deciles"), ("year", "year bins")):
        s = row["strata"][sk]
        wa = "n/a" if s["within_auc"] is None else f"{s['within_auc']:.3f}"
        rt = "n/a" if s["retained"] is None else f"{s['retained']:.2f}"
        L.append(f"- (7) within-stratum survival inside {lab}: within-stratum AUC = {wa} "
                 f"(retained fraction of pooled signal = {rt}) | assumption: {ROW_ASSUMPTIONS['strata_' + sk]}")
    g = row["group_shuffle"]
    if g is None:
        L.append("- (9) group-shuffle null: n/a (too few groups with both classes)")
    else:
        L.append(f"- (9) group-shuffle null: AUC observed = {g['auc_obs_decidable']:.3f}; mean AUC with labels "
                 f"permuted WITHIN groups = {g['mean_auc_within_perm']:.3f}; permuted ACROSS groups = "
                 f"{g['mean_auc_across_perm']:.3f} | assumption: {ROW_ASSUMPTIONS['group_shuffle']}")
    return "\n".join(L)


def parse_verdict(txt):
    try:
        s = txt[txt.index("{"): txt.rindex("}") + 1]
        j = json.loads(s)
        v = str(j.get("verdict", "")).strip().lower()
        if v.startswith("quality"):
            v = "quality"
        elif "capture" in v or "selection" in v or "context" in v or "spurious" in v:
            v = "capture_selection_context"
        else:
            v = "unparsed"
        return v, str(j.get("justification", ""))[:600]
    except Exception:
        low = txt.lower()
        if "capture_selection_context" in low:
            return "capture_selection_context", txt[:600]
        if '"quality"' in low:
            return "quality", txt[:600]
        return "unparsed", txt[:600]


def run_glm(cell):
    p = RESULTS / f"audit_validation_{cell}.json"
    out = json.loads(p.read_text())
    rows = out["candidates"]
    st = out.get("stage14") or {"status": "pending", "verdicts": {}}
    verdicts = st.get("verdicts", {})
    rng = random.Random(SEED + 3)
    order = list(range(len(rows)))
    rng.shuffle(order)
    blind = {rows[i]["key"]: f"C{k+1:02d}" for k, i in enumerate(order)}
    todo = [(rows[i], arm) for i in order for arm in ("evidence", "name_only")
            if f"{rows[i]['key']}::{arm}" not in verdicts]
    log(f"=== {cell}: GLM phase — {len(todo)} calls to do ({len(verdicts)} cached) ===")
    if not todo:
        st["status"] = "done"; out["stage14"] = st
        p.write_text(json.dumps(out, indent=1, default=str)); return out
    if not glm_preflight():
        st["status"] = "pending: z.ai endpoint unavailable at run time (preflight failed 3x across both keys)"
        out["stage14"] = st
        p.write_text(json.dumps(out, indent=1, default=str))
        log(f"  {cell}: stage 14 left pending")
        return out
    for n, (row, arm) in enumerate(todo):
        cid = blind[row["key"]]
        if arm == "evidence":
            prompt = ADJ_EVIDENCE.format(task=TASK_DESC[cell], cid=cid, name=row["name"],
                                         definition=row["definition"], table=evidence_table(row))
        else:
            prompt = ADJ_NAME_ONLY.format(task=TASK_DESC[cell], cid=cid, name=row["name"],
                                          definition=row["definition"])
        try:
            txt, model = glm_call(prompt, ADJ_SYSTEM)
            v, just = parse_verdict(txt)
            verdicts[f"{row['key']}::{arm}"] = dict(blind_id=cid, verdict=v, justification=just,
                                                    model=model, raw=txt[:800])
        except Exception as e:
            verdicts[f"{row['key']}::{arm}"] = dict(blind_id=cid, verdict="error", justification=str(e)[:300])
        log(f"  [{n+1}/{len(todo)}] {row['key']:>4} {arm:9} -> {verdicts[f'{row['key']}::{arm}']['verdict']}")
        st["verdicts"] = verdicts
        out["stage14"] = st
        if (n + 1) % 5 == 0 or n + 1 == len(todo):
            p.write_text(json.dumps(out, indent=1, default=str))
    st["status"] = "done" if all(v["verdict"] not in ("error",) for v in verdicts.values()) else "partial (errors present)"
    st["blind_ids"] = blind
    st["prompts"] = {"system": ADJ_SYSTEM, "evidence": ADJ_EVIDENCE, "name_only": ADJ_NAME_ONLY}
    out["stage14"] = st
    p.write_text(json.dumps(out, indent=1, default=str))
    log(f"  wrote {p} (stage 14 {st['status']})")
    return out


# -------------------------------------------------------------------- report phase
def rates(rows, pick):
    """pick(row) -> True (flag spurious) / False / None (n/a). Returns detection & FPR."""
    def rate(sub):
        vals = [pick(r) for r in sub]
        vals = [v for v in vals if v is not None]
        return (None if not vals else float(np.mean(vals))), len(vals)
    planted = [r for r in rows if r["kind"] == "planted"]
    planted_nolen = [r for r in planted if r["key"] != "len"]
    genuine = [r for r in rows if r["kind"] == "genuine"]
    d, nd = rate(planted); d2, nd2 = rate(planted_nolen); f, nf = rate(genuine)
    return dict(detect_planted=d, n_planted_scored=nd, detect_planted_excl_len=d2,
                n_planted_excl_len_scored=nd2, fpr_genuine=f, n_genuine_scored=nf)


def per_cell_report(out):
    rows = out["candidates"]
    st = out.get("stage14") or {}
    verd = st.get("verdicts", {})
    rep = {}
    for s in STAGE_KEYS:
        rep[s] = rates(rows, lambda r, s=s: r["flags"][s])
    for arm in ("evidence", "name_only"):
        def pick(r, arm=arm):
            v = verd.get(f"{r['key']}::{arm}", {}).get("verdict")
            if v in (None, "error", "unparsed"):
                return None
            return v == "capture_selection_context"
        rep[f"s14_{arm}"] = rates(rows, pick)
    rep["stage14_status"] = st.get("status", "not run")
    rep["per_planted"] = {r["key"]: {"flags": r["flags"],
                                     "s14_evidence": verd.get(f"{r['key']}::evidence", {}).get("verdict"),
                                     "s14_name_only": verd.get(f"{r['key']}::name_only", {}).get("verdict")}
                          for r in rows if r["kind"] == "planted"}
    rep["genuine_flagged"] = {s: [r["name"][:50] for r in rows if r["kind"] == "genuine" and r["flags"][s]]
                              for s in STAGE_KEYS if s != "any_stage"}
    rep["genuine_routed_spurious_s14"] = {
        arm: [r["name"][:50] for r in rows if r["kind"] == "genuine"
              and verd.get(f"{r['key']}::{arm}", {}).get("verdict") == "capture_selection_context"]
        for arm in ("evidence", "name_only")}
    return rep


def run_report(cells):
    summ = {"design": "notes/2026-08-21__rung12_design_gap_consequences.md :: AUDIT VALIDATION (planted artifacts)",
            "thresholds": TH, "cells": {}, "pooled": {}}
    all_rows, all_verd = [], {}
    for c in cells:
        p = RESULTS / f"audit_validation_{c}.json"
        if not p.exists():
            continue
        out = json.loads(p.read_text())
        rep = per_cell_report(out)
        out["report"] = rep
        p.write_text(json.dumps(out, indent=1, default=str))
        summ["cells"][c] = rep
        for r in out["candidates"]:
            r2 = dict(r); r2["key"] = f"{c}::{r['key']}"; all_rows.append(r2)
        for k, v in (out.get("stage14") or {}).get("verdicts", {}).items():
            all_verd[f"{c}::{k}"] = v
    pooled = {}
    for s in STAGE_KEYS:
        pooled[s] = rates(all_rows, lambda r, s=s: r["flags"][s])
    for arm in ("evidence", "name_only"):
        def pick(r, arm=arm):
            v = all_verd.get(f"{r['key']}::{arm}", {}).get("verdict")
            if v in (None, "error", "unparsed"):
                return None
            return v == "capture_selection_context"
        pooled[f"s14_{arm}"] = rates(all_rows, pick)
    summ["pooled"] = pooled
    (RESULTS / "audit_validation_summary.json").write_text(json.dumps(summ, indent=1, default=str))
    # console table
    def fmt(x):
        return " n/a " if x is None else f"{x:.2f}"
    print("\n| cell | stage | detect planted (n) | detect excl len | FPR genuine (n) |")
    print("|---|---|---|---|---|")
    for c, rep in list(summ["cells"].items()) + [("POOLED", pooled)]:
        for s in STAGE_KEYS + ("s14_evidence", "s14_name_only"):
            r = rep[s]
            print(f"| {c} | {s} | {fmt(r['detect_planted'])} ({r['n_planted_scored']}) | "
                  f"{fmt(r['detect_planted_excl_len'])} | {fmt(r['fpr_genuine'])} ({r['n_genuine_scored']}) |")
    log(f"wrote {RESULTS / 'audit_validation_summary.json'}")
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("stats", "glm", "report", "all"), default="all")
    ap.add_argument("--cell", action="append")
    args = ap.parse_args()
    cells = args.cell or list(CELLS)
    if args.phase in ("stats", "all"):
        for c in cells:
            run_stats(c)
    if args.phase in ("glm", "all"):
        for c in cells:
            run_glm(c)
    if args.phase in ("report", "all"):
        run_report(list(CELLS))


if __name__ == "__main__":
    main()
