#!/usr/bin/env python3
"""Item-level articulability gap: SELECTION step (2026-09-24).

Per task, find the items on which the full model beats the articulated model most (high-tacit),
items both models get right (articulable), and items the articulated model gets right but the
full model does not (negative gap), matched so that the groups do not differ in class, length,
or the task's declared spurious variables. A random placebo split of the same size is written
alongside so the annotation passes have a control. Nothing here reads the annotator.

Measures (all on the frozen deconfounded frame: E rows, grouped five-fold OOF predictions of
T = text-only full model, VA = articulated, VAT = text + criteria; same loaders as
h_gap_localization.py):
  gap_bits(i)   = log-loss saved by the full model on item i, after cross-fitted isotonic
                  calibration of every model (GroupKFold(5) on the task's grouping unit):
                  -log2 p_VA(y_i) + log2 p_VAT(y_i). Additive: mean over items = information
                  gained. Averaged over every articulated-model seed the stack exposes.
  adv_rank(i)   = the Mann-Whitney contribution of h_gap_localization.py (u_VAT - u_VA), kept
                  for sign agreement.
Noise handling: seed-averaged gap, sign agreement between the bits and rank measures, exact-text
dedup, a minimum text length, and -- where the task carries a raw score behind its binary label
(upvotes, citation percentile, reviewer mean) -- items in the middle band of that score are
dropped as label-noise-prone. The filter is symmetric across groups; nothing downstream is
stratified by the raw score (that readout was retracted 2026-09-20).
Matching: the high-tacit group is chosen first (top gap among items the full model gets
confidently right and the articulated model gets wrong, class-balanced); the articulable and
negative-gap groups are greedy nearest-neighbour matches on (class, length quintile, quantile
bins of the top-3 declared nuisance channels). Standardized mean differences are reported.

Usage: python item_gap_select.py --cell cw_community [--cell ...] [--n-high 100] [--n-neg 50]
Output: outputs/item_gaps/<cell>/{items.csv, high.jsonl, articulable.jsonl, neggap.jsonl,
        placebo_A.jsonl, placebo_B.jsonl, summary.json, preview.md}
"""
from __future__ import annotations

import argparse
import csv
import gzip
import importlib.util
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
TD = HERE.parent
REPO = TD.parents[1]
FUSION = TD / "fusion"
CLOSURE = TD / "closure"
OUT = REPO / "outputs" / __import__("os").environ.get("ITEM_GAPS_OUT", "item_gaps")  # ITEM_GAPS_OUT=item_gaps_v2 for the 200-item design
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE))
from h_gap_localization import F2, fit_arm, mw_contrib, texts_for  # noqa: E402

MIN_CHARS = {"jokes_community": 40, "hashtagwars_verdict": 10, "mathse_vote_score": 80, "mathse_accepted_verdict": 80,
             "bbc_mostread": 10,  # BBC most-read items are headlines (median 56 chars)
             "aops_curation": 80}
DEFAULT_MIN_CHARS = 300
FULL = "auto"   # which full model defines the gap: T (text-only), VAT (text + criteria) or auto = the better AUC (the paper's rule)
SCORE_PAT = re.compile(r"(^|_)(score|ups|upvotes?|votes?|citation|percentile|margin|mean_score|recommendation|rank)($|_)", re.I)
ID_PAT = re.compile(r"^(id|row_id|item_id|paper_id|uid)$", re.I)


def calibrate_oof(p, y, groups, seed=0):
    """Cross-fitted isotonic calibration: each fold's probabilities are mapped by a calibrator fit on the other folds."""
    out = np.full(len(y), np.nan)
    for tr, te in GroupKFold(5).split(p, y, groups):
        ir = IsotonicRegression(out_of_bounds="clip", y_min=1e-3, y_max=1 - 1e-3).fit(p[tr], y[tr])
        out[te] = ir.predict(p[te])
    return np.clip(out, 1e-3, 1 - 1e-3)


def loss_bits(pcal, y):
    return -np.log2(np.where(y == 1, pcal, 1 - pcal))


def find_raw_score(cell, ids):
    """Look for a numeric raw score behind the label in the cell's closure files (first match wins)."""
    d = CLOSURE / cell
    if not d.exists():
        return None, None
    idset = set(ids)
    for f in sorted(d.glob("*.csv")):
        try:
            head = pd.read_csv(f, nrows=5)
        except Exception:  # noqa: BLE001
            continue
        idcol = next((c for c in head.columns if ID_PAT.match(str(c))), None)
        scols = [c for c in head.columns if SCORE_PAT.search(str(c)) and pd.api.types.is_numeric_dtype(head[c])]
        if not idcol or not scols:
            continue
        try:
            df = pd.read_csv(f, usecols=[idcol] + scols[:1])
        except Exception:  # noqa: BLE001
            continue
        df[idcol] = df[idcol].astype(str)
        df = df[df[idcol].isin(idset)]
        if len(df) < 0.8 * len(ids):
            continue
        m = dict(zip(df[idcol], df[scols[0]].astype(float)))
        return np.array([m.get(i, np.nan) for i in ids]), f"{f.name}:{scols[0]}"
    return None, None


def topic_of(groups):
    """A coarse topic key from the context id, used as a matching stratum so 'tacit' cannot mean
    'from a different contest / agency / era' (diag3, 2026-09-24: HashtagWars high-gap items were
    #GOPMovies/#HangoverSongs entries and articulable ones #RedneckIn3Words; N&C high-gap items were
    EPA/FEMA/FWS dockets). Rule: <= 60 distinct groups -> the group itself (contests, eras); ids with a
    '-' -> the prefix (N&C agency); otherwise none (prompts, questions, papers, dates)."""
    g = pd.Series(groups).astype(str)
    if g.nunique() <= 60:
        return g.tolist()
    if (g.str.contains("-")).mean() > 0.9:
        return g.str.split("-").str[0].tolist()
    return [""] * len(g)


def smd(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    s = np.sqrt((np.nanvar(a) + np.nanvar(b)) / 2)
    return float((np.nanmean(a) - np.nanmean(b)) / s) if s > 0 else 0.0


def greedy_match(target_idx, pool_idx, keys, score, prefer_small=True):
    """For each target item pick the unused pool item with the same key; ties broken by score."""
    used, chosen = set(), []
    by_key = {}
    for j in pool_idx:
        by_key.setdefault(keys[j], []).append(j)
    for k in by_key:
        by_key[k].sort(key=lambda j: score[j] if prefer_small else -score[j])
    for i in target_idx:
        cands = [j for j in by_key.get(keys[i], []) if j not in used]
        if not cands:
            continue
        j = cands[0]; used.add(j); chosen.append(j)
    return chosen


def run(cell, n_high, n_neg, seed):
    t0 = time.time()
    meta, ids_E, y, groups, dense, _ = F2.load_E(cell)
    a = F2.F2C.ADAPTERS[cell]()
    bank, nuis, _ = F2.align(cell, a, ids_E, y, groups)
    r = fit_arm(meta["family"], bank, dense, y, groups)
    va_keys = sorted(k for k in r if re.match(r"_oof_VA_nl\d+$", k))
    vat_keys = sorted(k for k in r if re.match(r"_oof_VAT_nl\d+$", k))
    ids = list(map(str, ids_E)); texts = texts_for(cell, ids); y = np.asarray(y).astype(int)
    groups = np.asarray(groups)
    # calibrated per-item losses, seed-averaged for VA / VAT
    lT = loss_bits(calibrate_oof(np.asarray(dense, float), y, groups), y)
    lVA = np.mean([loss_bits(calibrate_oof(np.asarray(r[k], float), y, groups), y) for k in va_keys], axis=0)
    lVAT = np.mean([loss_bits(calibrate_oof(np.asarray(r[k], float), y, groups), y) for k in vat_keys], axis=0)
    pT = calibrate_oof(np.asarray(dense, float), y, groups)
    pVA = np.mean([calibrate_oof(np.asarray(r[k], float), y, groups) for k in va_keys], axis=0)
    pVAT = np.mean([calibrate_oof(np.asarray(r[k], float), y, groups) for k in vat_keys], axis=0)
    right = lambda p: np.where(y == 1, p, 1 - p)  # noqa: E731  probability assigned to the true class
    # which "full model" defines the gap: the paper quotes the larger of T and VAT per task
    auc_T, auc_VAT = roc_auc_score(y, pT), roc_auc_score(y, pVAT)
    full = FULL if FULL in ("T", "VAT") else ("T" if auc_T >= auc_VAT else "VAT")
    pF, lF = (pT, lT) if full == "T" else (pVAT, lVAT)
    gap_bits = lVA - lF
    gap_bits_T = lVA - lT
    full_pred = np.asarray(dense, float) if full == "T" else np.mean([r[k] for k in vat_keys], axis=0)
    adv_rank = mw_contrib(y, full_pred) - mw_contrib(y, np.mean([r[k] for k in va_keys], axis=0))
    # per-seed sign agreement of the bits measure (VA seeds vary; the full model is fixed when it is T)
    per_seed = np.array([loss_bits(calibrate_oof(np.asarray(r[kva], float), y, groups), y) - (lT if full == "T" else loss_bits(calibrate_oof(np.asarray(r[kvat], float), y, groups), y))
                         for kva, kvat in zip(va_keys, vat_keys)])
    sign_agree = (np.sign(per_seed) == np.sign(gap_bits)).mean(axis=0) if len(per_seed) > 1 else np.ones(len(y))
    length = np.array([len(t) for t in texts], float)
    raw, raw_src = find_raw_score(cell, ids)
    # nuisance channels: top-3 by alone AUC
    nnames = list(a["nuis_names"]); nuis = np.asarray(nuis, float)
    alone = []
    for j in range(nuis.shape[1]):
        col = nuis[:, j]; m = np.isfinite(col)
        try:
            alone.append((abs(roc_auc_score(y[m], col[m]) - .5) if m.sum() > 100 and len(set(y[m])) == 2 else 0.0, j))
        except ValueError:
            alone.append((0.0, j))
    top3 = [j for _, j in sorted(alone, reverse=True)[:3]]

    df = pd.DataFrame({"id": ids, "y": y, "group": groups.astype(str), "length": length, "text": texts,
                       "p_T": pT, "p_VA": pVA, "p_VAT": pVAT, "p_F": pF, "right_T": right(pT), "right_VA": right(pVA), "right_VAT": right(pVAT), "right_F": right(pF),
                       "loss_T": lT, "loss_VA": lVA, "loss_VAT": lVAT, "loss_F": lF, "gap_bits": gap_bits, "gap_bits_T": gap_bits_T,
                       "adv_rank": adv_rank, "seed_sign_agree": sign_agree})
    for j in top3:
        df[f"nuis__{nnames[j]}"[:80]] = nuis[:, j]
    if raw is not None:
        df["raw_score"] = raw
    # ---- filters
    minc = MIN_CHARS.get(cell, DEFAULT_MIN_CHARS)
    keep = df.length >= minc
    dup = df.text.str.strip().str.lower().duplicated(keep=False)
    keep &= ~dup
    noise_band = None
    if raw is not None and np.isfinite(raw).sum() > 0.8 * len(df):
        # drop the middle 30% of the raw score within each class-agnostic ranking (label-noise band)
        lo, hi = np.nanpercentile(raw, [35, 65]); noise_band = [float(lo), float(hi)]
        keep &= ~((df.raw_score >= lo) & (df.raw_score <= hi))
    keep &= df.seed_sign_agree >= (2 / 3 if len(per_seed) > 1 else 0)
    U = df[keep].copy()
    # strata keys: class x length quintile x top-3 nuisance tercile
    U["len_q"] = pd.qcut(U.length.rank(method="first"), 5, labels=False).astype(int)
    K = pd.DataFrame({"y": U.y.astype(int).astype(str), "len": U.len_q.astype(str)}, index=U.index)
    for j in top3:
        col = f"nuis__{nnames[j]}"[:80]
        v = U[col]
        if v.nunique() > 3:
            b = pd.qcut(v.rank(method="first"), 3, labels=False)
            K[col] = pd.Series(b, index=U.index).fillna(-1).astype(int).astype(str)
        else:
            K[col] = v.fillna(-1).astype(int).astype(str)
    U["topic"] = topic_of(U.group.tolist()); K["topic"] = U["topic"].astype(str)
    n_topics = int(U.topic.nunique()) if U.topic.iloc[0] != "" else 0
    U["key"] = K.agg("|".join, axis=1)                 # class | length quintile | top-3 nuisance terciles | topic
    U["key_cl"] = K[["y", "len", "topic"]].agg("|".join, axis=1)  # fallback: class | length quintile | topic
    U["key_c"] = K[["y", "topic"]].agg("|".join, axis=1)          # last resort: class | topic
    # ---- groups
    high_pool = U[(U.right_F >= .6) & (U.right_VA <= .5)].sort_values("gap_bits", ascending=False)
    pool_rule = "absolute (.6 / .5)"
    if len(high_pool) < n_high:
        # low-base-rate tasks: calibrated probabilities rarely clear .6 on the rare class, so use
        # class-relative confidence instead: full model in the better half of its class by loss,
        # articulated model in the worse half of its class, ranked by the gap
        medF = U.groupby("y").loss_F.transform("median"); medVA = U.groupby("y").loss_VA.transform("median")
        high_pool = U[(U.loss_F <= medF) & (U.loss_VA >= medVA) & (U.gap_bits > 0)].sort_values("gap_bits", ascending=False)
        pool_rule = "class-relative (loss below class median for the full model, above for the articulated)"
    half = n_high // 2
    high = pd.concat([high_pool[high_pool.y == 1].head(half), high_pool[high_pool.y == 0].head(n_high - half)])
    if len(high) < n_high:  # relax class balance if one class is short
        extra = high_pool.drop(high.index).head(n_high - len(high)); high = pd.concat([high, extra])
    art_pool = U[(U.right_F >= .6) & (U.right_VA >= .6)].drop(index=high.index, errors="ignore")  # never a high item's own partner (ICLR overlap, 2026-09-25)
    art_pool = art_pool.assign(absgap=art_pool.gap_bits.abs())
    absgap = U.gap_bits.abs().to_dict(); gapneg = (-U.gap_bits).to_dict()

    def match_levels(targets, pool, score, prefer_small):
        """Exact key first, then class|length, then class only; returns matches and how many at each level."""
        chosen, levels = [], {}
        remaining = list(targets); used = set()
        for lev, kcol in (("full", "key"), ("class_len", "key_cl"), ("class", "key_c")):
            keys = U[kcol].to_dict()
            got = greedy_match(remaining, [j for j in pool if j not in used], keys, score, prefer_small)
            levels[lev] = len(got); chosen += got; used |= set(got)
            matched_targets = set()
            for i in remaining:  # drop targets that found a partner at this level
                if any(keys[i] == keys[j] for j in got):
                    matched_targets.add(i)
            remaining = [i for i in remaining if i not in matched_targets][: max(0, len(targets) - len(chosen))]
            if not remaining:
                break
        return chosen, levels

    art_idx, art_levels = match_levels(list(high.index), list(art_pool.index), absgap, True)
    neg_pool = U[(U.right_VA >= .6) & (U.right_F <= .5)].drop(index=list(high.index) + art_idx, errors="ignore")
    neg_idx, neg_levels = match_levels(list(high.index)[:n_neg], list(neg_pool.index), gapneg, False)
    if len(neg_idx) < n_neg:
        extra = [i for i in neg_pool.sort_values("gap_bits").index if i not in neg_idx][: n_neg - len(neg_idx)]; neg_idx += extra
    art = U.loc[art_idx]; neg = U.loc[neg_idx]
    # strict class balance: a high-gap item without an articulable partner of its class is dropped, so
    # the two groups have identical class composition (HashtagWars v1 had 21 positives vs 0)
    keep_h, keep_a = [], []
    for cls in (0, 1):
        h = high[high.y == cls]; ar = art[art.y == cls]; k = min(len(h), len(ar))
        keep_h.append(h.head(k)); keep_a.append(ar.head(k))
    high = pd.concat(keep_h); art = pd.concat(keep_a)
    rng = np.random.default_rng(seed)
    rest = U.drop(index=list(high.index) + art_idx + neg_idx)
    pl = pd.concat([rest[rest.y == 1].sample(min(n_high, (rest.y == 1).sum()), random_state=seed),
                    rest[rest.y == 0].sample(min(n_high, (rest.y == 0).sum()), random_state=seed + 1)])
    perm = rng.permutation(len(pl)); plA, plB = pl.iloc[perm[: len(pl) // 2]], pl.iloc[perm[len(pl) // 2:]]
    # ---- balance report
    bal = {"length": smd(high.length, art.length), "y": float(high.y.mean() - art.y.mean())}
    for j in top3:
        col = f"nuis__{nnames[j]}"[:80]; bal[nnames[j]] = smd(high[col], art[col])
    if raw is not None:
        bal["raw_score"] = smd(high.raw_score, art.raw_score)
    # ---- write
    od = OUT / cell; od.mkdir(parents=True, exist_ok=True)
    df.drop(columns=["text"]).to_csv(od / "items.csv", index=False)
    cols = ["id", "y", "group", "length", "p_T", "p_VA", "p_VAT", "gap_bits", "gap_bits_T", "adv_rank", "seed_sign_agree", "text"] + [c for c in df.columns if c.startswith("nuis__") or c == "raw_score"]
    for name, part in (("high", high), ("articulable", art), ("neggap", neg), ("placebo_A", plA), ("placebo_B", plB)):
        with open(od / f"{name}.jsonl", "w") as fh:
            for rr in part[cols].itertuples(index=False):
                fh.write(json.dumps(dict(zip(cols, [x.item() if hasattr(x, "item") else x for x in rr]))) + "\n")
    summ = {"cell": cell, "full_model_used": full, "n_E": int(len(df)), "n_universe_after_filters": int(len(U)), "filters": {"min_chars": minc, "exact_dup_removed": int(dup.sum()),
            "raw_score_source": raw_src, "raw_noise_band_dropped": noise_band, "seed_sign_agreement_min": 2 / 3 if len(per_seed) > 1 else None, "va_seeds": len(va_keys)},
            "AUC": {"T": float(roc_auc_score(y, dense)), "VA": float(roc_auc_score(y, pVA)), "VAT": float(roc_auc_score(y, pVAT))},
            "mean_gap_bits": {"all": float(gap_bits.mean()), "universe": float(U.gap_bits.mean())},
            "groups": {"high": {"n": int(len(high)), "pos": int(high.y.sum()), "mean_gap_bits": float(high.gap_bits.mean()), "pool": int(len(high_pool))},
                       "articulable": {"n": int(len(art)), "pos": int(art.y.sum()), "mean_gap_bits": float(art.gap_bits.mean()) if len(art) else None, "pool": int(len(art_pool)), "match_levels": art_levels},
                       "neggap": {"n": int(len(neg)), "pos": int(neg.y.sum()), "mean_gap_bits": float(neg.gap_bits.mean()) if len(neg) else None, "pool": int(len(neg_pool)), "match_levels": neg_levels},
                       "placebo": {"n_A": int(len(plA)), "n_B": int(len(plB))}},
            "balance_smd_high_vs_articulable": bal, "top3_nuisance_channels": [nnames[j] for j in top3],
            "topic_matching": {"n_topics": n_topics, "high_topics": int(high.topic.nunique()), "articulable_topics": int(art.topic.nunique()),
                               "same_topic_share": float(np.mean([t in set(art.topic) for t in high.topic])) if n_topics else None},
            "sign_agreement_bits_vs_rank_in_high": float((np.sign(high.adv_rank) == np.sign(high.gap_bits)).mean()) if len(high) else None,
            "runtime_sec": round(time.time() - t0, 1)}
    (od / "summary.json").write_text(json.dumps(summ, indent=1))
    with open(od / "preview.md", "w") as fh:
        fh.write(f"# {cell}: item-level gap selection\n\n{json.dumps(summ['groups'])}\n\nbalance (SMD high vs articulable): {json.dumps({k: round(v, 2) for k, v in bal.items()})}\n\n")
        for name, part in (("HIGH-TACIT (full model right, bank wrong)", high), ("ARTICULABLE (both right)", art), ("NEGATIVE GAP (bank right, full model wrong)", neg)):
            fh.write(f"## {name}\n\n")
            for rr in part.head(5).itertuples():
                fh.write(f"- `{rr.id}` y={rr.y} gap={rr.gap_bits:+.2f} bits  p_T={rr.p_T:.2f} p_VA={rr.p_VA:.2f} p_VAT={rr.p_VAT:.2f}\n\n  {rr.text[:400].replace(chr(10), ' ')}\n\n")
    print(json.dumps(summ), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", action="append", required=True)
    ap.add_argument("--n-high", type=int, default=100)
    ap.add_argument("--n-neg", type=int, default=50)
    ap.add_argument("--seed", type=int, default=20260924)
    ap.add_argument("--full", choices=["auto", "T", "VAT"], default="auto")
    a = ap.parse_args()
    FULL = a.full
    for c in a.cell:
        run(c, a.n_high, a.n_neg, a.seed)
