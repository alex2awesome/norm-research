#!/usr/bin/env python3
"""STEP 4 -- readout (no tuning).

For each cell (verdict / curation / revealed):
  rows  = sampled papers of that cell with parsed full text (+ a valid label)
  model = SimpleImputer(mean) -> StandardScaler -> LogisticRegression(max_iter=2000)
  CV    = 5-fold GroupKFold, out-of-fold predict_proba, AUC
  groups: (a) `ntitle` (= the anchors' group column: one paper, one group)
          (b) ICLR year (leave-years-out) as a robustness variant
  arms  : EXEC alone / SURFACE alone / existing V bank (17 cols, recomputed verbatim from the
          scored abstract with datasets/peer-review/vat_3y/score_va_gemma_3y.py::v_features;
          equality with union_scores.npz verified where the ntitle aligns) / V + EXEC
  plus univariate AUC per EXEC column with its coverage, and the same on the
  `pre_decision_clean` subset (no 'Published as a conference paper' header, version
  dated >7 days before notification).
Writes outputs/vexec/peer_deep/readout.json.
"""
from __future__ import annotations

import json
import re
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import OUT, PEER, VAT3Y, load_cells, norm_title

sys.path.insert(0, str(VAT3Y))

# --- verbatim V features from datasets/peer-review/vat_3y/score_va_gemma_3y.py (no vllm import there is
#     possible on this box, so the function body is copied verbatim below and equality is asserted
#     against union_scores.npz on the aligned rows).
NUMTOK = re.compile(r"\b\d[\d,\.]*\b"); SENT_RE = re.compile(r"[.!?]+")
KW = {"v_kw_baseline": re.compile(r"baseline|state[- ]of[- ]the[- ]art|\bsota\b|outperform|benchmark|compared? with|compared? to", re.I),
      "v_kw_ablation": re.compile(r"ablation|ablate", re.I), "v_kw_dataset": re.compile(r"dataset|corpus|benchmark", re.I),
      "v_kw_novel": re.compile(r"\bnovel\b|first\b|new\b|propose|introduce|present a", re.I),
      "v_kw_theory": re.compile(r"theorem|proof|prove|\bbound\b|guarantee|convergence|optimal", re.I),
      "v_kw_code": re.compile(r"github|open[- ]source|code (?:is )?(?:available|released)|release our", re.I),
      "v_kw_hedge": re.compile(r"\bmay\b|\bmight\b|\bcould\b|suggest|potential|possibly|appears? to", re.I),
      "v_kw_superlative": re.compile(r"\bbest\b|superior|significant|substantial|dramatic|remarkable|state[- ]of[- ]the[- ]art", re.I),
      "v_kw_cite": re.compile(r"\bSection\b|\bFigure\b|\bTable\b|\bEq\.|\bAppendix\b", re.I)}


def v_features(text):
    t = text or ""; words = t.split(); nw = max(len(words), 1)
    sents = [s for s in SENT_RE.split(t) if s.strip()]; ns = max(len(sents), 1)
    feats = {"v_char_len": float(len(t)), "v_word_len": float(nw), "v_sent_count": float(ns),
             "v_avg_word_len": float(sum(len(w) for w in words) / nw), "v_avg_sent_len": float(nw / ns),
             "v_num_density": float(100.0 * len(NUMTOK.findall(t)) / nw), "v_pct_count": float(t.count("%")), "v_question": float(t.count("?"))}
    for n, rgx in KW.items():
        feats[n] = float(len(rgx.findall(t)))
    return feats


V_NAMES = ["v_char_len", "v_word_len", "v_sent_count", "v_avg_word_len", "v_avg_sent_len", "v_num_density", "v_pct_count", "v_question"] + list(KW.keys())

EXEC_COLS = ["share_p_consistent", "any_gross_p_error", "share_grim_consistent", "any_grim_failure",
             "share_table_identities_hold", "share_improvement_claims_hold", "share_pct_identities_hold",
             "share_dois_resolve", "share_arxiv_resolve", "year_mismatch_share", "share_repos_exist",
             "share_abstract_numbers_found"]
SURFACE_COLS = ["n_stat_tests", "n_grim_checkable", "n_table_identities", "n_improvement_claims", "n_pct_identities",
                "n_references", "n_dois", "n_arxiv_ids", "n_repo_links", "n_anon_links", "n_abstract_numbers",
                "s_n_pages", "s_n_chars", "s_n_numeric_tokens", "s_n_pvalue_mentions", "s_n_urls"]


def oof_auc(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> float:
    if X.shape[1] == 0 or len(np.unique(y)) < 2:
        return float("nan")
    keep = [j for j in range(X.shape[1]) if np.nanstd(X[:, j]) > 0 and np.isfinite(X[:, j]).sum() >= 5]
    if not keep:
        return float("nan")
    X = X[:, keep]
    n_splits = min(5, len(np.unique(groups)))
    clf = make_pipeline(SimpleImputer(strategy="mean"), StandardScaler(), LogisticRegression(max_iter=2000))
    p = cross_val_predict(clf, X, y, cv=GroupKFold(n_splits=n_splits), groups=groups, method="predict_proba")[:, 1]
    return float(roc_auc_score(y, p))


def uni_auc(x: pd.Series, y: np.ndarray) -> dict:
    m = x.notna().values
    if m.sum() < 20 or len(np.unique(y[m])) < 2 or x[m].nunique() < 2:
        return {"auc": float("nan"), "n": int(m.sum()), "coverage": float(m.mean())}
    return {"auc": float(roc_auc_score(y[m], x[m].values)), "n": int(m.sum()), "coverage": float(m.mean())}


def main():
    F = pd.read_parquet(OUT / "features.parquet")
    cells = load_cells()
    labels = {"verdict": {}, "curation": {}, "revealed": {}}
    ntitle_by_pid = {}
    for r in cells["verdict"]:
        labels["verdict"][r["id"]] = int(float(r["judgement"])); ntitle_by_pid[r["id"]] = r["ntitle"]
    cur_pid_by_nt = {}
    for r in cells["curation"]:
        labels["curation"][r["id"]] = int(float(r["judgement"])); cur_pid_by_nt[r["ntitle"]] = r["id"]
    for r in cells["revealed"]:
        try:
            y = int(float(r["judgement"]))
        except (TypeError, ValueError):
            continue
        if y in (0, 1):
            labels["revealed"][cur_pid_by_nt.get(r["ntitle"], r["id"])] = y
            ntitle_by_pid.setdefault(cur_pid_by_nt.get(r["ntitle"], r["id"]), r["ntitle"])
    # abstracts for V (the scored text of each cell); verdict text = abstract, others TITLE+ABSTRACT
    text_by_pid = {}
    for name in ("verdict", "curation"):
        for r in cells[name]:
            text_by_pid.setdefault(r["id"], r["text"])
    for r in cells["revealed"]:
        text_by_pid.setdefault(cur_pid_by_nt.get(r["ntitle"], r["id"]), r["text"])
    # V bank alignment check
    z = np.load(VAT3Y / "union_scores.npz", allow_pickle=True)
    bank = {str(k): v for k, v in zip(z["ntitle"], z["V"])}

    out = {"exec_cols": EXEC_COLS, "surface_cols": SURFACE_COLS, "v_cols": V_NAMES, "cells": {}}
    for cell in ("verdict", "curation", "revealed"):
        sub = F[(F[f"in_{cell}_sample"] == True) & (F.text_parsed == True)].copy()
        sub["y"] = sub.pid.map(labels[cell])
        sub = sub[sub.y.notna()].copy()
        sub["y"] = sub.y.astype(int)
        if len(sub) < 40:
            out["cells"][cell] = {"n": int(len(sub)), "note": "too few rows"}
            continue
        V = np.array([[v_features(text_by_pid.get(p, ""))[n] for n in V_NAMES] for p in sub.pid], dtype=float)
        # verify against the bank where aligned
        nt = [ntitle_by_pid.get(p) for p in sub.pid]
        al = [(i, bank[t]) for i, t in enumerate(nt) if t in bank]
        maxdiff = float(max((np.abs(V[i] - b).max() for i, b in al), default=float("nan")))
        y = sub.y.values
        groups_nt = np.array([ntitle_by_pid.get(p, p) for p in sub.pid])
        groups_yr = sub.year.values
        E = sub[EXEC_COLS].values.astype(float)
        Sf = sub[SURFACE_COLS].values.astype(float)
        res = {"n": int(len(sub)), "pos_rate": float(y.mean()), "n_years": int(sub.year.nunique()),
               "v_bank_aligned_rows": len(al), "v_bank_max_abs_diff": maxdiff,
               "arms": {}, "arms_leave_years_out": {}, "univariate_exec": {}, "univariate_surface": {}}
        for gname, g, key in (("ntitle", groups_nt, "arms"), ("year", groups_yr, "arms_leave_years_out")):
            res[key] = {"EXEC": oof_auc(E, y, g), "SURFACE": oof_auc(Sf, y, g), "V": oof_auc(V, y, g),
                        "V+EXEC": oof_auc(np.column_stack([V, E]), y, g),
                        "V+SURFACE": oof_auc(np.column_stack([V, Sf]), y, g),
                        "EXEC+SURFACE": oof_auc(np.column_stack([E, Sf]), y, g)}
        for c in EXEC_COLS:
            res["univariate_exec"][c] = uni_auc(sub[c], y)
        for c in SURFACE_COLS:
            res["univariate_surface"][c] = uni_auc(sub[c], y)
        # robustness: pre-decision-clean subset
        cl = sub[sub.pre_decision_clean == True]
        if len(cl) >= 40 and cl.y.nunique() == 2:
            yc = cl.y.values; gc = np.array([ntitle_by_pid.get(p, p) for p in cl.pid])
            Vc = np.array([[v_features(text_by_pid.get(p, ""))[n] for n in V_NAMES] for p in cl.pid], dtype=float)
            Ec = cl[EXEC_COLS].values.astype(float); Sc = cl[SURFACE_COLS].values.astype(float)
            res["pre_decision_clean"] = {"n": int(len(cl)), "pos_rate": float(yc.mean()),
                                        "EXEC": oof_auc(Ec, yc, gc), "SURFACE": oof_auc(Sc, yc, gc), "V": oof_auc(Vc, yc, gc),
                                        "V+EXEC": oof_auc(np.column_stack([Vc, Ec]), yc, gc)}
        # coverage funnel by label (descriptive only; labels are never features)
        allc = F[F[f"in_{cell}_sample"] == True].copy()
        allc["y"] = allc.pid.map(labels[cell])
        allc = allc[allc.y.notna()]
        res["coverage_by_label"] = {str(int(k)): {"sampled": int(len(g)), "arxiv_located": int(g.arxiv_located.sum()),
                                                  "text_parsed": int(g.text_parsed.sum()),
                                                  "post_decision_only": int((g.post_decision_only == True).sum())}
                                    for k, g in allc.groupby("y")}
        out["cells"][cell] = res
    (OUT / "readout.json").write_text(json.dumps(out, indent=2, default=float))
    for cell, r in out["cells"].items():
        if "arms" not in r:
            print(cell, r); continue
        print(f"\n## {cell}: n={r['n']} pos={r['pos_rate']:.3f} (V-bank aligned {r['v_bank_aligned_rows']}, maxdiff {r['v_bank_max_abs_diff']:.2e})")
        print("| arm | OOF AUC (group=ntitle) | OOF AUC (leave-years-out) |")
        print("|---|---|---|")
        for k in r["arms"]:
            print(f"| {k} | {r['arms'][k]:.3f} | {r['arms_leave_years_out'][k]:.3f} |")
        if "pre_decision_clean" in r:
            c = r["pre_decision_clean"]
            print(f"pre-decision-clean subset n={c['n']}: EXEC {c['EXEC']:.3f} SURFACE {c['SURFACE']:.3f} V {c['V']:.3f} V+EXEC {c['V+EXEC']:.3f}")
        print("| EXEC column | univariate AUC | n | coverage |")
        print("|---|---|---|---|")
        for c, u in r["univariate_exec"].items():
            print(f"| {c} | {u['auc']:.3f} | {u['n']} | {u['coverage']:.2f} |")
        print("coverage_by_label", r["coverage_by_label"])


if __name__ == "__main__":
    main()
