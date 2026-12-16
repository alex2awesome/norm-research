#!/usr/bin/env python3
"""Shared plumbing for the fiction/humor V-exec cells (WritingPrompts,
r/Jokes, HashtagWars, caption contests). Mirrors the pattern already used by
methods/vexec/press_deep/{build_features.py,readout.py}: each cell writes
features.parquet + manifest.json + funnel.json (build step) and reads them
back to write readout.json (readout step), 5-fold GroupKFold OOF AUC,
SimpleImputer(mean) -> StandardScaler -> LogisticRegression(max_iter=2000).

No function here ever reads a label/judgement column when computing a
feature -- callers are responsible for keeping outcome-side columns out of
the X matrices they build; oof_auc() takes y explicitly as an argument.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[3]
OUT_ROOT = REPO_ROOT / "outputs/vexec/fiction_humor"
N_SPLITS = 5


def out_dir(cell: str) -> Path:
    d = OUT_ROOT / cell
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, default=_json_default))


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serializable: {type(o)}")


def oof_auc(X, y, groups, n_splits=N_SPLITS):
    """5-fold GroupKFold OOF AUC, SimpleImputer(mean) -> StandardScaler ->
    LogisticRegression(max_iter=2000). Returns (auc, oof_scores) or
    (None, None) if there are too few groups/label classes to run it."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    n_groups = len(set(groups))
    if n_groups < n_splits or len(np.unique(y)) < 2 or len(y) < 20:
        return None, None
    gkf = GroupKFold(n_splits=n_splits)
    oof = np.full(len(y), np.nan)
    for tr, te in gkf.split(X, y, groups):
        if len(np.unique(y[tr])) < 2:
            continue
        pipe = make_pipeline(SimpleImputer(strategy="mean"), StandardScaler(),
                              LogisticRegression(max_iter=2000))
        pipe.fit(X[tr], y[tr])
        oof[te] = pipe.predict_proba(X[te])[:, 1]
    valid = ~np.isnan(oof)
    if valid.sum() < 20 or len(np.unique(y[valid])) < 2:
        return None, None
    return float(roc_auc_score(y[valid], oof[valid])), oof


def univariate_auc(values, y):
    """AUC of a single column against y, skipping NaNs. Returns a dict with
    n_available and auc (or a note if there isn't enough signal)."""
    values = np.asarray(values, dtype=float)
    y = np.asarray(y)
    mask = ~np.isnan(values)
    n_avail = int(mask.sum())
    if n_avail < 10 or len(np.unique(values[mask])) < 2 or len(np.unique(y[mask])) < 2:
        return {"n_available": n_avail, "auc": None,
                "note": "insufficient coverage/variation for a stable AUC"}
    return {"n_available": n_avail, "auc": float(roc_auc_score(y[mask], values[mask]))}


# ---- shared text primitives (kept consistent with the SURFACE V modules
# elsewhere in the repo, e.g. datasets/humor/hashtagwars/va/v_features.py,
# so "word"/"sentence"/"paragraph" mean the same thing across old SURFACE V
# columns and these new EXEC columns) ----
WORD_RE = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?")
# terminal punctuation, optionally followed by a closing quote mark (dialogue
# like `"friend."` needs this or every quoted sentence gets merged with the
# next one), then whitespace or end of string.
SENTENCE_END_RE = re.compile(r"[.!?]+[\"'”’]?(?:\s|$)")


def count_words(text: str) -> int:
    return len(WORD_RE.findall(text or ""))


def count_sentences(text: str) -> int:
    text = (text or "").strip()
    if not text:
        return 0
    n = len(SENTENCE_END_RE.findall(text))
    # a trailing sentence with no terminal punctuation still counts as one
    if not re.search(r"[.!?][\"'”’]?\s*$", text):
        n += 1
    return max(n, 1 if text else 0)


def count_paragraphs(text: str) -> int:
    text = (text or "").strip()
    if not text:
        return 0
    paras = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    return max(len(paras), 1)
