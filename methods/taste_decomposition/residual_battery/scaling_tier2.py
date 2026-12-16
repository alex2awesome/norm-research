"""Ledger-only held-out frames, joined to frozen banks with explicit provenance."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import scaling_builders as B

# Corrected populations only; superseded v1 removal and SI banks are excluded.
CONFIG = {
    "mathse_bounty": ("datasets/math-se/mathse_bounty/dense_standard_mathse_bounty", "va_gemma_banks_mathse_bounty", "mathse_bounty", "bounty", True),
    "so_bounty": ("datasets/stackoverflow-votes/so_bounty/dense_standard_so_bounty", "va_gemma_banks_so_bounty", "so_bounty", "bounty", True),
    "so_accepted": ("datasets/stackoverflow-votes/so_accepted/dense_standard_so_accepted_qtrunc", "va_gemma_banks_so_votes", "so_votes", "accepted_verdict", True),
    "so_votes": ("datasets/stackoverflow-votes/va/dense_standard_so_votes_qtrunc", "va_gemma_banks_so_votes", "so_votes", "vote_score", True),
    "kindle_scout": ("datasets/creative-writing/kindle_scout_cell/dense_standard_kindle_scout", "va_gemma_banks_scaleupC", "kindle_scout", "publisher_accept", False),
    "jokes_removal_v2": ("datasets/humor/reddit_jokes/dense_standard_jokes_removal_v2", "va_gemma_banks_scaleupC", "jokes_removal_v2", "removed", False),
    "rr_community": ("datasets/creative-writing/royalroad_community_cell/dense_standard_rr_community", "va_gemma_banks_scaleupC", "rr_community", "followers_above_stratum_median", False),
    "si_v2": ("datasets/humor/style_invitational/va_v2/dense_standard_si_clean", "va_gemma_banks_si_v2", "si_v2", "top_tier", True),
    "journalism_tweets": ("datasets/journalism-tweets/va_v3/dense_standard_journalism_tweets_v3", "va_gemma_banks_tweets_v3", "journalism_tweets", "engagement", False),
    "chandra_cw_v2": ("datasets/prior_norms_cells/dense_standard_chandra_cw_v2", "va_gemma_banks_scaleupC", "chandra_cw_v2", "removed", True),
    "chandra_humor_v2": ("datasets/prior_norms_cells/dense_standard_chandra_humor_v2", "va_gemma_banks_scaleupC", "chandra_humor_v2", "removed", True),
}


def modal_share(col):
    col = col.copy()
    good = np.isfinite(col)
    col[~good] = np.median(col[good]) if good.any() else .5
    return np.unique(col, return_counts=True)[1].max() / len(col)


def dense_frame(directory):
    """Check every seed against split labels AND groups; never positional-join blindly."""
    seeds = [s for s in (42, 1, 2) if (directory / f"rm_out_seed{s}/preds_eval.csv").exists()
             and (directory / f"rm_out_seed{s}/preds_test.csv").exists()]
    if not seeds:
        raise FileNotFoundError(f"No complete dense predictions in {directory}")
    frames = []
    for split in ("eval", "test"):
        sp = pd.read_csv(directory / "split" / f"{split}.csv", dtype={"row_id": str, "group": str})
        preds = []
        for seed in seeds:
            p = pd.read_csv(directory / f"rm_out_seed{seed}/preds_{split}.csv", dtype={"group": str})
            assert len(p) == len(sp), f"{directory}/{split}/{seed}: row count"
            for col in ("judgement", "group"):
                assert col in p, f"{directory}: predictions lack {col} verification"
                assert np.array_equal(p[col].values, sp[col].values), f"{directory}/{split}/{seed}: {col} mismatch"
            preds.append(p["prob"].to_numpy(float))
        sp["dense"] = np.mean(preds, axis=0)
        sp["dense_split"] = split
        frames.append(sp)
    df = pd.concat(frames, ignore_index=True)
    assert not df.row_id.duplicated().any(), f"{directory}: duplicate E ids"
    assert np.isfinite(df.dense).all(), f"{directory}: missing dense probabilities"
    train = pd.read_csv(directory / "split/train.csv", usecols=["row_id"], dtype=str)
    assert not set(train.row_id) & set(df.row_id), f"{directory}: train/E overlap"
    return df, seeds


def build_tier2(cell):
    dense_path, bank_path, bank_name, label, collapse = CONFIG[cell]
    bank, block = B.standard_bank(cell)
    SC = B.R._mod(B.TD / "scaleupC_layer1.py", "scale_tier2_bank", [B.TD])
    meta, A, V, groups, _, ids = SC.load_scaleupC_bank(bank_name, out=B.ROOT / "outputs" / bank_path)
    y = np.array(meta["ys"][label], dtype=float)
    selected = np.isfinite(y)
    ids, groups, y, A, V = np.asarray(ids).astype(str)[selected], np.asarray(groups).astype(str)[selected], y[selected].astype(int), A[selected], V[selected]
    assert len(set(ids)) == len(ids), f"{cell}: duplicate bank ids"
    assert [c["name"] for c in block["crits"]] == list(meta["a_names"]), f"{cell}: frozen rubric order mismatch"
    keep = np.array([modal_share(A[:, j]) <= .98 for j in range(A.shape[1])]) if collapse else np.ones(A.shape[1], bool)
    dropped = [c["id"] for c, k in zip(block["crits"], keep) if not k]
    A = A[:, keep]
    block["crits"] = [c for c, k in zip(block["crits"], keep) if k]
    df, seeds = dense_frame(B.ROOT / dense_path)
    pos = {i: j for j, i in enumerate(ids)}
    missing = sorted(set(df.row_id) - set(pos))
    assert not missing, f"{cell}: {len(missing)} held-out rows missing from bank: {missing[:3]}"
    idx = np.array([pos[i] for i in df.row_id])
    assert np.array_equal(y[idx], df.judgement.astype(int)), f"{cell}: bank/dense label mismatch"
    # Canonical bank groups are the frozen aggregation units, which can differ
    # from dense split group labels (e.g. genre stratification).
    items = {str(r["id"]): r for r in bank["items"]}
    assert len(items) == len(bank["items"]), f"{cell}: duplicate source ids"
    rows, docs = [], {}
    for rid, yy, group, text in zip(df.row_id, y[idx], groups[idx], df.text.astype(str)):
        row = dict(items[rid]); row.update(id=rid, y=int(yy), group=group)
        row.setdefault("text", text)
        rows.append(row); docs[rid] = text
    f = dict(ids=df.row_id.to_numpy(str), uids=np.array([f"{cell}:{i}" for i in df.row_id]),
             y=y[idx], groups=groups[idx], dense=df.dense.to_numpy(float),
             V=V[idx], A=A[idx], nuis=np.empty((len(idx), 0)), family="impute_perfold", tier=2,
             a_indicators=0, metadata=dict(dense_directory=dense_path, dense_seeds=seeds,
                                         bank_directory=bank_path, collapse_dropped=dropped,
                                         dense_split=df.dense_split.tolist(),
                                         small_E_warning=len(idx)<500),
             join=dict(n_E=len(idx), labels_equal=True, train_E_disjoint=True))
    item_field = next(k for k in ("answer", "headline", "text") if k in rows[0])
    return dict(cell=cell, rows=rows, blocks=[block], n_v=V.shape[1], max_model_len=8192,
                frame=f, item_field=item_field, holistic=dict(question=B.R._question(cell), docs=docs))
