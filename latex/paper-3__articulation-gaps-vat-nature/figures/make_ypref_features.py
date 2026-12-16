#!/usr/bin/env python3
"""Fig 3 v2 — WHICH criteria matter flips with the preference variable.

For each domain's strict-common item set (same items, two y's), compute each
metric's univariate AUC under both y's; show the most divergent metrics as
Delta-AUC = AUC(y2) - AUC(y1) with bootstrap 95% CIs (item resampling, B=600).
Selection: top-6 by |Delta| in each direction (selection on the full sample;
CIs describe stability of the SELECTED contrasts — stated in caption).

Panels: (a) academia curation vs revealed (2,202 shared ICLR papers);
        (b) N&C outcome vs agreement (4,764 shared comments).
Data: vat_3y/union_scores.npz + y jsonls; v4 shards + labels (same loaders as
the frozen aggregations). Dot color = instrument family (V green / A amber).
"""
import json
import sys
import hashlib
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

ROOT = Path("/Users/spangher/Projects/stanford-research/norm-research")
C_V, C_A = "#3a7d44", "#d99000"
B = 600
rng = np.random.default_rng(0)


def median_impute(M):
    M = M.astype(float).copy()
    for j in range(M.shape[1]):
        col = M[:, j]
        nn = col[~np.isnan(col)]
        med = np.median(nn) if len(nn) else 0.0
        col[np.isnan(col)] = med
    return M


def auc_vec(F, y):
    out = np.full(F.shape[1], .5)
    for j in range(F.shape[1]):
        if F[:, j].std() > 0:
            out[j] = roc_auc_score(y, F[:, j])
    return out


def boot_delta(F, y1, y2, cols):
    n = len(y1)
    deltas = np.empty((B, len(cols)))
    for b in range(B):
        idx = rng.integers(0, n, n)
        ya, yb = y1[idx], y2[idx]
        if len(set(ya)) < 2 or len(set(yb)) < 2:
            deltas[b] = np.nan
            continue
        for k, j in enumerate(cols):
            col = F[idx, j]
            if col.std() == 0:
                deltas[b, k] = 0.0
            else:
                deltas[b, k] = roc_auc_score(yb, col) - roc_auc_score(ya, col)
    return np.nanpercentile(deltas, [2.5, 97.5], axis=0)


# ------------------------------------------------------------- academia ---
def load_academia():
    D = ROOT / "datasets/peer-review/vat_3y"
    z = np.load(D / "union_scores.npz", allow_pickle=True)
    X, Vf, nt = z["X"], z["V"], z["ntitle"]
    a_names = [str(s) for s in z["a_names"]]
    v_names = [str(s) for s in z["v_names"]]
    idx = {nt[i]: i for i in range(len(nt))}
    ymap = {}
    for name in ["curation", "revealed"]:
        m = {}
        for line in open(D / f"{name}.jsonl"):
            r = json.loads(line)
            try:
                yv = int(float(r.get("judgement")))
            except (TypeError, ValueError):
                continue
            if r.get("ntitle") in idx and yv in (0, 1):
                m[r["ntitle"]] = yv
        ymap[name] = m
    common = sorted(set(ymap["curation"]) & set(ymap["revealed"]))
    rows = np.array([idx[k] for k in common])
    F = np.column_stack([median_impute(Vf[rows]), median_impute(X[rows])])
    names = [("V", n) for n in v_names] + [("A", n) for n in a_names]
    y1 = np.array([ymap["curation"][k] for k in common])
    y2 = np.array([ymap["revealed"][k] for k in common])
    return F, names, y1, y2, len(common)


# ------------------------------------------------------------------ N&C ---
def load_nc():
    D = ROOT / "datasets/notice-and-comment/v4"
    sys.path.insert(0, str(D))
    from aggregate_nc_multiy import (MATCHED_SHARDS, SAMPLE_JSONL, LABELS_FULL,
                                     load_shard_scores, load_jsonl_texts, load_label_ys)
    from aggregate_vat_nc import v_features, V_NAMES
    X_m, _, _, a_names = load_shard_scores(MATCHED_SHARDS)
    text_m = load_jsonl_texts(SAMPLE_JSONL)
    label_ys = load_label_ys(LABELS_FULL)
    ids = [d for d in X_m if d in label_ys
           and label_ys[d]["outcome_majority"] in (0, 1)
           and label_ys[d]["agree_vs_disagree"] in (0, 1)]
    A = median_impute(np.array([X_m[d] for d in ids]))
    V = median_impute(np.array([[v_features(text_m.get(d, ""))[n] for n in V_NAMES]
                                for d in ids]))
    F = np.column_stack([V, A])
    names = [("V", n) for n in V_NAMES] + [("A", n) for n in a_names]
    y1 = np.array([label_ys[d]["outcome_majority"] for d in ids])
    y2 = np.array([label_ys[d]["agree_vs_disagree"] for d in ids])
    return F, names, y1, y2, len(ids)


def shorten(n, maxlen=34):
    n = n.replace("v_", "").replace("_", " ")
    return (n[:maxlen - 1] + "…") if len(n) > maxlen else n


PANELS = [
    ("(a) Academia — curation vs. revealed", load_academia,
     "favors curation  $\\leftarrow$", "$\\rightarrow$  favors revealed"),
    ("(b) Notice & comment — outcome vs. agreement", load_nc,
     "favors outcome  $\\leftarrow$", "$\\rightarrow$  favors agreement"),
]

plt.rcParams.update({"font.size": 10.5, "axes.linewidth": .7,
                     "font.family": "serif", "mathtext.fontset": "dejavuserif"})
fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.3))

for ax, (title, loader, lab_l, lab_r) in zip(axes, PANELS):
    F, names, y1, y2, n = loader()
    a1, a2 = auc_vec(F, y1), auc_vec(F, y2)
    d = a2 - a1
    order = np.argsort(d)
    picks = list(order[:6][::-1]) + list(order[-6:][::-1])  # 6 each direction, sorted
    lo, hi = boot_delta(F, y1, y2, picks)
    ypos = np.arange(len(picks))[::-1]
    for k, j in enumerate(picks):
        fam, nm = names[j]
        c = C_V if fam == "V" else C_A
        ax.plot([lo[k], hi[k]], [ypos[k]] * 2, "-", color=c, lw=1.6, alpha=.55,
                solid_capstyle="round", zorder=3)
        ax.scatter([d[j]], [ypos[k]], s=34, color=c, zorder=4)
        star = "" if lo[k] <= 0 <= hi[k] else "*"
        ax.text(-.005 if d[j] > 0 else .005, ypos[k],
                shorten(nm) + star, ha="right" if d[j] > 0 else "left",
                va="center", fontsize=8.0,
                color="#333333")
    ax.axvline(0, color="#444444", lw=.8, zorder=2)
    ax.set_yticks([])
    ax.set_xlabel("$\\Delta$ univariate AUC between preference variables", fontsize=9.5)
    ax.set_title(f"{title}   (n={n:,})", fontsize=10.5)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.xaxis.grid(True, lw=.35, color="#e4e4e4")
    ax.set_axisbelow(True)
    xmax = max(abs(lo).max(), abs(hi).max()) * 1.65
    ax.set_xlim(-xmax, xmax)
    ax.set_ylim(-.8, len(picks) - .2)
    ax.text(.02, 1.0, lab_l, transform=ax.transAxes, fontsize=8.6,
            color="#666666", ha="left", va="bottom")
    ax.text(.98, 1.0, lab_r, transform=ax.transAxes, fontsize=8.6,
            color="#666666", ha="right", va="bottom")
    print(title, "done")

# family legend
axes[0].scatter([], [], color=C_V, label="V — verifier feature")
axes[0].scatter([], [], color=C_A, label="A — articulated criterion")
axes[0].legend(loc="lower right", frameon=False, fontsize=8.6, handletextpad=.3)

fig.tight_layout(pad=.6)
out = __file__.replace("make_ypref_features.py", "ypref_features.pdf")
fig.savefig(out, bbox_inches="tight")
print("wrote", out)
