#!/usr/bin/env python3
"""BBC most-read, cheaper fallback for gap_bbc_frame_dump_20261213.py (the laptop was heavily loaded on 2026-12-13/14):
the same rows and the same bank, but the articulated model VA and the fused model VAT are fitted with the fixed
gradient-boosting settings of fig3_boot_closure_b3000.py (GroupKFold-5 by group, seeds 0-2, max_iter 300,
learning rate .06, 15 leaves, missing values handled natively) instead of the inner-fold grid of fit_arm.
Output: gap_frames_20261213/bbc_mostread__fixedgbm.npz (+ .meta.json). Used by gap_assemble_perrow_20261213.py only
if the frozen-recipe file bbc_mostread__dump_recipe.npz does not exist.  CPU only.
"""
import json, os, sys, time
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
HERE = Path(__file__).resolve().parent; TD = HERE.parent; FUS = TD / "fusion"; PX = TD / "rung2" / "pools_ext"
OUT = HERE / "gap_frames_20261213"; f = OUT / "bbc_mostread__fixedgbm.npz"; assert not f.exists(), "refusing to overwrite"
sys.path.insert(0, str(PX)); cwd = os.getcwd(); os.chdir(PX)
import tasks2 as T2  # noqa: E402
t0 = time.time(); fr = T2.get("bbc_mostread")["frame"](); os.chdir(cwd)
ids = [str(i) for i in fr["ids"]]; y = np.asarray(fr["y"]).astype(int); groups = np.asarray(fr["groups"]).astype(str); bank = np.asarray(fr["bank"], float)
z = np.load(FUS / "t0_rows" / "bbc_mostread.npz", allow_pickle=True); pos = {str(i): k for k, i in enumerate(z["ids"])}
ix = np.array([pos[i] for i in ids]); assert (z["y"].astype(int)[ix] == y).all(); dense = z["dense"].astype(float)[ix]
gkf = list(GroupKFold(5).split(bank, y, groups))


def oof(X):
    o = np.zeros(len(y))
    for tr, te in gkf:
        o[te] = np.mean([HistGradientBoostingClassifier(max_iter=300, learning_rate=.06, max_leaf_nodes=15, random_state=s).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1] for s in (0, 1, 2)], axis=0)
    return o


VA = oof(bank); print("VA", roc_auc_score(y, VA), flush=True); VAT = oof(np.column_stack([bank, dense])); print("VAT", roc_auc_score(y, VAT), flush=True)
np.savez_compressed(f, y=y, groups=groups, ids=np.asarray(ids), T=dense, VA=VA, VAT=VAT)
m = dict(cell="bbc_mostread", n=int(len(y)), n_groups=int(len(set(groups))), p=int(bank.shape[1]), blocks=[[n, k] for n, k in fr["blocks"]], base=float(y.mean()), auc_T=float(roc_auc_score(y, dense)),
         auc_VA=float(roc_auc_score(y, VA)), auc_VAT=float(roc_auc_score(y, VAT)), recipe="fixed HistGBM (fig3_boot_closure_b3000.py oof), not the fit_arm grid", sec=time.time() - t0)
(OUT / "bbc_mostread__fixedgbm.meta.json").write_text(json.dumps(m, indent=1)); print(json.dumps(m), flush=True)
