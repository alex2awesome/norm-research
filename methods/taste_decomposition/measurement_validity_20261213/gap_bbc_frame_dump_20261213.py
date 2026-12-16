#!/usr/bin/env python3
"""BBC most-read: per-row held-out scores of the text model T, the articulated model VA and the fused model VAT on
the task's held-out frame E, by the recipe of fusion/goodhart_v2_dump.py (which has no stored dump for this task).

The fusion adapter of this task needs the text model's prediction files, which are not on this laptop, so the frame
is assembled from two files that are:
  bank  rung2/pools_ext/tasks2.py  REG["bbc_mostread"]["frame"]()  -> ids, y, groups, bank [V | A_base | mined rounds] on E
  T     fusion/t0_rows/bbc_mostread.npz  -> ids, y, dense (mean of the three text-model seeds on E), joined by id
VA and VAT are the frozen fit (fusion/direction1_mirror.fit_arm: grouped 5-fold, gradient boosting, seeds 0-2, mean of
the three seeds' out-of-fold scores), exactly as goodhart_v2_dump.py computes them for the other tasks.
Nothing under results/ is written; output: gap_frames_20261213/bbc_mostread__dump_recipe.npz (+ .meta.json).
CPU only.  python3 gap_bbc_frame_dump_20261213.py
"""
import importlib.util, json, os, sys, time
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
HERE = Path(__file__).resolve().parent; TD = HERE.parent; FUS = TD / "fusion"; PX = TD / "rung2" / "pools_ext"
OUT = HERE / "gap_frames_20261213"; OUT.mkdir(exist_ok=True)
f = OUT / "bbc_mostread__dump_recipe.npz"; assert not f.exists(), "refusing to overwrite"
spec = importlib.util.spec_from_file_location("r1_gapbbc", str(FUS / "rung1_selection_regret.py"))
R1 = importlib.util.module_from_spec(spec); sys.modules["r1_gapbbc"] = R1; spec.loader.exec_module(R1); F2 = R1.F2
sys.path.insert(0, str(PX)); cwd = os.getcwd(); os.chdir(PX)
import tasks2 as T2  # noqa: E402
cell = "bbc_mostread"; t0 = time.time()
fr = T2.get(cell)["frame"](); os.chdir(cwd)
ids = [str(i) for i in fr["ids"]]; y = np.asarray(fr["y"]).astype(int); groups = np.asarray(fr["groups"]).astype(str); bank = np.asarray(fr["bank"], float)
z = np.load(FUS / "t0_rows" / f"{cell}.npz", allow_pickle=True); pos = {str(i): k for k, i in enumerate(z["ids"])}
assert len(pos) == len(z["ids"]) and all(i in pos for i in ids), "ids of the frame and of the text-model rows do not match"
ix = np.array([pos[i] for i in ids]); assert (z["y"].astype(int)[ix] == y).all(), "label mismatch on the join"
dense = z["dense"].astype(float)[ix]
print(f"[{cell}] frame {bank.shape}, groups {len(set(groups))}, blocks {fr['blocks']}, family {fr['family']}; T AUC {roc_auc_score(y, dense):.4f}", flush=True)
va, vat, aucs = [], [], []
for s in (0, 1, 2):
    r = F2.fit_arm(fr["family"], bank, dense, y, groups, gbm_seeds=(s,))
    va.append(r["_oof_VA_nl0"]); vat.append(r["_oof_VAT_nl0"]); aucs.append((r["VA_nl_seeds"][0], r["VAT_nl_seeds"][0])); print("seed", s, aucs[-1], flush=True)
VA, VAT = np.mean(va, 0), np.mean(vat, 0)
np.savez_compressed(f, y=y, groups=groups, ids=np.asarray(ids), T=dense, VA=VA, VAT=VAT)
m = dict(cell=cell, n=int(len(y)), n_groups=int(len(set(groups))), p=int(bank.shape[1]), blocks=[[n, k] for n, k in fr["blocks"]], base=float(y.mean()),
         auc_T=float(roc_auc_score(y, dense)), auc_VA=float(roc_auc_score(y, VA)), auc_VAT=float(roc_auc_score(y, VAT)), seed_aucs=aucs, family=fr["family"], sec=time.time() - t0)
(OUT / "bbc_mostread__dump_recipe.meta.json").write_text(json.dumps(m, indent=1)); print(json.dumps(m), flush=True)
