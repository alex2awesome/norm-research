#!/usr/bin/env python3
"""SAE-pilot stage B (2026-09-02): mine gap-carrying features from the
base->LoRA activation delta, cw_community.

Input: cw_activations.npz (stage A). Substrate = acts_T - acts_B at layer 16
(delta-crosscoder spirit: the representation change preference training
added). A BatchTopK sparse autoencoder (dict 1024, k=16) is trained on the
delta; every feature is then screened for label signal BEYOND the certified
articulated bank: cross-fitted (GroupKFold-5 by prompt_id) linear
residualization of the feature on the 144-column bank, then AUC of the
residual against y. Null calibration by within-fold label permutation.

EXPLORATORY (dataset-first protocol): output is a ranked feature list +
max/min-activating examples for verbalization. No confirmatory claim is made
here — transfer tests (implementing verbalizations as criteria and scoring
held-out) are the confirmatory stage.

CPU/MPS, local. Usage: python3 sae_screen_cw.py
"""
import json
import sys
import importlib.util
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
FUS = HERE.parent / "fusion"
LAYER_IDX = 1          # layers saved = (8, 16, 24) -> index 1 = layer 16
DICT, K, EPOCHS, SEED = 1024, 16, 60, 0
TOPN_REPORT = 25


def _mod(p, a):
    spec = importlib.util.spec_from_file_location(a, str(p))
    m = importlib.util.module_from_spec(spec)
    sys.modules[a] = m
    spec.loader.exec_module(m)
    return m


class TopKSAE(nn.Module):
    def __init__(self, d_in, d_dict, k):
        super().__init__()
        self.k = k
        self.enc = nn.Linear(d_in, d_dict)
        self.dec = nn.Linear(d_dict, d_in, bias=True)
        with torch.no_grad():
            self.dec.weight.data = self.enc.weight.data.T.clone()

    def encode(self, x):
        a = torch.relu(self.enc(x))
        if self.k < a.shape[1]:
            thr = a.topk(self.k, dim=1).values[:, -1:]
            a = a * (a >= thr)
        return a

    def forward(self, x):
        a = self.encode(x)
        return self.dec(a), a


def main():
    z = np.load(HERE / "cw_activations.npz", allow_pickle=True)
    delta = (z["acts_T"][:, LAYER_IDX].astype(np.float32)
             - z["acts_B"][:, LAYER_IDX].astype(np.float32))
    ids_cap = [str(s) for s in z["ids"]]

    F2 = _mod(FUS / "f2_deconf.py", "f2_deconf_sae")
    meta, ids_E, y, groups, dense, _ = F2.load_E("cw_community")
    a = F2.F2C.ADAPTERS["cw_community"]()
    bank, _n, _j = F2.align("cw_community", a, ids_E, y, groups)
    pos = {i: k for k, i in enumerate(ids_cap)}
    order = np.array([pos[str(i)] for i in ids_E])
    X = delta[order]
    y = np.asarray(y).astype(int)
    groups = np.asarray([str(g) for g in groups])
    print(f"n={len(y)} d={X.shape[1]} bank_cols={bank.shape[1]}", flush=True)

    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xn = torch.tensor((X - mu) / sd)
    torch.manual_seed(SEED)
    sae = TopKSAE(X.shape[1], DICT, K)
    opt = torch.optim.Adam(sae.parameters(), lr=1e-3)
    n = len(Xn)
    for ep in range(EPOCHS):
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, 256):
            xb = Xn[perm[i:i + 256]]
            rec, _ = sae(xb)
            loss = ((rec - xb) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss) * len(xb)
        if ep % 10 == 0:
            print(f"ep{ep} mse={tot/n:.4f}", flush=True)
    with torch.no_grad():
        F = sae.encode(Xn).numpy()
    alive = F.std(0) > 1e-6
    print(f"alive features: {alive.sum()}/{DICT}", flush=True)

    # cross-fitted residualization of each feature on the bank
    Bf = np.nan_to_num(bank, nan=np.nanmedian(bank))
    resid = np.zeros_like(F)
    gkf = list(GroupKFold(5).split(F, y, groups))
    for tr, te in gkf:
        r = Ridge(alpha=10.0).fit(Bf[tr], F[tr])
        resid[te] = F[te] - r.predict(Bf[te])

    rows = []
    rng = np.random.default_rng(0)
    yperm = y.copy()
    null_aucs = []
    for _ in range(20):
        for tr, te in gkf:
            yperm[te] = rng.permutation(y[te])
        j = rng.integers(0, alive.sum())
        col = resid[:, np.flatnonzero(alive)[j]]
        null_aucs.append(abs(roc_auc_score(yperm, col) - .5))
    null95 = float(np.quantile(null_aucs, .95))

    for j in np.flatnonzero(alive):
        raw = abs(roc_auc_score(y, F[:, j]) - .5) + .5
        res = abs(roc_auc_score(y, resid[:, j]) - .5) + .5
        rows.append(dict(feat=int(j), auc_raw=float(raw), auc_resid=float(res),
                         act_rate=float((F[:, j] > 0).mean())))
    rows.sort(key=lambda r: -r["auc_resid"])

    texts = None
    import pandas as pd
    df = pd.read_csv(HERE.parent / "closure/cw_community/cw_honest_population.csv")
    tmap = dict(zip(df["id"].astype(str), df["text"].astype(str)))
    texts = [tmap[str(i)] for i in ids_E]

    report = dict(design="SAE pilot stage B, exploratory", layer=16,
                  dict_size=DICT, k=K, n_alive=int(alive.sum()),
                  null95_resid_auc_excess=null95, features=rows[:200])
    exemplars = {}
    for r in rows[:TOPN_REPORT]:
        j = r["feat"]
        o = np.argsort(-F[:, j])
        hi = [texts[i][:900] for i in o[:8]]
        lo = [texts[i][:900] for i in o[-8:] if F[o[-1], j] == 0][:8]
        exemplars[str(j)] = dict(**r, top_activating=hi, non_activating=lo,
                                 top_y=[int(y[i]) for i in o[:8]])
    json.dump(report, open(HERE / "sae_screen_cw.json", "w"), indent=1)
    json.dump(exemplars, open(HERE / "sae_exemplars_cw.json", "w"), indent=1)
    print("top 10 by residual AUC (null95 excess = %.3f):" % null95, flush=True)
    for r in rows[:10]:
        print(f"  feat {r['feat']:4d} raw {r['auc_raw']:.3f} "
              f"resid {r['auc_resid']:.3f} act {r['act_rate']:.2f}", flush=True)
    print("SAE_SCREEN_DONE", flush=True)


if __name__ == "__main__":
    main()
