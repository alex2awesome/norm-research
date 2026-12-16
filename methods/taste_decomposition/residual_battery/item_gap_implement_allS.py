#!/usr/bin/env python3
"""All-items deconfounding on ALL spurious channels (ledger + new), from the predictions saved by
item_gap_implement_v2.py (implement_preds.npz). No refits. The unseen-only readouts in implement_readout.json drop the
high-gap and articulable groups, which removes the items where the full model wins, so they are biased against it; this
script reads every frame on all items. Usage: ITEM_GAPS_OUT=item_gaps_v2 python item_gap_implement_allS.py --cell X
Output: adds "within_strata_allS_all_items" and "residualized_allS_all_items" to annot/implement_readout.json."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
TD = HERE.parent
REPO = Path(os.environ.get("NR_REPO", TD.parents[1]))
OUT = REPO / "outputs" / os.environ.get("ITEM_GAPS_OUT", "item_gaps_v2")


def _mod(path, alias):
    spec = importlib.util.spec_from_file_location(alias, str(path)); m = importlib.util.module_from_spec(spec)
    sys.modules[alias] = m; spec.loader.exec_module(m); return m


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cell", required=True); cell = ap.parse_args().cell
    NU = _mod(HERE / "item_gap_nuisance.py", "item_gap_nuisance_mod"); PV = _mod(HERE / "item_gap_prevalence.py", "item_gap_prevalence_mod")
    z = np.load(OUT / cell / "annot" / "implement_preds.npz", allow_pickle=True)
    ids = [str(i) for i in z["ids"]]; y = z["y"].astype(int)
    preds = {k: z[k] for k in z.files if k not in ("ids", "y", "unseen")}
    items, _g, feat = PV.load_task(cell)
    assert items.id.tolist() == ids
    groups = items.group.astype(str).to_numpy()
    S = []
    for prop in PV.P.get(cell, []):
        label, bin_, method, spec = prop
        if bin_ != "SPURIOUS" or method == "none":
            continue
        v = PV.indicator(cell, items, prop, feat)
        if v is not None and np.nanstd(v) > 0:
            S.append(v)
    rp = OUT / cell / "annot" / "implement_readout.json"; res = json.loads(rp.read_text())
    if S:
        Z = np.column_stack(S)
        b = [j for j in range(Z.shape[1]) if set(np.unique(Z[np.isfinite(Z[:, j]), j])) <= {0.0, 1.0}]
        b = sorted(b, key=lambda j: -np.nanmean(Z[:, j]))[:4]
        if b:
            key = np.array(["|".join(str(int(Z[i, j])) if np.isfinite(Z[i, j]) else "na" for j in b) for i in range(len(y))])
            res["within_strata_allS_all_items"] = {k: NU.within_auc(y, np.asarray(v, float), key) for k, v in preds.items()}
        Zf = np.where(np.isnan(Z), np.nanmedian(Z, axis=0), Z)
        res["residualized_allS_all_items"] = {k: float(roc_auc_score(y, NU.residualize(NU.logit(np.asarray(v, float)), Zf, groups))) for k, v in preds.items()}
        for fr in ("within_strata_allS_all_items", "residualized_allS_all_items"):
            f = res.get(fr)
            if not f:
                continue
            for tag in ("bank", "bankpM"):
                if f.get(f"VA_{tag}") is not None:
                    f[f"gap[{tag}]"] = max(f["T"], f[f"VAT_{tag}"]) - f[f"VA_{tag}"]
    rp.write_text(json.dumps(res, indent=1))
    print(json.dumps({"cell": cell, **{fr: {k: round(v, 3) for k, v in (res.get(fr) or {}).items() if k.startswith("gap")} for fr in ("within_strata_allS_all_items", "residualized_allS_all_items")}}), flush=True)


if __name__ == "__main__":
    main()
