#!/usr/bin/env python3
"""Judge-leakage check: reproduce the stored all-criteria readout numbers in the environment that
produced them (the laptop), with rob1e_readout_cells.oof_auc untouched, from the same bundles the
sk3 analysis uses.  Separates a data or protocol mismatch from the fold-assignment difference between
environments (GroupKFold breaks ties between equal-sized groups by an unstable sort, which differs
between numpy 1.26 on the laptop and numpy 2.2 on sk3).  CPU only, a few fits.

Usage: python judge_leakage_laptop_reproduction.py
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import rob1e_readout_cells as R  # noqa: E402

D = {}


def job(a):
    task, frame = a
    d = D[task]
    X = {"V": d["V"], "A": d["A"], "VA": np.column_stack([d["V"], d["A"]])}[frame]
    return task, frame, R.oof_auc(X, d["y"], d["groups"])


def main():
    out = HERE / "judge_leakage_laptop_reproduction.json"
    assert not out.exists(), f"refusing to overwrite {out}"
    stored = {}
    for task in ("jokes_community", "nc_responded", "cw"):
        z = np.load(HERE / f"judge_leakage_bundle_{task}.npz", allow_pickle=True)
        A = z["A_rec"].astype(float)
        A = np.where(np.isfinite(A), A, np.nan)
        keep = R.gate_columns(A)
        D[task] = dict(y=z["y"].astype(int), groups=np.array([str(g) for g in z["groups"]], dtype=object),
                       V=z["V"].astype(float), A=A[:, keep])
        info = json.loads(str(z["info"]))
        if "stored_record_FULL" in info:
            s = info["stored_record_FULL"]
            stored[task] = {"V_lin": s["V_lin"], "V_gbm": s["V_gbm"], "A_lin": s["A_full_lin"],
                            "A_gbm": s["A_full_gbm"], "VA_lin": s["VA_full_lin"], "VA_gbm": s["VA_full_gbm"]}
        else:
            stored[task] = {k: info["stored_record"][k] for k in ("V_lin", "A_lin", "A_gbm", "VA_lin", "VA_gbm")}
    jobs = [(t, f) for t in D for f in ("V", "A", "VA")]
    res = {t: {} for t in D}
    with ProcessPoolExecutor(max_workers=3, mp_context=mp.get_context("fork")) as ex:
        for task, frame, r in ex.map(job, jobs):
            res[task][f"{frame}_lin"], res[task][f"{frame}_gbm"] = r["lin"], r["gbm"]
            print(task, frame, r, flush=True)
    o = {"environment": {"python": sys.version.split()[0], "numpy": np.__version__,
                         "sklearn": __import__("sklearn").__version__},
         "tasks": {t: {"recomputed": res[t], "stored": stored[t],
                       "diff_recomputed_minus_stored": {k: round(res[t][k] - stored[t][k], 5) for k in stored[t]}}
                   for t in D}}
    out.write_text(json.dumps(o, indent=1))
    print(json.dumps({t: o["tasks"][t]["diff_recomputed_minus_stored"] for t in D}, indent=1))


if __name__ == "__main__":
    main()
