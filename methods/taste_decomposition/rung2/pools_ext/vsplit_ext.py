#!/usr/bin/env python3
"""Verifiable part against judged part of the articulated model, per task of the pool extension (CPU only).

Each task's bank has a verifiable block V (programmatic checks, the first nV columns) and judged criteria (the rest).
Two refits of the articulated model with select_ext.py's procedure (as ladder_ext.fit_va, one seed):
  V only   the model a verifier-only reward would give
  A only   the judged criteria without the programmatic checks
Each is scored on every candidate of the open-model pools. The readout (vsplit_readout in ladder_readout_ext.py) asks
what the pick of each loses on the tacit axis, on the plane of the full articulated model.

  python3 vsplit_ext.py [--tasks t1,t2] [--workers 8]   -> ladder/vsplit_<task>.npz, ladder/vsplit_<task>.json
"""
import argparse, json, os, sys, time, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ladder_ext as L


def run(task):
    f = L.OUT / f"vsplit_{task}.npz"
    if f.exists(): return task, "exists", 0.0
    warnings.filterwarnings("ignore"); t0 = time.time()
    try:
        d = L.load(task); bank, C, y, groups, nV = d["bank"], d["C"], d["y"], d["groups"], d["nV"]; p = bank.shape[1]
        if nV == 0 or nV == p: return task, f"skipped: nV={nV} of p={p}", time.time() - t0
        sV, aucV = L.fit_va(bank[:, :nV], C[:, :nV], y, groups, d["family"], (0,)); sA, aucA = L.fit_va(bank[:, nV:], C[:, nV:], y, groups, d["family"], (0,))
        np.savez_compressed(L.OUT / f".vsplit_{task}.tmp.npz", ids=np.array([it["id"] for it in d["items"]]), V=sV, A=sA); os.replace(L.OUT / f".vsplit_{task}.tmp.npz", f)
        json.dump(dict(task=task, p=p, nV=nV, auc_V=aucV, auc_A=aucA, seconds=round(time.time() - t0)), open(L.OUT / f"vsplit_{task}.json", "w"))
        return task, f"done nV={nV} p={p} auc V {aucV:.3f} A {aucA:.3f}", time.time() - t0
    except Exception as e:
        import traceback
        return task, "FAILED " + type(e).__name__ + ": " + str(e)[:160] + " | " + traceback.format_exc(limit=3).replace("\n", " / ")[-240:], time.time() - t0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--tasks", default=""); ap.add_argument("--workers", type=int, default=8); a = ap.parse_args()
    RES = HERE.parent.parent / "results" / "goodhart_v2"
    tasks = a.tasks.split(",") if a.tasks else [t for t in json.load(open(RES / "pool_plane_ext.json")) if (HERE / f"select_scores_{t}__open.csv").exists()]
    print(f"{time.strftime('%H:%M:%S')} V / A split for {len(tasks)} tasks, {a.workers} workers", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        for task, msg, sec in ex.map(run, tasks):
            print(f"{time.strftime('%H:%M:%S')} {task:32s} {msg}  ({sec:.0f} s)", flush=True)
    print("VSPLIT_EXT_DONE", flush=True)
