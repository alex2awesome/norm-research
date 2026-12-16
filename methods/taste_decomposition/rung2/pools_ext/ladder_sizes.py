#!/usr/bin/env python3
"""Criteria ladder for the generator size ladder (2026-11-18): the articulated model refitted on k of its criteria,
scored on the candidates of all 20 ladder generators (nine tasks). CPU only.

Same procedure and the SAME draws of criteria as ladder_ext.py (k = 4, 8, 16, 32, 64 where k < p, three draws each, the
random stream seeded by the task name), so column j here is the model of column j of ladder/ladder_<task>.npz; only the
candidates differ (every scored tag of sizes_readout_lib.TAGS instead of the first open-model pools). The fused model is
not refitted here.
  python3 ladder_sizes.py [--workers 6]   -> ladder/ladder_sizes_<task>.npz (ids, VA), ladder/ladder_sizes_<task>.json
"""
import argparse, csv, hashlib, json, os, sys, time, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent.parent / "fusion"))
csv.field_size_limit(10 ** 9)
OUT = HERE / "ladder"; K_LADDER, N_REPS = (4, 8, 16, 32, 64), 3


def run(task):
    f = OUT / f"ladder_sizes_{task}.npz"
    if f.exists(): return task, "exists", 0.0
    warnings.filterwarnings("ignore"); t0 = time.time()
    try:
        import ladder_ext as LE, select_multi as SM
        from sizes_readout_lib import TAGS
        F = SM.frame(task); Cs, ids, used = [], [], []
        for tag in TAGS:
            fs, fb = HERE / f"select_scores_{task}__{tag}.csv", HERE / f"bank_scores_{task}__{tag}.npz"
            if not (fs.exists() and fb.exists()): continue
            src = ",".join(dict.fromkeys(r["family"] for r in csv.DictReader(open(fs)) if r["kind"] == "gen"))          # the sources in the order they were scored
            d = SM.load_tag(task, tag, src, F); g = np.array([it["kind"] == "gen" for it in d["items"]])
            Cs.append(d["C"][g]); ids += [it["id"] for it, k in zip(d["items"], g) if k]; used.append(f"{tag}:{src}")
        C = np.vstack(Cs); bank, y, groups = F["bank"], np.asarray(F["y"]).astype(int), F["groups"]; p = bank.shape[1]
        rng = np.random.default_rng(int(hashlib.sha256(f"ladder-ext|{task}".encode()).hexdigest()[:8], 16))            # ladder_ext.py's stream
        pts = [dict(k=k, rep=r, cols=np.sort(rng.choice(p, k, replace=False)).tolist()) for k in K_LADDER if k < p for r in range(N_REPS)]
        old = json.load(open(OUT / f"ladder_{task}.json"))["points"]
        assert all(a["cols"] == b["cols"] for a, b in zip(pts, old)), "the draws of criteria differ from ladder_ext.py's"
        VA = np.full((len(C), len(pts)), np.nan)
        for j, pt in enumerate(pts):
            cols = np.array(pt["cols"]); VA[:, j], pt["auc_VA"] = LE.fit_va(bank[:, cols], C[:, cols], y, groups, F["family"], (0,))
        np.savez_compressed(OUT / f".ladder_sizes_{task}.tmp.npz", ids=np.array(ids), VA=VA); os.replace(OUT / f".ladder_sizes_{task}.tmp.npz", f)
        json.dump(dict(task=task, p=p, family=F["family"], tags=used, points=pts, n_candidates=len(ids), seconds=round(time.time() - t0)), open(OUT / f"ladder_sizes_{task}.json", "w"))
        return task, f"done p={p} points={len(pts)} candidates={len(ids)}; largest AUC difference from ladder_ext.py {max(abs(a['auc_VA'] - b['auc_VA']) for a, b in zip(pts, old)):.1e}", time.time() - t0
    except Exception as e:
        import traceback
        return task, "FAILED " + type(e).__name__ + ": " + str(e)[:200] + " | " + traceback.format_exc(limit=3).replace("\n", " / ")[-300:], time.time() - t0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=6); ap.add_argument("--tasks", default=""); a = ap.parse_args()
    from sizes_readout_lib import TASKS
    tasks = a.tasks.split(",") if a.tasks else list(TASKS)
    print(f"{time.strftime('%H:%M:%S')} criteria ladder for {len(tasks)} tasks, {a.workers} workers", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        for task, msg, sec in ex.map(run, tasks): print(f"{time.strftime('%H:%M:%S')} {task:32s} {msg}  ({sec:.0f} s)", flush=True)
    print("LADDER_SIZES_DONE", flush=True)
