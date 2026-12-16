#!/usr/bin/env python3
"""Score an exported text file with a dense model on a box that has no task registry (2026-11-16, sk1 while sk3's GPU driver is hung).

  CUDA_VISIBLE_DEVICES=<card> <env>/bin/python score_texts_box.py --job <dense_job.json> --root <repo root on the box> --out <probs.json>

The job file comes from `dense_score_ext.py --task T --sources S --tag G --export-texts <dense_job.json>` (laptop). For every model
directory of the job (relative to --root) this calls methods/dense/train_reward_model.score_texts, the function a direct run uses,
with the job's max_length and batch size. The output carries the texts' digest, so `dense_score_ext.py --import-probs` can verify it."""
import argparse, json, socket, sys, time
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--job", required=True); ap.add_argument("--root", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args(); J = json.load(open(a.job)); root = Path(a.root)
sys.path.insert(0, str(root / "methods/dense"))
from train_reward_model import score_texts
t0 = time.time(); P = []
for md in J["model_dirs"]:
    assert (root / md).is_dir(), f"missing model directory {root / md}"
    P.append([float(x) for x in score_texts(str(root / md), J["texts"], max_length=J["max_length"], batch_size=J["batch_size"])])
    assert len(P[-1]) == J["n"]
json.dump(dict(task=J["task"], tag=J["tag"], model_dirs=J["model_dirs"], max_length=J["max_length"], n=J["n"], sha256=J["sha256"], probs=P,
               host=socket.gethostname(), seconds=round(time.time() - t0)), open(a.out, "w"))
print(f"SCORE_TEXTS_DONE {J['task']} {J['tag']}: {J['n']} texts x {len(P)} model(s), {round(time.time() - t0)} s", flush=True)
