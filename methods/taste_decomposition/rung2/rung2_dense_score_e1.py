#!/usr/bin/env python3
"""RUNG 2 E1 — score candidates + real pool items with the cell's certified dense model
(Llama-3.1-8B LoRA reward model, seed 42), rendered EXACTLY like its training rows (the
population `text`: jokes = "title body"; Math.SE = "QUESTION: <title>\\n\\nANSWER:\\n<answer>").
A blinded battery of 100 real held-out positives + 100 negatives (dense_split eval/test, not
in any pool) is scored in the same pass; its AUC must sit near the registered single-seed
test AUC (jokes .724, Math.SE .647) or the pass is void.

Run on sk2 (GPU 3), env with peft:
  HF_HUB_OFFLINE=1 HF_HUB_CACHE=/lfs/skampere2/0/shared_hf_cache NR_REPO=... CUDA_VISIBLE_DEVICES=3 \
    <env>/bin/python rung2_dense_score_e1.py --cell jokes
"""
from __future__ import annotations

import argparse, csv, importlib.util, json, os, random, sys, time
from pathlib import Path

import numpy as np

REPO = Path(os.environ.get("NR_REPO", Path(__file__).resolve().parents[3]))
HERE = REPO / "methods/taste_decomposition/rung2"; CL = REPO / "methods/taste_decomposition/closure"
MODEL = {"jokes": REPO / "datasets/humor/reddit_jokes/dense_standard/rm_out_seed42/best_model",
         "mathse": REPO / "datasets/math-stackexchange/v2_va/dense_standard_mathse_vote_score/rm_out_seed42/best_model"}
POP = {"jokes": CL / "jokes_community/jokes_community_population.csv", "mathse": CL / "mathse_vote/mathse_vote_population.csv"}
REGISTERED_TEST_AUC = {"jokes": 0.724, "mathse": 0.647}
SEED, K_BAT = 20260911, 100


def _mod(path, alias):
    spec = importlib.util.spec_from_file_location(alias, str(path)); m = importlib.util.module_from_spec(spec)
    sys.modules[alias] = m; spec.loader.exec_module(m); return m


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cell", required=True, choices=list(MODEL))
    ap.add_argument("--max_length", type=int, default=1024); ap.add_argument("--batch_size", type=int, default=32)
    a = ap.parse_args()
    E1 = _mod(HERE / "rung2_score_bank_e1.py", "e1_bank_mod")
    spec, items = E1.load_items(a.cell)
    import pandas as pd
    pop = pd.read_csv(POP[a.cell]); pop = pop[pop.dense_split.isin(["eval", "test"])]
    used = {it["id"] for it in items}; pop = pop[~pop.id.astype(str).isin(used)]
    rng = random.Random(SEED)
    bat = [(str(t), 1) for t in rng.sample(list(pop[pop.judgement == 1].text), K_BAT)] + [(str(t), 0) for t in rng.sample(list(pop[pop.judgement == 0].text), K_BAT)]
    texts = [it["text"] for it in items] + [t for t, _ in bat]
    sys.path.insert(0, str(REPO / "methods/dense"))
    from train_reward_model import score_texts
    t0 = time.time(); probs = np.array(score_texts(str(MODEL[a.cell]), texts, max_length=a.max_length, batch_size=a.batch_size), float)
    n = len(items); from sklearn.metrics import roc_auc_score
    bat_auc = float(roc_auc_score([y for _, y in bat], probs[n:]))
    out = HERE / f"rung2_e1_dense_scores_{a.cell}.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "pool_id", "kind", "family", "condition", "dense_prob"])
        for it, p in zip(items, probs[:n]):
            w.writerow([it["id"], it["pool_id"], it["kind"], it["family"], it["condition"], float(p)])
    rep = dict(cell=a.cell, model_dir=str(MODEL[a.cell]), n_items=n, n_real=int(sum(i["kind"] == "real" for i in items)), battery_auc=bat_auc,
               registered_single_seed_test_auc=REGISTERED_TEST_AUC[a.cell], battery_void=bool(bat_auc < REGISTERED_TEST_AUC[a.cell] - .05),
               seconds=round(time.time() - t0), rendering="population text format (title body | QUESTION/ANSWER)")
    json.dump(rep, open(HERE / f"rung2_e1_dense_scores_{a.cell}.report.json", "w"), indent=1)
    print("E1_DENSE_DONE", json.dumps(rep), flush=True)


if __name__ == "__main__":
    main()
