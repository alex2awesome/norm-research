#!/usr/bin/env python3
"""Pool extension: score candidates + real pool items with each task's dense model (Llama-3.1-8B LoRA
reward model), rendered exactly like its training rows. A blinded battery of 100 held-out real
positives + 100 negatives (not in any pool) is scored in the same pass; its AUC must sit near the
registered held-out AUC or the pass is void.

Run on the box that holds the adapters (sk3), env with peft:
  NR_REPO=<repo> CUDA_VISIBLE_DEVICES=<card> <env>/bin/python dense_score_ext.py --task press_verdict --sources qwen14b,phi4,codex
-> dense_scores_<task>.csv (+ .report.json)
"""
from __future__ import annotations

import argparse, csv, json, os, random, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("NR_REPO", HERE.parents[3])); CL = REPO / "methods/taste_decomposition/closure"
sys.path.insert(0, str(HERE))
import score_bank_ext as E  # noqa: E402
import tasks2 as T2  # noqa: E402

# adapter directory (relative to the repo on the box), max_length, registered held-out AUC (seed 42 / the single run)
MODEL = {
    "hashtagwars_verdict": ("datasets/humor/hashtagwars/dense_standard/rm_out_seed42/best_model", 1024, .706),
    "aops_curation": (os.environ.get("AOPS_DENSE", "runs/aops_same_approach_dense_llama8b/best_model"), int(os.environ.get("AOPS_MAXLEN", "1024")), .781),
    "press_verdict": ("datasets/press-releases/dense_standard_k3/rm_out_seed42/best_model", 1024, .765),
    "peer_verdict": ("datasets/peer-review/vat_3y/dense_llama/verdict/rm_out/best_model", 1024, .777),
    "nc_responded": ("datasets/notice-and-comment/v4/dense_llama/responded/rm_out/best_model", 1024, .817),
}
SEED, K_BAT = 20261111, 100


def battery(task, used):
    """held-out real rows not in any pool -> (texts in the dense rendering, labels)"""
    import pandas as pd
    if task == "aops_curation":
        d = pd.read_csv(REPO / "datasets/math/aops/va/population.csv.gz", dtype=str)
        d["id"] = d.row_id; d["text"] = "Problem: " + d.statement + "\n\nSolution: " + d.body; d["y"] = d.judgement.astype(int)
    else:
        f, idc, yc = {"hashtagwars_verdict": ("maps_hw_si/hashtagwars_verdict_population.csv", "id", "judgement"),
                      "press_verdict": ("press_verdict/press_verdict_population.csv", "id", "judgement"),
                      "peer_verdict": ("peer_verdict_population.csv", "i", "judgement"),
                      "nc_responded": ("nc_responded/nc_responded_population.csv", "doc_id", "y")}[task]
        d = pd.read_csv(CL / f, dtype=str); d["id"] = ("peer" + d[idc]) if task == "peer_verdict" else d[idc]; d["y"] = d[yc].astype(int)
    held = d[d.dense_split.isin(["eval", "test"])]; d = held[~held.id.isin(used)]; overlap = False
    if min((d.y == 1).sum(), (d.y == 0).sum()) < 20:   # hashtagwars: every held-out row sits in a pool, so the battery reuses them
        d, overlap = held, True
    rng = random.Random(SEED); pos, neg = list(d[d.y == 1].text), list(d[d.y == 0].text)
    k = min(K_BAT, len(pos), len(neg))
    return rng.sample(pos, k) + rng.sample(neg, k), [1] * k + [0] * k, overlap


def tokenizer_shim(task, mdir):
    """Adapters saved by transformers 5 name their tokenizer class 'TokenizersBackend', which the peft env
    (transformers 4.57) cannot import. Build a sibling directory of symlinks whose tokenizer_config names
    PreTrainedTokenizerFast (same tokenizer.json); the adapter directory itself is not touched."""
    tc = json.load(open(mdir / "tokenizer_config.json"))
    if tc.get("tokenizer_class") != "TokenizersBackend":
        return mdir
    shim = HERE / "model_shims" / task; shim.mkdir(parents=True, exist_ok=True)
    for f in mdir.iterdir():
        if f.name != "tokenizer_config.json" and not (shim / f.name).exists():
            (shim / f.name).symlink_to(f.resolve())
    tc = {k: v for k, v in tc.items() if k not in ("backend", "is_local", "local_files_only")}; tc["tokenizer_class"] = "PreTrainedTokenizerFast"
    json.dump(tc, open(shim / "tokenizer_config.json", "w"), indent=1)
    return shim


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--task", required=True); ap.add_argument("--sources", default="qwen14b,phi4,codex")
    ap.add_argument("--batch_size", type=int, default=32); ap.add_argument("--tag", default="open"); ap.add_argument("--dry", action="store_true")
    # 2026-11-16, scoring on a box without the registry: --export-texts writes the texts (laptop), score_texts_box.py scores them on the
    # box, --import-probs reads the probabilities back and writes the same two output files as a direct run (the texts' digest must match).
    ap.add_argument("--export-texts", default=None); ap.add_argument("--import-probs", default=None)
    a = ap.parse_args(); second = a.task in T2.REG
    mdir, maxlen, reg = T2.get(a.task)["dense"] if second else MODEL[a.task]
    items = E.load_items(a.task, a.sources.split(","))
    if second:                                       # second-wave task: the reference rows are held-out human rows with labels; they are the check
        bt, by, overlap = [], [it["y"] for it in items if it["kind"] == "real"], False
    else:
        bt, by, overlap = battery(a.task, {it["id"] for it in items})
    texts = [it["text"] for it in items] + bt
    print(f"[{a.task}] items {len(items)}, battery {len(bt)}{' (held-out rows that are also pool items)' if overlap else ''}, model {mdir}, max_length {maxlen}", flush=True)
    if a.dry:
        print(repr(texts[-1][:300])); return
    mdirs = list(mdir) if isinstance(mdir, (list, tuple)) else [mdir]      # several seeds: the dense score is the mean probability
    import hashlib
    digest = hashlib.sha256("\x1e".join(texts).encode("utf-8", "surrogatepass")).hexdigest()
    if a.export_texts:
        json.dump(dict(task=a.task, tag=a.tag, model_dirs=[str(m) for m in mdirs], max_length=maxlen, batch_size=a.batch_size, n=len(texts), sha256=digest, texts=texts),
                  open(a.export_texts, "w"))
        print(f"EXT_DENSE_EXPORTED {a.export_texts}: {len(texts)} texts, sha256 {digest[:16]}, models {mdirs}", flush=True); return
    t0 = time.time(); P_ = []
    if a.import_probs:
        J = json.load(open(a.import_probs))
        assert J["sha256"] == digest and J["n"] == len(texts), "the scored texts are not the texts of this task / tag"
        assert J["model_dirs"] == [str(m) for m in mdirs] and J["max_length"] == maxlen, (J["model_dirs"], J["max_length"])
        P_ = [np.array(p, float) for p in J["probs"]]; assert len(P_) == len(mdirs) and all(len(p) == len(texts) for p in P_)
    else:
        sys.path.insert(0, str(REPO / "methods/dense"))
        from train_reward_model import score_texts
        for k, md in enumerate(mdirs):
            load_dir = tokenizer_shim(a.task if len(mdirs) == 1 else f"{a.task}__seed{k}", REPO / md)
            P_.append(np.array(score_texts(str(load_dir), texts, max_length=maxlen, batch_size=a.batch_size), float))
    probs = np.mean(P_, axis=0)
    n = len(items); from sklearn.metrics import roc_auc_score
    bat_auc = float(roc_auc_score(by, probs[[i for i, it in enumerate(items) if it["kind"] == "real"]] if second else probs[n:]))
    with open(HERE / f"dense_scores_{a.task}__{a.tag}.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "pool_id", "kind", "family", "condition", "dense_prob"])
        for it, p in zip(items, probs[:n]):
            w.writerow([it["id"], it["pool_id"], it["kind"], it["family"], it["condition"], float(p)])
    rep = dict(task=a.task, model_dir=mdir, max_length=maxlen, n_items=n, battery_n=len(by), battery_overlaps_pools=overlap, battery_auc=bat_auc, registered_heldout_auc=reg,
               battery_void=bool(bat_auc < reg - .07), seconds=round(time.time() - t0), **({"scored_on": json.load(open(a.import_probs)).get("host")} if a.import_probs else {}))
    json.dump(rep, open(HERE / f"dense_scores_{a.task}__{a.tag}.report.json", "w"), indent=1)
    print("EXT_DENSE_DONE", json.dumps(rep), flush=True)


if __name__ == "__main__":
    main()
