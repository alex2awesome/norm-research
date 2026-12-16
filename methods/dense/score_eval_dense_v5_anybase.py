#!/usr/bin/env python3
"""Clean-eval pass, any base model (v5 of score_eval_dense_v4.py, which loads Llama-3.1-8B by name).

Same scoring as v4 (num_labels=1, sigmoid(logits[:, 0]), batches of 16, truncation at DENSE_SCORE_MAXLEN, eval AND
test rows of <dir>/split), with one difference: the base model and its tokenizer are read from each run's
best_model/adapter_config.json ("base_model_name_or_path"), so adapters trained on other base models (the model-size
sweep of 2026-12-15) are scored with the base they were trained on. A run that already has preds_test.csv is left
alone unless --rescore is given.

Usage: python3 score_eval_dense_v5_anybase.py --dir <dir holding split/ and rm_out_seed*/> [--name NAME] [--rescore]
"""
import argparse
import glob
import json
import os

import pandas as pd
import torch
from peft import PeftModel
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MAXLEN = int(os.environ.get("DENSE_SCORE_MAXLEN", "1024"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--rescore", action="store_true")
    args = ap.parse_args()
    D = args.dir
    name = args.name or os.path.basename(D.rstrip("/"))
    result_path = f"{D}/eval_pass_results.json"
    out = json.load(open(result_path)) if os.path.exists(result_path) else {}
    for run in sorted(glob.glob(f"{D}/rm_out_seed*")):
        if not os.path.isdir(run) or not os.path.exists(f"{run}/best_model"):
            continue
        if os.path.exists(f"{run}/preds_test.csv") and not args.rescore:
            print(f"[{name}] {os.path.basename(run)} already scored, skip", flush=True)
            continue
        seed = os.path.basename(run).replace("rm_out_seed", "")
        base_name = json.load(open(f"{run}/best_model/adapter_config.json"))["base_model_name_or_path"]
        tok = AutoTokenizer.from_pretrained(base_name)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        base = AutoModelForSequenceClassification.from_pretrained(
            base_name, num_labels=1, torch_dtype=torch.bfloat16, device_map="cuda:0")
        base.config.pad_token_id = tok.pad_token_id
        model = PeftModel.from_pretrained(base, f"{run}/best_model").eval()
        res = {"base_model": base_name, "max_length": MAXLEN}
        for split in ("eval", "test"):
            df = pd.read_csv(f"{D}/split/{split}.csv")
            probs = []
            with torch.no_grad():
                for i in range(0, len(df), 16):
                    b = tok(list(df.text.iloc[i:i + 16].astype(str)), truncation=True,
                            max_length=MAXLEN, padding=True, return_tensors="pt").to("cuda:0")
                    probs.extend(torch.sigmoid(model(**b).logits.float()[:, 0]).cpu().tolist())
            auc = roc_auc_score(df.judgement.values, probs)
            res[f"{split}_auc"] = round(float(auc), 4)
            res[f"n_{split}"] = int(len(df))
            preds_cols = {"judgement": df.judgement, "prob": probs}
            for c in ("group", "row_id", "id"):
                if c in df.columns:
                    preds_cols[c] = df[c]
            pd.DataFrame(preds_cols).to_csv(f"{run}/preds_{split}.csv", index=False)
            print(f"[{name}] seed{seed} {base_name} {split} AUC={auc:.4f} n={len(df)}", flush=True)
        out[f"seed{seed}"] = res
        del model, base
        torch.cuda.empty_cache()
    json.dump(out, open(result_path, "w"), indent=2)
    print(json.dumps(out, indent=2), flush=True)
    print(f"DENSE_V5_EVAL_PASS_DONE [{name}] -> {result_path}", flush=True)


if __name__ == "__main__":
    main()
