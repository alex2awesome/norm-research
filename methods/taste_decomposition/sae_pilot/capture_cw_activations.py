#!/usr/bin/env python3
"""SAE-pilot stage A (2026-09-02): capture base-vs-LoRA activations for
cw_community.

Same model/tokenization as stage0_dense_rescore.py (Llama-3.1-8B +
wp_clean_rm_out/best_model LoRA, raw story text, max_length 1024). For every
row of cw_honest_population.csv we record the LAST-non-pad-token hidden state
at layers 8/16/24, twice per batch: once with the LoRA active (the dense
preference model T) and once with the adapter disabled (base). The delta
T - base is the representation change preference training added — the
substrate the pilot's SAE mines for gap-carrying features.

Run on sk3, GPU 6 ONLY (2026-09-01):
  export HOME=/lfs/skampere3/0/alexspan
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=6 \
    $HOME/envs/ai_usage/bin/python capture_cw_activations.py
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

R = Path("/lfs/skampere3/0/alexspan/norm-research")
HERE = R / "methods/taste_decomposition/sae_pilot"
POP = R / "methods/taste_decomposition/closure/cw_community/cw_honest_population.csv"
MODEL_DIR = R / "datasets/creative-writing/wp_clean_rm_out/best_model"
BASE_MODEL = "meta-llama/Llama-3.1-8B"
LAYERS = (8, 16, 24)
BATCH = 8
MAX_LENGTH = 1024


def main():
    t0 = time.time()
    df = pd.read_csv(POP)
    texts = df["text"].astype(str).tolist()
    print(f"[capture] n={len(texts)}", flush=True)

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL, num_labels=1, torch_dtype=torch.bfloat16, device_map="cuda:0")
    base.config.pad_token_id = tok.pad_token_id
    model = PeftModel.from_pretrained(base, str(MODEL_DIR)).eval()

    n, L, H = len(texts), len(LAYERS), model.config.hidden_size
    acts_T = np.zeros((n, L, H), dtype=np.float16)
    acts_B = np.zeros((n, L, H), dtype=np.float16)
    probs = np.zeros(n, dtype=np.float32)

    with torch.no_grad():
        for i in range(0, n, BATCH):
            batch = texts[i:i + BATCH]
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True,
                      max_length=MAX_LENGTH).to("cuda:0")
            last = enc["attention_mask"].sum(1) - 1
            out = model(**enc, output_hidden_states=True)
            probs[i:i + len(batch)] = torch.sigmoid(
                out.logits[:, 0]).float().cpu().numpy()
            for li, l in enumerate(LAYERS):
                h = out.hidden_states[l]
                acts_T[i:i + len(batch), li] = h[
                    torch.arange(len(batch)), last].float().cpu().numpy()
            with model.disable_adapter():
                outb = model(**enc, output_hidden_states=True)
            for li, l in enumerate(LAYERS):
                h = outb.hidden_states[l]
                acts_B[i:i + len(batch), li] = h[
                    torch.arange(len(batch)), last].float().cpu().numpy()
            if (i // BATCH) % 50 == 0:
                print(f"  {i}/{n} ({time.time()-t0:.0f}s)", flush=True)

    HERE.mkdir(exist_ok=True)
    np.savez_compressed(
        HERE / "cw_activations.npz",
        acts_T=acts_T, acts_B=acts_B, probs=probs,
        ids=df["id"].astype(str).values, layers=np.array(LAYERS))
    print(f"CAPTURE_DONE n={n} {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
