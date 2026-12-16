#!/usr/bin/env python3
"""Training-cause experiment (G4), step 3 (GPU, sk3 env ai_usage: trl 1.8, peft 0.19, transformers 4.57; 2026-11-20).

LoRA preference tuning (DPO loss) of Tulu 3 8B after supervised tuning on train/pairs_<label>.jsonl (train split). The reference model is the
same checkpoint with the adapter switched off (no second copy in memory). Identical settings for every label and seed:
rank 16, alpha 32, dropout .05, all attention and MLP projections; beta .1; learning rate 2e-5, cosine, warm-up 5%; one epoch;
batch 4 x accumulation 4 = 16 pairs per step; prompt + completion cut to 3,072 tokens from the start (trl 1.8 "keep_end"; it has no separate
prompt limit), so the draft is kept whole.
Check on the held-out prompts (eval split): preference accuracy and margin of the implicit reward, logged before and after training.
  CUDA_VISIBLE_DEVICES=<card> python train_dpo_20261120.py --label crit --seed 1 [--max-steps 200]
  -> train/adapters/<label>_s<seed>/ (peft adapter) and train/adapters/<label>_s<seed>.json (settings, eval before and after, time)
"""
import argparse, json, os, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
BASE = None
for c in ("/lfs/skampere3/0/shared_hf_cache/hub/models--allenai--Llama-3.1-Tulu-3-8B-SFT/snapshots", "/lfs/skampere3/0/shared_hf_cache/models--allenai--Llama-3.1-Tulu-3-8B-SFT/snapshots"):
    if os.path.isdir(c): BASE = os.path.join(c, sorted(os.listdir(c))[-1]); break


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--label", required=True, choices=["crit", "full", "random"]); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=-1); ap.add_argument("--lr", type=float, default=2e-5); ap.add_argument("--beta", type=float, default=0.1)
    a = ap.parse_args(); name = f"{a.label}_s{a.seed}" + (f"_smoke{a.max_steps}" if a.max_steps > 0 else ""); out = HERE / "train" / "adapters" / name; out.parent.mkdir(parents=True, exist_ok=True)
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig, DPOTrainer
    rows = [json.loads(l) for l in open(HERE / "train" / f"pairs_{a.label}.jsonl")]
    keep = lambda r: {k: r[k] for k in ("prompt", "chosen", "rejected")}
    tr = Dataset.from_list([keep(r) for r in rows if r["split"] == "train"]).shuffle(seed=a.seed); ev = Dataset.from_list([keep(r) for r in rows if r["split"] == "eval"])
    tok = AutoTokenizer.from_pretrained(BASE); tok.pad_token = tok.pad_token or tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    cfg = DPOConfig(output_dir=str(out) + "_work", seed=a.seed, beta=a.beta, learning_rate=a.lr, lr_scheduler_type="cosine", warmup_ratio=0.05, num_train_epochs=1, max_steps=a.max_steps,
                    per_device_train_batch_size=4, gradient_accumulation_steps=4, per_device_eval_batch_size=8, gradient_checkpointing=True, bf16=True,
                    max_length=3072, truncation_mode="keep_end", logging_steps=10, eval_strategy="no", save_strategy="no", report_to=[], remove_unused_columns=False)
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], task_type="CAUSAL_LM")
    trainer = DPOTrainer(model=model, ref_model=None, args=cfg, train_dataset=tr, eval_dataset=ev, processing_class=tok, peft_config=lora)
    t0 = time.time(); before = trainer.evaluate(); print("EVAL_BEFORE", json.dumps(before), flush=True)
    trainer.train(); after = trainer.evaluate(); print("EVAL_AFTER", json.dumps(after), flush=True)
    trainer.model.save_pretrained(str(out)); tok.save_pretrained(str(out))
    json.dump(dict(label=a.label, seed=a.seed, base=BASE, n_train=len(tr), n_eval=len(ev), lr=a.lr, beta=a.beta, max_steps=a.max_steps, eval_before=before, eval_after=after,
                   log=trainer.state.log_history, minutes=round((time.time() - t0) / 60, 1)), open(str(out) + ".json", "w"), indent=1)
    print("DPO_DONE", name, round((time.time() - t0) / 60, 1), "min", flush=True)


if __name__ == "__main__":
    main()
