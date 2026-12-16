#!/usr/bin/env bash
# Experiment D SCALE-UP, one training arm (2026-09-24).
#   usage: d_scale_train.sh ARM N SEED GPU
#   ARM  raw | desc60 | desc60neutral
#   N    number of training rows: a prefix of dscale_cw/train_all.csv (6000 = the pilot's rows,
#        24000, or "all" = every dense-train candidate, the record full model's own training set)
#   SEED trainer seed (pilot = 42)
# Identical recipe to d_pilot_train.sh (dense-standard: Llama-3.1-8B LoRA r16/a32, lr 5e-5,
# batch 16, 2 epochs, max_length 1024, selection on the eval split); eval/test = the pilot's E rows.
set -u
ARM=$1; N=$2; SEED=$3; GPU=${4:-2}
export HOME=/lfs/skampere3/0/alexspan
export HF_HOME=/lfs/skampere3/0/alexspan/.cache/huggingface HF_HUB_OFFLINE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU
export DENSE_SPLIT_FRACTION_ATOL=0.5
PY=/lfs/skampere3/0/alexspan/envs/ai_usage/bin/python
NR=/lfs/skampere3/0/alexspan/norm-research
TR=$NR/methods/dense/train_reward_model.py
SCORE=$NR/methods/dense/score_eval_dense_v4.py
D=$NR/outputs/residual_battery/dscale_cw
P=$NR/outputs/residual_battery/dpilot_cw
TAG=${ARM}_n${N}_s${SEED}
dir=$D/arms/$TAG; out=$dir/rm_out_seed$SEED   # the scorer discovers runs by the rm_out_seed<N> name (pilot convention)
mkdir -p "$dir/split"
if [ -f "$out/RUN_DONE" ]; then echo "[Dscale] $TAG already trained"; exit 0; fi

ARM=$ARM N=$N D=$D P=$P dir=$dir $PY - <<'PY' || exit 2
import json, os, pandas as pd
from pathlib import Path
ARM, N, D, P, dir_ = os.environ["ARM"], os.environ["N"], Path(os.environ["D"]), Path(os.environ["P"]), Path(os.environ["dir"])
tr = pd.read_csv(D / "train_all.csv"); E = pd.read_csv(D / "E.csv")
tr = tr if N == "all" else tr[tr.cum <= int(N)]
rows = pd.concat([tr.drop(columns=["cum"]), E[tr.columns.drop("cum")]], ignore_index=True)
rows["prompt"] = rows.prompt.fillna("")
def load(p):
    return {json.loads(l)["id"]: json.loads(l)["desc"] for l in open(p)} if Path(p).exists() else {}
if ARM == "raw":
    text = rows.text.astype(str)
else:
    if ARM == "desc60":
        desc = {**load(P / "desc_60.jsonl"), **load(D / "desc_60_train.jsonl")}
    elif ARM == "desc60neutral":
        desc = load(D / "desc_60_neutral.jsonl")
    else:
        raise SystemExit(f"unknown arm {ARM}")
    miss = rows.id[~rows.id.astype(str).isin(desc)].tolist()
    assert not miss, f"{ARM} n{N}: {len(miss)} rows without a description (e.g. {miss[:3]})"
    text = "PROMPT: " + rows.prompt.astype(str) + "\n\nDESCRIPTION: " + rows.id.astype(str).map(desc).astype(str)
df = pd.DataFrame({"text": text, "judgement": rows.judgement.astype(int), "group": rows.prompt_id.astype(str), "row_id": rows.id})
df.to_csv(dir_ / "data.csv", index=False)
for s in ("train", "eval", "test"):
    df[rows.split.values == s].to_csv(dir_ / "split" / f"{s}.csv", index=False)
print(ARM, N, {s: int((rows.split == s).sum()) for s in ("train", "eval", "test")}, "chars/text median", int(text.str.len().median()), flush=True)
PY

mkdir -p "$out"
echo "[Dscale] === $TAG START $(date) GPU=$CUDA_VISIBLE_DEVICES ==="
$PY "$TR" --data_path "$dir/data.csv" --split_dir "$dir/split" \
  --model_name meta-llama/Llama-3.1-8B --lora_r 16 --lora_alpha 32 \
  --learning_rate 5e-5 --batch_size 16 --eval_batch_size 32 \
  --gradient_accumulation_steps 1 --max_length 1024 --epochs 2 \
  --gradient-checkpointing --selection_split eval \
  --seed "$SEED" --output_dir "$out" > "$out.train.log" 2>&1
rc=$?; echo "[Dscale] === $TAG EXIT $rc $(date) ==="
if [ $rc -eq 0 ]; then touch "$out/RUN_DONE"; else echo "[Dscale] $TAG FAILED rc=$rc"; exit $rc; fi
$PY "$SCORE" --dir "$dir" --name "dscale_$TAG" > "$dir/score.log" 2>&1; echo "[Dscale] scored $TAG rc=$?"
