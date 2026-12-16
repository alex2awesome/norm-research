#!/bin/bash
# usage: run_dense_train.sh <card> <dense_standard dir, relative to the repo> <seed> [suffix]   (sk3)
# Trains the dense model of record (Llama-3.1-8B + LoRA, the recipe of scripts/tools/residual_scaling_chain.sh and of
# the paper's Methods) on the directory's data.csv and split/, into a NEW output directory rm_out_seed<seed><suffix>
# (default suffix _retrain20261115), so stored predictions of earlier runs are never overwritten.
CARD=$1; DDIR=$2; SEED=$3; SUF=${4:-_retrain20261115}
export HOME=/lfs/skampere3/0/alexspan HF_HOME=/lfs/skampere3/0/shared_hf_cache HF_MODULES_CACHE=/lfs/skampere3/0/alexspan/.hf_modules XDG_CACHE_HOME=/lfs/skampere3/0/alexspan/.cache HF_HUB_OFFLINE=1 HF_HUB_CACHE=/lfs/skampere3/0/shared_hf_cache
export NR=/lfs/skampere3/0/alexspan/norm-research CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$CARD TOKENIZERS_PARALLELISM=false
PY=${PY:-/lfs/skampere3/0/alexspan/envs/ai_usage/bin/python}
D=$NR/$DDIR; OUT=$D/rm_out_seed${SEED}${SUF}
[ -f "$OUT/RUN_DONE" ] && { echo "already done: $OUT"; exit 0; }
mkdir -p "$OUT"
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$CARD | job=dense_train $DDIR seed$SEED | CLAIM" >> "$NR/gpu_ledger.txt"
echo "=== $(date) train $DDIR seed $SEED -> $OUT"
$PY "$NR/methods/dense/train_reward_model.py" \
  --data_path "$D/data.csv" --split_dir "$D/split" \
  --model_name meta-llama/Llama-3.1-8B --lora_r 16 --lora_alpha 32 \
  --learning_rate 5e-5 --batch_size 16 --eval_batch_size 32 \
  --gradient_accumulation_steps 1 --max_length ${MAXLEN:-1024} --epochs 2 \
  --gradient-checkpointing --selection_split eval \
  --seed $SEED --output_dir "$OUT" > "$OUT.train.log" 2>&1
rc=$?
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$CARD | job=dense_train $DDIR seed$SEED | RELEASE rc=$rc" >> "$NR/gpu_ledger.txt"
[ $rc -eq 0 ] && { touch "$OUT/RUN_DONE"; echo "DENSE_TRAIN_DONE $OUT $(date)"; } || echo "DENSE_TRAIN_FAILED rc=$rc $OUT $(date)"
