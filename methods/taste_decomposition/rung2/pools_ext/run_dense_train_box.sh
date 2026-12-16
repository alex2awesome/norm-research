#!/bin/bash
# usage: BOX_ROOT=/lfs/skampere1/0 NR=<repo root on the box> PY=<python> run_dense_train_box.sh <card> <dense_standard dir, relative to NR> <seed> [suffix]
# The recipe of run_dense_train.sh UNCHANGED (Llama-3.1-8B + LoRA r16/a32, lr 5e-5, batch 16, max_length ${MAXLEN:-1024}, 2 epochs, gradient
# checkpointing, checkpoint selection on eval), with the box-specific paths taken from the environment so it runs on sk1 or sk2 as well as sk3.
CARD=$1; DDIR=$2; SEED=$3; SUF=${4:-_retrain20261115}
B=${BOX_ROOT:?set BOX_ROOT, e.g. /lfs/skampere1/0}; : ${NR:?set NR}; : ${PY:?set PY}
export HOME=$B/alexspan HF_HOME=$B/alexspan/hf_cache XDG_CACHE_HOME=$B/alexspan/.cache HF_HUB_OFFLINE=1 HF_HUB_CACHE=$B/shared_hf_cache
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$CARD TOKENIZERS_PARALLELISM=false
D=$NR/$DDIR; OUT=$D/rm_out_seed${SEED}${SUF}
[ -f "$OUT/RUN_DONE" ] && { echo "already done: $OUT"; exit 0; }
mkdir -p "$OUT"
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | $(hostname -s) GPU=$CARD | job=dense_train $DDIR seed$SEED | CLAIM" >> "$NR/gpu_ledger.txt"
echo "=== $(date) train $DDIR seed $SEED -> $OUT"
$PY "$NR/methods/dense/train_reward_model.py" \
  --data_path "$D/data.csv" --split_dir "$D/split" \
  --model_name meta-llama/Llama-3.1-8B --lora_r 16 --lora_alpha 32 \
  --learning_rate 5e-5 --batch_size 16 --eval_batch_size 32 \
  --gradient_accumulation_steps 1 --max_length ${MAXLEN:-1024} --epochs 2 \
  --gradient-checkpointing --selection_split eval \
  --seed $SEED --output_dir "$OUT" > "$OUT.train.log" 2>&1
rc=$?
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | $(hostname -s) GPU=$CARD | job=dense_train $DDIR seed$SEED | RELEASE rc=$rc" >> "$NR/gpu_ledger.txt"
[ $rc -eq 0 ] && { touch "$OUT/RUN_DONE"; echo "DENSE_TRAIN_DONE $OUT $(date)"; } || echo "DENSE_TRAIN_FAILED rc=$rc $OUT $(date)"
