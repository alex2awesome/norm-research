#!/bin/bash
# Temporal holdout, GPU step (2026-09-28): retrain the paper's frozen dense recipe (Llama-3.1-8B LoRA r16/a32,
# lr 5e-5, batch 16, max_len 1024, 2 epochs, select on eval) on rows with year <= t (t_temporal.py --build), score
# the year > t rows, and read out against the record model.  One GPU per lane, >= 40 GB free (a run takes ~35 GB).
#   GPU=0 CELLS="press_verdict peer_verdict" bash t_temporal_train.sh
set -u
export HOME=/lfs/skampere3/0/alexspan
export HF_HOME=/lfs/skampere3/0/alexspan/.cache/huggingface HF_HUB_OFFLINE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-0}
export DENSE_SPLIT_FRACTION_ATOL=0.5   # temporal splits are not 80/10/10; the split files are used verbatim
PY=/lfs/skampere3/0/alexspan/envs/ai_usage/bin/python
NR=/lfs/skampere3/0/alexspan/norm-research
TR=$NR/methods/dense/train_reward_model.py
SCORE=$NR/methods/dense/score_eval_dense_v4.py
RB=$NR/methods/taste_decomposition/residual_battery
O=$NR/outputs/residual_battery/temporal
cd $RB || exit 1
log () { echo "[TEMPORAL $(date '+%F %T') GPU=$CUDA_VISIBLE_DEVICES] $*"; }
ledger () { echo "$(date -u +%FT%TZ) | GPU=$CUDA_VISIBLE_DEVICES | agent=claude-temporal | job=$1 | $2" >> $NR/gpu_ledger.txt; }
for c in ${CELLS:-press_verdict}; do
  D=$O/$c
  [ -f $D/manifest.json ] || { log "build $c"; NR_REPO=$NR $PY t_temporal.py --cell $c --build > $O/build_$c.log 2>&1 || { log "build $c FAILED"; continue; }; }
  [ -f $D/va_readout.json ] || { log "va $c"; NR_REPO=$NR OMP_NUM_THREADS=4 $PY t_temporal.py --cell $c --va > $O/va_$c.log 2>&1 || log "va $c FAILED rc=$?"; }
  out=$D/rm_out_seed42
  if [ ! -f "$out/RUN_DONE" ]; then
    mkdir -p "$out"; log "train $c START"; ledger "temporal_$c" "CLAIM"
    $PY "$TR" --data_path "$D/data.csv" --split_dir "$D/split" \
      --model_name meta-llama/Llama-3.1-8B --lora_r 16 --lora_alpha 32 \
      --learning_rate 5e-5 --batch_size 16 --eval_batch_size 32 \
      --gradient_accumulation_steps 1 --max_length 1024 --epochs 2 \
      --gradient-checkpointing --selection_split eval \
      --seed 42 --output_dir "$out" > "$out.train.log" 2>&1
    rc=$?; log "train $c EXIT $rc"; ledger "temporal_$c" "RELEASE rc=$rc"; [ $rc -eq 0 ] && touch "$out/RUN_DONE"
  fi
  [ -f "$out/RUN_DONE" ] || continue
  [ -f "$out/preds_test.csv" ] || { log "score $c"; $PY "$SCORE" --dir "$D" --name "temporal_$c" > "$D/score.log" 2>&1; log "score rc=$?"; }
  log "readout $c"; NR_REPO=$NR $PY t_temporal.py --cell $c --readout > $O/readout_$c.log 2>&1; log "readout rc=$?"; tail -1 $O/readout_$c.log | cut -c1-400
done
log "TEMPORAL_LANE_DONE"
