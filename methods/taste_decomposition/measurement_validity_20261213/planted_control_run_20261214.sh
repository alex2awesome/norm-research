#!/bin/bash
# usage (sk3): planted_control_run_20261214.sh <card> [task]
# Negative control with the full text model: the dense model of record (run_dense_train.sh: Llama-3.1-8B + LoRA r16/a32, lr 5e-5,
# batch 16, 2 epochs, checkpoint selection on eval, seed 42) trained once per label set (real, linear_k4_d0, linear_k16_d0) and per
# grouped fold on the fold files of planted_control_stage_20261213.py, then scored on the fold's eval and test rows
# (methods/dense/score_eval_dense_v4.py -> rm_out_seed42_pc20261214/preds_{eval,test}.csv).
# MAXLEN=128: the task's texts are headlines of at most 86 characters, so nothing is truncated; the recipe is otherwise unchanged.
# One card, one training at a time. Before each training the card must show at least 32 GB free (the job needs about 20 GB; the rest is
# the margin beside co-tenants); it waits up to 60 minutes for that and then stops. Resumable: finished folds are skipped.
CARD=$1; TASK=${2:-bbc_mostread}
NR=/lfs/skampere3/0/alexspan/norm-research; BASE=outputs/measurement_validity_20261213/planted_control/$TASK
export DENSE_SPLIT_FRACTION_ATOL=0.2 MAXLEN=128 DENSE_SCORE_MAXLEN=128
free_mb() { timeout 25 nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i "$CARD" | awk -F', ' '{print $1-$2}'; }
echo "PLANTED_CONTROL_START card $CARD task $TASK $(date)"
for L in real linear_k4_d0 linear_k16_d0; do
  for F in 0 1 2 3 4; do
    DDIR=$BASE/$L/fold$F; RUN=$NR/$DDIR/rm_out_seed42_pc20261214
    [ -f "$NR/$DDIR/data.csv" ] || { echo "MISSING $DDIR"; continue; }
    if [ ! -f "$RUN/RUN_DONE" ]; then
      n=0
      until fm=$(free_mb); [ -n "$fm" ] && [ "$fm" -ge 32000 ]; do
        n=$((n+1)); [ $n -gt 60 ] && { echo "NO_MEMORY card $CARD (free ${fm} MB) after 60 minutes: stopping $(date)"; exit 2; }
        sleep 60
      done
      bash "$NR/methods/taste_decomposition/rung2/pools_ext/run_dense_train.sh" "$CARD" "$DDIR" 42 _pc20261214
    fi
    [ -f "$RUN/RUN_DONE" ] || { echo "TRAIN_FAILED $DDIR $(date)"; continue; }
    if [ ! -f "$RUN/preds_test.csv" ]; then
      export HOME=/lfs/skampere3/0/alexspan HF_HOME=/lfs/skampere3/0/shared_hf_cache HF_MODULES_CACHE=/lfs/skampere3/0/alexspan/.hf_modules XDG_CACHE_HOME=/lfs/skampere3/0/alexspan/.cache HF_HUB_OFFLINE=1 HF_HUB_CACHE=/lfs/skampere3/0/shared_hf_cache
      export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$CARD TOKENIZERS_PARALLELISM=false
      echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$CARD | job=planted_control eval pass $DDIR | CLAIM" >> "$NR/gpu_ledger.txt"
      /lfs/skampere3/0/alexspan/envs/ai_usage/bin/python "$NR/methods/dense/score_eval_dense_v4.py" --dir "$NR/$DDIR" --name "pc_${TASK}_${L}_f$F" > "$NR/$DDIR/score_eval.log" 2>&1
      rc=$?
      echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$CARD | job=planted_control eval pass $DDIR | RELEASE rc=$rc" >> "$NR/gpu_ledger.txt"
    fi
    echo "FOLD_DONE $L fold$F $(tr -d '\n ' < "$NR/$DDIR/eval_pass_results.json" 2>/dev/null) $(date)"
  done
done
echo "PLANTED_CONTROL_ALL_DONE $(date)"
