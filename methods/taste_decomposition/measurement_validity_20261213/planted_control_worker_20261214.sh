#!/bin/bash
# usage: BOX_ROOT=/lfs/skampere2/0 PY=<python with torch, transformers, peft, sklearn, pandas> \
#        planted_control_worker_20261214.sh <card> <queue file> [worker tag]
# Negative control with the full text model on any box (sk3 was unreachable on 2026-12-14, so this generalises
# planted_control_run_20261214.sh, which stays as the record of the BBC run). One worker = one card, one training at a time.
#
# Queue file: one unit per line, "task|label set|fold|max_length", read top to bottom. A unit is claimed with mkdir in
# <base>/_claims, so several workers (other cards, another box sharing the tree) can read the same queue without doubling work.
# Per unit: the dense model of record, flags exactly as rung2/pools_ext/run_dense_train.sh (Llama-3.1-8B + LoRA r16/a32, lr 5e-5,
# batch 16, 2 epochs, gradient checkpointing, checkpoint selection on eval, seed 42), trained on the fold files of
# planted_control_stage_all_20261214.py, then methods/dense/score_eval_dense_v4.py on the fold's eval and test rows
# (-> rm_out_seed42<suffix>/preds_{eval,test}.csv). Finished units are skipped, so the worker is resumable.
# Before each training the card must show NEED_MB free (default 30000 up to 256 tokens, 48000 above); it waits up to WAIT_MIN
# minutes (default 180) and then stops with NO_MEMORY, leaving the unit unclaimed.
# A file <base>/_STOP_<tag> (or <base>/_STOP_ALL) makes the worker stop before its next unit.
CARD=$1; QUEUE=$2; TAG=${3:-c$CARD}
B=${BOX_ROOT:?set BOX_ROOT, e.g. /lfs/skampere2/0}; : ${PY:?set PY}
NR=${NR:-$B/alexspan/norm-research}; SUF=${SUF:-_pc20261214}; SEED=42
BASE=$NR/outputs/measurement_validity_20261213/planted_control; CL=$BASE/_claims; mkdir -p "$CL"
export HOME=$B/alexspan HF_HOME=$B/shared_hf_cache HF_MODULES_CACHE=$B/alexspan/.hf_modules XDG_CACHE_HOME=$B/alexspan/.cache HF_HUB_OFFLINE=1 HF_HUB_CACHE=$B/shared_hf_cache
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$CARD TOKENIZERS_PARALLELISM=false DENSE_SPLIT_FRACTION_ATOL=0.2
free_mb() { timeout 25 nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i "$CARD" | awk -F', ' '{print $1-$2}'; }
led() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | $(hostname -s) GPU=$CARD | job=planted_control $1 | $2" >> "$NR/gpu_ledger.txt"; }
echo "WORKER_START $TAG card $CARD queue $QUEUE $(hostname -s) $(date)"
while IFS='|' read -r TASK L F ML; do
  [ -z "$TASK" ] && continue; case "$TASK" in \#*) continue;; esac
  [ -f "$BASE/_STOP_$TAG" ] || [ -f "$BASE/_STOP_ALL" ] && { echo "STOP file seen: $TAG stops $(date)"; break; }
  U="${TASK}__${L}__fold${F}"; D=$BASE/$TASK/$L/fold$F; RUN=$D/rm_out_seed${SEED}${SUF}
  [ -f "$D/data.csv" ] || { echo "MISSING $U"; continue; }
  [ -f "$RUN/preds_test.csv" ] && continue
  mkdir "$CL/$U" 2>/dev/null || continue
  echo "$TAG $(hostname -s) card $CARD $(date)" > "$CL/$U/owner"
  export MAXLEN=$ML DENSE_SCORE_MAXLEN=$ML
  if [ ! -f "$RUN/RUN_DONE" ]; then
    need=${NEED_MB:-$([ "$ML" -le 256 ] && echo 30000 || echo 48000)}; n=0
    until fm=$(free_mb); [ -n "$fm" ] && [ "$fm" -ge "$need" ]; do
      n=$((n+1)); [ $n -gt ${WAIT_MIN:-180} ] && { echo "NO_MEMORY card $CARD (free ${fm} MB, need $need) at $U: $TAG stops $(date)"; rmdir "$CL/$U" 2>/dev/null || rm -rf "$CL/$U"; exit 2; }
      sleep 60
    done
    mkdir -p "$RUN"; led "train $U" CLAIM; t0=$(date +%s)
    $PY "$NR/methods/dense/train_reward_model.py" \
      --data_path "$D/data.csv" --split_dir "$D/split" \
      --model_name meta-llama/Llama-3.1-8B --lora_r 16 --lora_alpha 32 \
      --learning_rate 5e-5 --batch_size 16 --eval_batch_size 32 \
      --gradient_accumulation_steps 1 --max_length $ML --epochs 2 \
      --gradient-checkpointing --selection_split eval \
      --seed $SEED --output_dir "$RUN" > "$RUN.train.log" 2>&1
    rc=$?; led "train $U" "RELEASE rc=$rc"
    [ $rc -eq 0 ] && touch "$RUN/RUN_DONE" || { echo "TRAIN_FAILED $U rc=$rc after $(( $(date +%s) - t0 )) s (see $RUN.train.log) $(date)"; echo "failed rc=$rc" > "$CL/$U/FAILED"; continue; }
    echo "TRAIN_DONE $U $(( $(date +%s) - t0 )) s"
  fi
  led "eval pass $U" CLAIM
  $PY "$NR/methods/dense/score_eval_dense_v4.py" --dir "$D" --name "pc_${U}" > "$D/score_eval.log" 2>&1
  rc=$?; led "eval pass $U" "RELEASE rc=$rc"
  [ -f "$RUN/preds_test.csv" ] && echo "UNIT_DONE $U $(tr -d '\n ' < "$D/eval_pass_results.json" 2>/dev/null) $(date)" || { echo "EVAL_FAILED $U rc=$rc (see $D/score_eval.log) $(date)"; echo "eval failed rc=$rc" > "$CL/$U/FAILED"; }
done < "$QUEUE"
echo "WORKER_DONE $TAG $(date)"
