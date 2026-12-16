#!/bin/bash
# usage: BOX_ROOT=/lfs/skampere2/0 PY=<python with torch, transformers, peft, sklearn, pandas> \
#        planted_control_worker_v4_20261214.sh <card> [worker tag]
# Negative control with the full text model, queue worker. v3 = v2 plus an hour window: with NIGHT_ONLY=1 a unit is claimed only
# between HOURS_FROM (default 22) and HOURS_TO (default 7) local time; a unit in flight runs to its end. Waiting for the window
# does not count as idle time. (v2 read the queue at any hour; v1 read one queue file once.)
# v4 = v3 with the trainer's split-ratio tolerance widened (DENSE_SPLIT_FRACTION_ATOL, default 0.5 here, 0.2 in v2 and v3): with four
# or five unequal groups one held-out fold can be 31% to 44% of the rows (chandra_cw_v2 fold 0, chandra_humor_v2 fold 0), which the
# trainer's check of train/eval/test fractions against 80/10/10 rejected at 0.2. The check is a sanity check on files this pipeline
# writes itself; nothing else changes.
# One worker = one training at a time on one card. Several workers (same card or other cards) share the queue through claims.
#
# Queue: every file <base>/_queue/*.txt, in name order, one unit per line "task|label set|fold|max_length". After each unit the
# worker rescans from the first file, so a file added later with an earlier name is served first. A unit is claimed with mkdir in
# <base>/_claims; a unit with preds_test.csv is done; a unit with a FAILED file in its claim is left alone.
# Per unit: the dense model of record, flags exactly as rung2/pools_ext/run_dense_train.sh (Llama-3.1-8B + LoRA r16/a32, lr 5e-5,
# batch 16, 2 epochs, gradient checkpointing, checkpoint selection on eval, seed 42) on the fold files of
# planted_control_stage_all_20261214.py, then methods/dense/score_eval_dense_v4.py on the fold's eval and test rows
# (-> rm_out_seed42<suffix>/preds_{eval,test}.csv).
# Memory: before a training the card must show NEED_MB free (default 30000 up to 256 tokens, 44000 up to 512, 60000 above);
# otherwise the claim is released and the worker waits 5 minutes. Stops: a file <base>/_STOP_<tag> or <base>/_STOP_ALL (checked
# before each unit), or IDLE_MAX minutes (default 600) without a unit to run.
CARD=$1; TAG=${2:-c$CARD}
B=${BOX_ROOT:?set BOX_ROOT, e.g. /lfs/skampere2/0}; : ${PY:?set PY}
NR=${NR:-$B/alexspan/norm-research}; SUF=${SUF:-_pc20261214}; SEED=42
BASE=$NR/outputs/measurement_validity_20261213/planted_control; CL=$BASE/_claims; Q=$BASE/_queue; mkdir -p "$CL" "$Q"
export HOME=$B/alexspan HF_HOME=$B/shared_hf_cache HF_MODULES_CACHE=$B/alexspan/.hf_modules XDG_CACHE_HOME=$B/alexspan/.cache HF_HUB_OFFLINE=1 HF_HUB_CACHE=$B/shared_hf_cache
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$CARD TOKENIZERS_PARALLELISM=false DENSE_SPLIT_FRACTION_ATOL=${DENSE_SPLIT_FRACTION_ATOL:-0.5}
free_mb() { timeout 25 nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i "$CARD" | awk -F', ' '{print $1-$2}'; }
led() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | $(hostname -s) GPU=$CARD | job=planted_control $1 | $2" >> "$NR/gpu_ledger.txt"; }
next_unit() {                      # prints the first unit that is neither done nor claimed, and claims it
  local f TASK L F ML U
  for f in $(ls "$Q"/*.txt 2>/dev/null | sort); do
    while IFS='|' read -r TASK L F ML; do
      [ -z "$TASK" ] && continue; case "$TASK" in \#*) continue;; esac
      U="${TASK}__${L}__fold${F}"
      [ -f "$BASE/$TASK/$L/fold$F/data.csv" ] || continue
      [ -f "$BASE/$TASK/$L/fold$F/rm_out_seed${SEED}${SUF}/preds_test.csv" ] && continue
      mkdir "$CL/$U" 2>/dev/null || continue
      echo "$TAG $(hostname -s) card $CARD $(date)" > "$CL/$U/owner"; echo "$TASK|$L|$F|$ML"; return 0
    done < "$f"
  done
  return 1
}
echo "WORKER_START $TAG card $CARD $(hostname -s) $(date)"; idle=0
while :; do
  [ -f "$BASE/_STOP_$TAG" ] || [ -f "$BASE/_STOP_ALL" ] && { echo "STOP file seen: $TAG stops $(date)"; break; }
  if [ "${NIGHT_ONLY:-0}" = 1 ]; then
    h=$(date +%-H)
    if [ "$h" -lt "${HOURS_FROM:-22}" ] && [ "$h" -ge "${HOURS_TO:-7}" ]; then
      [ "${gate_said:-0}" = 1 ] || { echo "outside the window ${HOURS_FROM:-22}:00 to ${HOURS_TO:-7}:00: $TAG waits $(date)"; gate_said=1; }
      sleep 300; continue
    fi
    gate_said=0
  fi
  if ! u=$(next_unit); then
    idle=$((idle+5)); [ $idle -gt ${IDLE_MAX:-600} ] && { echo "no unit for ${IDLE_MAX:-600} minutes: $TAG stops $(date)"; break; }
    sleep 300; continue
  fi
  idle=0; IFS='|' read -r TASK L F ML <<< "$u"
  U="${TASK}__${L}__fold${F}"; D=$BASE/$TASK/$L/fold$F; RUN=$D/rm_out_seed${SEED}${SUF}
  export MAXLEN=$ML DENSE_SCORE_MAXLEN=$ML
  if [ ! -f "$RUN/RUN_DONE" ]; then
    if [ -n "$NEED_MB" ]; then need=$NEED_MB; elif [ "$ML" -le 256 ]; then need=30000; elif [ "$ML" -le 512 ]; then need=44000; else need=60000; fi
    fm=$(free_mb)
    if [ -z "$fm" ] || [ "$fm" -lt "$need" ]; then
      echo "WAIT_MEMORY card $CARD free ${fm:-?} MB, need $need for $U $(date)"; rm -rf "$CL/$U"; sleep 300; continue
    fi
    mkdir -p "$RUN"; led "train $U" CLAIM; t0=$(date +%s)
    $PY "$NR/methods/dense/train_reward_model.py" \
      --data_path "$D/data.csv" --split_dir "$D/split" \
      --model_name meta-llama/Llama-3.1-8B --lora_r 16 --lora_alpha 32 \
      --learning_rate 5e-5 --batch_size 16 --eval_batch_size 32 \
      --gradient_accumulation_steps 1 --max_length $ML --epochs 2 \
      --gradient-checkpointing --selection_split eval \
      --seed $SEED --output_dir "$RUN" > "$RUN.train.log" 2>&1
    rc=$?; led "train $U" "RELEASE rc=$rc"
    if [ $rc -ne 0 ]; then echo "TRAIN_FAILED $U rc=$rc after $(( $(date +%s) - t0 )) s (see $RUN.train.log) $(date)"; echo "train failed rc=$rc $(date)" > "$CL/$U/FAILED"; continue; fi
    touch "$RUN/RUN_DONE"; echo "TRAIN_DONE $U $(( $(date +%s) - t0 )) s"
  fi
  led "eval pass $U" CLAIM
  $PY "$NR/methods/dense/score_eval_dense_v4.py" --dir "$D" --name "pc_${U}" > "$D/score_eval.log" 2>&1
  rc=$?; led "eval pass $U" "RELEASE rc=$rc"
  if [ -f "$RUN/preds_test.csv" ]; then echo "UNIT_DONE $U $(tr -d '\n ' < "$D/eval_pass_results.json" 2>/dev/null) $(date)"
  else echo "EVAL_FAILED $U rc=$rc (see $D/score_eval.log) $(date)"; echo "eval failed rc=$rc $(date)" > "$CL/$U/FAILED"; fi
done
echo "WORKER_DONE $TAG $(date)"
