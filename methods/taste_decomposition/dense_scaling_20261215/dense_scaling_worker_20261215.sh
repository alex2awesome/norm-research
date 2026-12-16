#!/bin/bash
# usage: BOX_ROOT=/lfs/skampere3/0 PY=<python with torch, transformers, peft, sklearn, pandas> \
#        dense_scaling_worker_20261215.sh <card> [worker tag]
# Data-scaling and model-size sweeps of the full text model, queue worker (pattern of
# measurement_validity_20261213/planted_control_worker_v4_20261214.sh). One worker = one training at a time on one card.
#
# Queue: every file <base>/_queue/*.txt in name order, one unit per line
#   task|unit|directory relative to the repo|base model|max_length
# where the directory holds data.csv and split/ (stage_dense_scaling_20261215.py). After each unit the worker rescans from
# the first file. A unit is claimed with mkdir in <base>/_claims; a unit whose rm_out_seed42/preds_test.csv exists is done;
# a unit with a FAILED file in its claim is left alone.
# Per unit: the record's recipe (rung2/pools_ext/run_dense_train.sh: LoRA r16/a32, lr 5e-5, batch 16, 2 epochs, gradient
# checkpointing, checkpoint selection on eval, seed 42) with the unit's base model and max_length, into
# <dir>/rm_out_seed42, then methods/dense/score_eval_dense_v5_anybase.py on the unit's eval and test rows.
# Memory: before a training the card must show NEED_MB + MARGIN_MB free (NEED_MB by base-model size and max_length, see
# need_mb; MARGIN_MB default 10000, the margin kept beside other jobs on the card); otherwise the claim is released and
# the worker waits 5 minutes.
# Hours: with NIGHT_ONLY=1 a unit is claimed only between HOURS_FROM (22) and HOURS_TO (7) local time.
# Stops: a file <base>/_STOP_<tag> or <base>/_STOP_ALL (checked before each unit), or IDLE_MAX minutes without a unit.
CARD=$1; TAG=${2:-c$CARD}
B=${BOX_ROOT:?set BOX_ROOT, e.g. /lfs/skampere3/0}; : ${PY:?set PY}
NR=${NR:-$B/alexspan/norm-research}; SEED=42
BASE=$NR/outputs/dense_scaling_20261215; CL=$BASE/_claims; Q=$BASE/_queue; mkdir -p "$CL" "$Q" "$BASE/_logs"
export HOME=$B/alexspan HF_HOME=$B/shared_hf_cache HF_MODULES_CACHE=$B/alexspan/.hf_modules XDG_CACHE_HOME=$B/alexspan/.cache HF_HUB_OFFLINE=1 HF_HUB_CACHE=$B/shared_hf_cache
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$CARD TOKENIZERS_PARALLELISM=false DENSE_SPLIT_FRACTION_ATOL=${DENSE_SPLIT_FRACTION_ATOL:-0.7}
free_mb() { timeout 25 nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i "$CARD" | awk -F', ' '{print $1-$2}'; }
led() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | $(hostname -s) GPU=$CARD | job=dense_scaling $1 | $2" >> "$NR/gpu_ledger.txt"; }
need_mb() {                        # $1 base model, $2 max_length
  local b
  case "$1" in *1B*|*1b*) b=10000;; *3B*|*3b*) b=18000;; *70B*|*70b*) b=170000;; *) b=34000;; esac
  if [ "$2" -gt 1024 ]; then b=$((b*17/10)); elif [ "$2" -le 512 ]; then b=$((b*7/10)); fi
  echo $b
}
next_unit() {                      # prints the first unit that is neither done nor claimed, and claims it
  local f TASK UN REL MODEL ML U
  for f in $(ls "$Q"/*.txt 2>/dev/null | sort); do
    while IFS='|' read -r TASK UN REL MODEL ML; do
      [ -z "$TASK" ] && continue; case "$TASK" in \#*) continue;; esac
      U="${TASK}__${UN}"
      [ -f "$NR/$REL/split/train.csv" ] || continue
      [ -f "$NR/$REL/rm_out_seed${SEED}/preds_test.csv" ] && continue
      mkdir "$CL/$U" 2>/dev/null || continue
      echo "$TAG $(hostname -s) card $CARD $(date)" > "$CL/$U/owner"; echo "$TASK|$UN|$REL|$MODEL|$ML"; return 0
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
  idle=0; IFS='|' read -r TASK UN REL MODEL ML <<< "$u"
  U="${TASK}__${UN}"; D=$NR/$REL; RUN=$D/rm_out_seed${SEED}
  export DENSE_SCORE_MAXLEN=$ML
  if [ ! -f "$RUN/RUN_DONE" ]; then
    need=${NEED_MB:-$(need_mb "$MODEL" "$ML")}; need=$((need + ${MARGIN_MB:-10000})); fm=$(free_mb)
    if [ -z "$fm" ] || [ "$fm" -lt "$need" ]; then
      [ "${mem_said:-}" = "$U" ] || echo "WAIT_MEMORY card $CARD free ${fm:-?} MB, need $need for $U $(date)"; mem_said=$U
      rm -rf "$CL/$U"; sleep 300; continue
    fi
    mkdir -p "$RUN"; led "train $U" CLAIM; t0=$(date +%s); echo "TRAIN_START $U ($MODEL, $ML tokens) $(date)"
    $PY "$NR/methods/dense/train_reward_model.py" \
      --data_path "$D/data.csv" --split_dir "$D/split" \
      --model_name "$MODEL" --lora_r 16 --lora_alpha 32 \
      --learning_rate 5e-5 --batch_size 16 --eval_batch_size 32 \
      --gradient_accumulation_steps 1 --max_length $ML --epochs 2 \
      --gradient-checkpointing --selection_split eval \
      --seed $SEED --output_dir "$RUN" > "$RUN.train.log" 2>&1
    rc=$?; led "train $U" "RELEASE rc=$rc"
    if [ $rc -ne 0 ]; then echo "TRAIN_FAILED $U rc=$rc after $(( $(date +%s) - t0 )) s (see $RUN.train.log) $(date)"; echo "train failed rc=$rc $(date)" > "$CL/$U/FAILED"; continue; fi
    touch "$RUN/RUN_DONE"; echo "TRAIN_DONE $U $(( $(date +%s) - t0 )) s"
  fi
  led "eval pass $U" CLAIM
  $PY "$NR/methods/dense/score_eval_dense_v5_anybase.py" --dir "$D" --name "ds_${U}" > "$D/score_eval_ds20261215.log" 2>&1
  rc=$?; led "eval pass $U" "RELEASE rc=$rc"
  if [ -f "$RUN/preds_test.csv" ]; then echo "UNIT_DONE $U $(tr -d '\n ' < "$D/eval_pass_results.json" 2>/dev/null | cut -c1-260) $(date)"
  else echo "EVAL_FAILED $U rc=$rc (see $D/score_eval_ds20261215.log) $(date)"; echo "eval failed rc=$rc $(date)" > "$CL/$U/FAILED"; fi
done
echo "WORKER_DONE $TAG $(date)"
