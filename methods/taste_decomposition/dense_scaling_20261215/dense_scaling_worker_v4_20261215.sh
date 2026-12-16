#!/bin/bash
# usage: BOX_ROOT=/lfs/skampere3/0 PY=<python with torch, transformers, peft, sklearn, pandas> \
#        dense_scaling_worker_v4_20261215.sh <card> [worker tag]
# Data-scaling and model-size sweeps of the full text model, queue worker. v2 of dense_scaling_worker_20261215.sh, which
# started a training whenever the card showed enough free memory at that moment; a training's memory keeps growing after it
# starts (8B at 1,024 tokens: 32 GB at the first step, 46 GB at its peak), so two trainings started beside a third ran the
# card out of memory (cw_wigleaf_curation f125, 2026-12-14 22:41). Changes:
#   - PEAK memory per unit (need_mb) is RESERVED in <base>/_resv/<host>_card<card>/<tag> ("trainer pid, MiB") while the unit
#     runs. Free memory for a new unit = card total - memory held by every other process - the reservations of this sweep's
#     running units (their actual use is replaced by their reservation). A unit starts when that is at least its own peak
#     plus MARGIN_MB (default 8000). Check and reservation happen under a lock.
#   - a unit that does not fit now is skipped and the next unit in the queue that fits is taken (no waiting behind it);
#   - a training that dies with a CUDA out-of-memory error is not marked FAILED: its claim is released and it is tried again
#     later, at most OOM_RETRIES (3) times.
# v3 (2026-12-14 22:55) = v2 plus two things. (a) The model cache is chosen per unit: on sk3 the shared cache holds some
#   models at its top level and others only under hub/ (Llama-3.2-1B and 3.2-3B), and v2, which always pointed at the top
#   level, failed every 1B unit in three seconds with "couldn't find them in the cached files". (b) Three failures in a
#   row that each took under two minutes stop the worker, so a setup error cannot mark the whole queue as failed.
# v4 (2026-12-14 23:00) = v3 plus TRANSFORMERS_CACHE set to the same per-unit cache directory. The box's shell profile
#   exports TRANSFORMERS_CACHE (top level of the shared cache); transformers reads it BEFORE HF_HUB_CACHE, so v3's
#   per-unit HF_HUB_CACHE had no effect and the 1B units still failed.
# Queue, claims, done marker, recipe, hours window and stop files are as in v1:
#   queue    <base>/_queue/*.txt in name order, lines "task|unit|directory relative to the repo|base model|max_length"
#   claim    mkdir <base>/_claims/<task>__<unit>; done = <dir>/rm_out_seed42/preds_test.csv; FAILED file = left alone
#   recipe   rung2/pools_ext/run_dense_train.sh (LoRA r16/a32, lr 5e-5, batch 16, 2 epochs, gradient checkpointing, selection
#            on eval, seed 42) with the unit's base model and max_length; then methods/dense/score_eval_dense_v5_anybase.py
#   hours    NIGHT_ONLY=1: units are claimed only between HOURS_FROM (22) and HOURS_TO (7)
#   stop     <base>/_STOP_<tag> or <base>/_STOP_ALL (checked before each unit); IDLE_MAX minutes without a unit
CARD=$1; TAG=${2:-c$CARD}
B=${BOX_ROOT:?set BOX_ROOT, e.g. /lfs/skampere3/0}; : ${PY:?set PY}
NR=${NR:-$B/alexspan/norm-research}; SEED=42
BASE=$NR/outputs/dense_scaling_20261215; CL=$BASE/_claims; Q=$BASE/_queue; OOM=$BASE/_oom
RV=$BASE/_resv/$(hostname -s)_card$CARD; mkdir -p "$CL" "$Q" "$BASE/_logs" "$RV" "$OOM"
export HOME=$B/alexspan HF_HOME=$B/shared_hf_cache HF_MODULES_CACHE=$B/alexspan/.hf_modules XDG_CACHE_HOME=$B/alexspan/.cache HF_HUB_OFFLINE=1 HF_HUB_CACHE=$B/shared_hf_cache
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$CARD TOKENIZERS_PARALLELISM=false DENSE_SPLIT_FRACTION_ATOL=${DENSE_SPLIT_FRACTION_ATOL:-0.7}
led() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | $(hostname -s) GPU=$CARD | job=dense_scaling $1 | $2" >> "$NR/gpu_ledger.txt"; }
need_mb() {                        # peak MiB of one training; $1 base model, $2 max_length
  local lo mid hi
  case "$1" in *1B*|*1b*) lo=9000; mid=14000; hi=24000;; *3B*|*3b*) lo=16000; mid=26000; hi=46000;; *70B*|*70b*) lo=170000; mid=170000; hi=170000;; *) lo=30000; mid=48000; hi=86000;; esac
  if [ "$2" -gt 1024 ]; then echo $hi; elif [ "$2" -le 512 ]; then echo $lo; else echo $mid; fi
}
eff_free() {                       # MiB free for a new unit of this sweep on the card (see header)
  local total used apps f pid need a mine_actual=0 mine_resv=0
  read total used <<< "$(timeout 25 nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i "$CARD" | tr -d ',')"
  [ -z "$total" ] || [ -z "$used" ] && return 1
  apps=$(timeout 25 nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits -i "$CARD" | tr -d ',')
  for f in "$RV"/*; do
    [ -f "$f" ] || continue
    read pid need < "$f"
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      a=$(echo "$apps" | awk -v p="$pid" '$1==p{print $2}'); mine_actual=$((mine_actual + ${a:-0})); mine_resv=$((mine_resv + ${need:-0}))
    else rm -f "$f"; fi
  done
  echo $(( total - (used - mine_actual) - mine_resv ))
}
lock() { local i=0; until mkdir "$RV.lock" 2>/dev/null; do i=$((i+1)); [ $i -gt 90 ] && { rm -rf "$RV.lock"; i=0; }; sleep 2; done; }
unlock() { rmdir "$RV.lock" 2>/dev/null; }
next_unit() {                      # under the lock: first unit that is not done, not claimed and fits now; claims and reserves it
  local f TASK UN REL MODEL ML U need fm
  fm=$(eff_free) || return 1
  for f in $(ls "$Q"/*.txt 2>/dev/null | sort); do
    while IFS='|' read -r TASK UN REL MODEL ML; do
      [ -z "$TASK" ] && continue; case "$TASK" in \#*) continue;; esac
      U="${TASK}__${UN}"
      [ -f "$NR/$REL/split/train.csv" ] || continue
      [ -f "$NR/$REL/rm_out_seed${SEED}/preds_test.csv" ] && continue
      [ -d "$CL/$U" ] && continue
      need=${NEED_MB:-$(need_mb "$MODEL" "$ML")}
      [ "$fm" -lt $((need + ${MARGIN_MB:-8000})) ] && continue
      mkdir "$CL/$U" 2>/dev/null || continue
      echo "$TAG $(hostname -s) card $CARD $(date)" > "$CL/$U/owner"; echo "$$ $need" > "$RV/$TAG"
      echo "$TASK|$UN|$REL|$MODEL|$ML|$need|$fm"; return 0
    done < "$f"
  done
  return 1
}
cache_for() {                      # $1 base model -> the cache directory that holds it (top level first, then hub/)
  local d="models--${1//\//--}"
  if [ -d "$B/shared_hf_cache/$d/snapshots" ]; then echo "$B/shared_hf_cache"; elif [ -d "$B/shared_hf_cache/hub/$d/snapshots" ]; then echo "$B/shared_hf_cache/hub"; else echo ""; fi
}
echo "WORKER_START $TAG (v4) card $CARD $(hostname -s) $(date)"; idle=0; fast_fail=0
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
  lock; u=$(next_unit); got=$?; unlock
  if [ $got -ne 0 ]; then
    [ "${wait_said:-0}" = 1 ] || { echo "no unit fits or none is left (free for this sweep: $(eff_free) MiB): $TAG waits $(date)"; wait_said=1; }
    idle=$((idle+5)); [ $idle -gt ${IDLE_MAX:-600} ] && { echo "no unit for ${IDLE_MAX:-600} minutes: $TAG stops $(date)"; break; }
    sleep 300; continue
  fi
  idle=0; wait_said=0; IFS='|' read -r TASK UN REL MODEL ML need fm <<< "$u"
  U="${TASK}__${UN}"; D=$NR/$REL; RUN=$D/rm_out_seed${SEED}
  export DENSE_SCORE_MAXLEN=$ML
  hc=$(cache_for "$MODEL")
  if [ -z "$hc" ]; then echo "MODEL_NOT_CACHED $MODEL: $U left unclaimed, $TAG stops $(date)"; rm -rf "$CL/$U"; rm -f "$RV/$TAG"; break; fi
  export HF_HUB_CACHE=$hc TRANSFORMERS_CACHE=$hc
  if [ ! -f "$RUN/RUN_DONE" ]; then
    mkdir -p "$RUN"; led "train $U" CLAIM; t0=$(date +%s); echo "TRAIN_START $U ($MODEL, $ML tokens; reserved $need MiB of $fm free) $(date)"
    $PY "$NR/methods/dense/train_reward_model.py" \
      --data_path "$D/data.csv" --split_dir "$D/split" \
      --model_name "$MODEL" --lora_r 16 --lora_alpha 32 \
      --learning_rate 5e-5 --batch_size 16 --eval_batch_size 32 \
      --gradient_accumulation_steps 1 --max_length $ML --epochs 2 \
      --gradient-checkpointing --selection_split eval \
      --seed $SEED --output_dir "$RUN" > "$RUN.train.log" 2>&1 &
    tp=$!; echo "$tp $need" > "$RV/$TAG"; wait $tp; rc=$?; led "train $U" "RELEASE rc=$rc"
    if [ $rc -ne 0 ]; then
      rm -f "$RV/$TAG"
      if /usr/bin/grep -a -q "OutOfMemoryError\|CUDA out of memory" "$RUN.train.log" 2>/dev/null && [ "$(cat "$OOM/$U" 2>/dev/null | wc -l)" -lt ${OOM_RETRIES:-3} ]; then
        echo "$(date) $TAG" >> "$OOM/$U"; mv "$RUN.train.log" "$RUN.train.log.oom$(cat "$OOM/$U" | wc -l)"
        echo "TRAIN_OOM $U after $(( $(date +%s) - t0 )) s: claim released, to be retried $(date)"; rm -rf "$CL/$U"; sleep 300; continue
      fi
      echo "TRAIN_FAILED $U rc=$rc after $(( $(date +%s) - t0 )) s (see $RUN.train.log) $(date)"; echo "train failed rc=$rc $(date)" > "$CL/$U/FAILED"
      if [ $(( $(date +%s) - t0 )) -lt 120 ]; then fast_fail=$((fast_fail+1)); else fast_fail=0; fi
      [ $fast_fail -ge 3 ] && { echo "three quick failures in a row: $TAG stops $(date)"; break; }
      continue
    fi
    touch "$RUN/RUN_DONE"; fast_fail=0; echo "TRAIN_DONE $U $(( $(date +%s) - t0 )) s"
  fi
  led "eval pass $U" CLAIM
  $PY "$NR/methods/dense/score_eval_dense_v5_anybase.py" --dir "$D" --name "ds_${U}" > "$D/score_eval_ds20261215.log" 2>&1 &
  sp=$!; echo "$sp $need" > "$RV/$TAG"; wait $sp; rc=$?; rm -f "$RV/$TAG"; led "eval pass $U" "RELEASE rc=$rc"
  if [ -f "$RUN/preds_test.csv" ]; then echo "UNIT_DONE $U $(tr -d '\n ' < "$D/eval_pass_results.json" 2>/dev/null | cut -c1-260) $(date)"
  else echo "EVAL_FAILED $U rc=$rc (see $D/score_eval_ds20261215.log) $(date)"; echo "eval failed rc=$rc $(date)" > "$CL/$U/FAILED"; fi
done
rm -f "$RV/$TAG"; echo "WORKER_DONE $TAG $(date)"
