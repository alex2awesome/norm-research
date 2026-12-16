#!/bin/bash
# Sequential chain v2 for ONE sk3 GPU.  Step specs:
#   BATTERY:<cell>   rescoring_battery.py (C/E/F legs)          gemma4 env
#   DGEN             d_pilot_gen.py (D pilot descriptions)      gemma4 env
#   DTRAIN           d_pilot_train.sh (3 LoRA arms + scoring)    ai_usage env, needs >= 60 GB free
# Waits for <wait_tag>'s pid to exit first; re-measures free memory before every launch (squeeze
# rule util = (free-5000)/183359 capped .48); resumable steps are relaunched up to 6 times.
#   bash chain2_sk3.sh <gpu> <wait_tag> STEP [STEP ...]
set -u
GPU="$1"; WAIT="$2"; shift 2
export HOME=/lfs/skampere3/0/alexspan
NR=$HOME/norm-research; L=$NR/outputs/residual_battery/logs
cd $NR/methods/taste_decomposition/residual_battery || exit 1
wait_pid() { local f="$L/$1.pid"; [ -f "$f" ] || return 0; local p; p=$(cat "$f"); while kill -0 "$p" 2>/dev/null; do sleep 120; done; }
free_mib() { read USED TOTAL <<< $(timeout 20 nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits -i $GPU | tr ',' ' '); echo $((TOTAL-USED)); }
# GPU=any: pick the sk3 card with the most free memory (co-tenant stacking is sanctioned; never touch tenants)
pick_gpu() { timeout 20 nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits | awk -F', ' '{print $1, $3-$2}' | sort -k2 -n -r | head -1; }
MAX_TRIES=${MAX_TRIES:-6}
GPU_ARG="$GPU"
wait_pid "$WAIT"
for STEP in "$@"; do
  KIND="${STEP%%:*}"; CELL="${STEP#*:}"
  case "$KIND" in
    BATTERY) TAG="${CELL}_full"; DONE="^ALL_DONE $CELL";;
    DGEN)    TAG="dgen_cw";       DONE="^DGEN_DONE";;
    DTRAIN)  TAG="dtrain_cw";     DONE="^DTRAIN_DONE";;
    *) echo "unknown step $STEP"; continue;;
  esac
  if grep -q "$DONE" "$L/$TAG.log" 2>/dev/null; then echo "$(date) $STEP already done"; continue; fi
  try=0
  while [ $try -lt $MAX_TRIES ]; do
    try=$((try+1))
    NEED=72000; [ "$KIND" = "DTRAIN" ] && NEED=60000
    if [ "$GPU_ARG" = "any" ]; then read GPU FREE <<< $(pick_gpu); else FREE=$(free_mib); fi
    if [ "$FREE" -lt "$NEED" ]; then echo "$(date) GPU$GPU free=$FREE < $NEED; waiting (try $try/$MAX_TRIES)"; sleep 600; continue; fi
    UTIL=$(python3 -c "print(min(0.48, round(($FREE-5000)/183359, 3)))")
    echo "$(date) launching $STEP on GPU$GPU (free=$FREE util=$UTIL)"
    case "$KIND" in
      BATTERY) bash launch_sk3.sh $GPU $TAG rescoring_battery.py --cell $CELL --legs record,holistic,sampled,frame,para --gpu-mem $UTIL --max-num-seqs 64 --chunk 12000;;
      DGEN)    bash launch_sk3.sh $GPU $TAG d_pilot_gen.py --gpu-mem $UTIL --max-num-seqs 48;;
      DTRAIN)  setsid nohup env GPU=$GPU bash d_pilot_train.sh > "$L/$TAG.log" 2>&1 < /dev/null & echo $! > "$L/$TAG.pid";;
    esac
    sleep 90; wait_pid "$TAG"
    if grep -q "$DONE" "$L/$TAG.log" 2>/dev/null; then break; fi
    echo "$(date) $STEP exited without its DONE marker (attempt $try); relaunching"; sleep 120
  done
done
echo "$(date) CHAIN2_DONE"
