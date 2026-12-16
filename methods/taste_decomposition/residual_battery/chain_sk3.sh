#!/bin/bash
# Sequential chain for the residual battery on ONE sk3 GPU: wait for the running job (pid file)
# to exit, then launch each remaining cell in turn, re-measuring free memory before every launch
# (squeeze rule: util = (free - 5000)/183359 capped at .48).  Detached; log per cell.
#   bash chain_sk3.sh <gpu> <wait_tag> <cell> [<cell> ...]
set -u
GPU="$1"; WAIT="$2"; shift 2
export HOME=/lfs/skampere3/0/alexspan
NR=$HOME/norm-research; L=$NR/outputs/residual_battery/logs
cd $NR/methods/taste_decomposition/residual_battery || exit 1
wait_pid() { local f="$L/$1.pid"; [ -f "$f" ] || return 0; local p; p=$(cat "$f"); while kill -0 "$p" 2>/dev/null; do sleep 120; done; }
wait_pid "$WAIT"
for CELL in "$@"; do
  TAG="${CELL}_full"
  if grep -q "^ALL_DONE $CELL" "$L/$TAG.log" 2>/dev/null; then echo "$(date) $CELL already done"; continue; fi
  for try in 1 2 3 4 5 6; do
    read USED TOTAL <<< $(timeout 20 nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits -i $GPU | tr ',' ' ')
    FREE=$((TOTAL-USED))
    if [ "$FREE" -lt 72000 ]; then echo "$(date) GPU$GPU free=$FREE < 72000 MiB; waiting (try $try)"; sleep 600; continue; fi
    UTIL=$(python3 -c "print(min(0.48, round(($FREE-5000)/183359, 3)))")
    echo "$(date) launching $CELL on GPU$GPU util=$UTIL (free=$FREE)"
    bash launch_sk3.sh $GPU $TAG rescoring_battery.py --cell $CELL --legs record,holistic,sampled,frame,para --gpu-mem $UTIL --max-num-seqs 48 --chunk 12000
    sleep 60; wait_pid "$TAG"
    if grep -q "^ALL_DONE $CELL" "$L/$TAG.log" 2>/dev/null; then break; fi
    echo "$(date) $CELL exited without ALL_DONE (attempt $try); relaunching (resumable parts are kept)"; sleep 120
  done
done
echo "$(date) CHAIN_DONE"
