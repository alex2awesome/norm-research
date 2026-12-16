#!/bin/bash
# laptop: usage watch_wave2.sh <task> [task ...]
# Polls sk3; when a task has its judge scores and a dense score for every item, copies it back, fits the articulated model, reads it
# out, and prints ONE line (TASK_DONE ... / TASK_FAIL ...). Tasks already read out (process_<task>__${TAG}.done) are skipped.
RD=/lfs/skampere3/0/alexspan/norm-research/methods/taste_decomposition/rung2/pools_ext; R=sk3:$RD
cd "$(dirname "$0")"; todo="$*"; TAG=${TAG:-open}; SRC=${SRC:-qwen14b,phi4}
while [ -n "$todo" ]; do
  st=$(ssh -o ConnectTimeout=20 sk3 "cd $RD; for t in $todo; do [ -f bank_scores_\${t}__${TAG}.npz ] && echo \"B \$t\"; grep -l \"FAILED bank \$t\" bank3_*.log bank4_*.log 2>/dev/null | head -1 | sed \"s/^/F \$t /\"; done" < /dev/null 2>/dev/null)
  for t in $todo; do
    if [ -f process_${t}__${TAG}.done ]; then todo=$(echo $todo | tr ' ' '\n' | grep -vx "$t" | tr '\n' ' ' | sed 's/ *$//'); continue; fi
    if echo "$st" | grep -q "^F $t "; then echo "TASK_FAIL $t: judge did not start after the retries ($(echo "$st" | grep "^F $t " | cut -d' ' -f3))"; todo=$(echo $todo | tr ' ' '\n' | grep -vx "$t" | tr '\n' ' ' | sed 's/ *$//'); continue; fi
    echo "$st" | grep -qx "B $t" || continue
    rsync -a "$R/bank_scores_${t}__${TAG}.*" "$R/dense_scores_${t}__${TAG}.*" . 2>/dev/null
    ok=$(TAG=$TAG python3 - "$t" <<'PY' 2>/dev/null
import sys, csv, os, numpy as np
t = sys.argv[1]; TAG = os.environ.get("TAG", "open"); csv.field_size_limit(10 ** 9)
try:
    ids = {str(i) for i in np.load(f"bank_scores_{t}__{TAG}.npz", allow_pickle=True)["ids"]}; d = {r["id"] for r in csv.DictReader(open(f"dense_scores_{t}__{TAG}.csv"))}
    print("yes" if ids <= d else "no")
except Exception:
    print("no")
PY
)
    [ "$ok" = "yes" ] || continue
    ./process_task.sh $TAG $SRC $t > process_${t}__${TAG}.log 2>&1
    line=$(grep -E "^$t +$TAG " process_${t}__${TAG}.log | tr -s ' ' | cut -c1-200)
    auc=$(grep -o '"auc_VA_oof_E": [0-9.]*' process_${t}__${TAG}.log | head -1); den=$(grep -o '"battery_auc": [0-9.]*, "registered_heldout_auc": [0-9.]*, "battery_void": [a-z]*' process_${t}__${TAG}.log | head -1)
    ab=$(grep "'A_base'" process_${t}__${TAG}.log | grep -o "'equal_frac': [0-9.na]*" | head -1)
    if [ -n "$line" ]; then echo "TASK_DONE $line | $auc | $den | A_base $ab"; touch process_${t}__${TAG}.done; else echo "TASK_FAIL $t: readout produced no line ($(grep -E 'Error|assert|Traceback' process_${t}__${TAG}.log | tail -1 | cut -c1-160))"; fi
    todo=$(echo $todo | tr ' ' '\n' | grep -vx "$t" | tr '\n' ' ' | sed 's/ *$//')
  done
  [ -n "$todo" ] && sleep 90
done
echo "WATCH_WAVE2_END"
