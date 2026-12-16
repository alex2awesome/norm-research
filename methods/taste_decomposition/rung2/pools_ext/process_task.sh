#!/bin/bash
# laptop: usage process_task.sh <tag> <sources> <task> [task ...]   copy a scored task back from sk3, fit the articulated model, read out
R=sk3:/lfs/skampere3/0/alexspan/norm-research/methods/taste_decomposition/rung2/pools_ext
cd "$(dirname "$0")"; TAG=$1; SRC=$2; shift 2
rsync -a --include='candidates_*.csv' --exclude='*' "$R/" . 2>/dev/null
for t in "$@"; do
  rsync -a "$R/bank_scores_${t}__${TAG}.*" "$R/dense_scores_${t}__${TAG}.*" . || { echo "no scores for $t"; continue; }
  echo "=== $(date +%T) $t"; tr -d '\n' < dense_scores_${t}__${TAG}.report.json | cut -c1-330; echo
  python3 select_ext.py --task $t --sources $SRC --tag $TAG 2>&1 | grep -E "^\[|block|seed|EXT_SELECT|Error|Traceback|assert" | cut -c1-260
  python3 readout_ext.py $t 2>&1 | grep -v "^\[tasks2\]"
done
