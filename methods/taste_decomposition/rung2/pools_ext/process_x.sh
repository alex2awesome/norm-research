#!/bin/bash
# laptop: usage process_x.sh <X task> <item set> [<X task> <item set> ...]   copy the scores of an x-item set back from sk3 and fit the articulated score
R=sk3:/lfs/skampere3/0/alexspan/norm-research/methods/taste_decomposition/rung2/pools_ext
cd "$(dirname "$0")"
while [ $# -ge 2 ]; do
  X=$1; N=$2; shift 2
  rsync -a "$R/bank_scores_${X}__x_${N}.*" "$R/dense_scores_${X}__x_${N}.*" . || { echo "no scores for $X x_$N"; continue; }
  echo "=== $(date +%T) $X x:$N"; tr -d '\n' < dense_scores_${X}__x_${N}.report.json | cut -c1-260; echo
  python3 select_ext.py --task $X --sources x:$N --tag x_$N 2>&1 | grep -E "^\[|EXT_SELECT|Error|Traceback|assert" | cut -c1-220
done
