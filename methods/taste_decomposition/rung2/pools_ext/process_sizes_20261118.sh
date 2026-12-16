#!/bin/bash
# laptop: bring one tag of the generator size ladder back from sk3 and apply the articulated model to its candidates.
# usage: process_sizes_20261118.sh <tag> <sources, in the order they were scored> [task ...]   (default: the nine ladder tasks)
# Unlike process_task.sh this does not run readout_ext.py, so results/goodhart_v2/pool_plane_ext.json is left as it is; read with sizes_readout.py.
R=sk3:/lfs/skampere3/0/alexspan/norm-research/methods/taste_decomposition/rung2/pools_ext
cd "$(dirname "$0")"; TAG=$1; SRC=$2; shift 2
TASKS=${*:-patent_outcome homepage_curation_storygrouped bbc_mostread reedsy_contest so_votes so_accepted hashtagwars_verdict mathse_bounty peer_bestpaper}
rsync -a --include='candidates_*.csv' --exclude='*' "$R/" . 2>/dev/null
for t in $TASKS; do
  rsync -a "$R/bank_scores_${t}__${TAG}.*" "$R/dense_scores_${t}__${TAG}.*" . 2>/dev/null
  if [ ! -f bank_scores_${t}__${TAG}.npz ] || [ ! -f dense_scores_${t}__${TAG}.csv ]; then echo "$(date +%T) $TAG $t: NO SCORES YET"; continue; fi
  if [ -f select_scores_${t}__${TAG}.csv ] && [ select_scores_${t}__${TAG}.csv -nt bank_scores_${t}__${TAG}.npz ]; then echo "$(date +%T) $TAG $t: already applied"; continue; fi
  python3 select_ext.py --task $t --sources $SRC --tag $TAG > select_${t}__${TAG}.log 2>&1
  if grep -q EXT_SELECT_DONE select_${t}__${TAG}.log; then echo "$(date +%T) $TAG $t: ok ($(tr -d '\n' < dense_scores_${t}__${TAG}.report.json | grep -o '"battery_auc": [0-9.]*'))"; else echo "$(date +%T) $TAG $t: SELECT FAILED: $(grep -E "Error|assert" select_${t}__${TAG}.log | tail -1 | cut -c1-200)"; fi
done
echo "PROCESS_SIZES_DONE $TAG"
