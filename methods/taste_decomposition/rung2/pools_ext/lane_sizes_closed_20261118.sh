#!/bin/bash
# sk3: judge and dense-score one group of generators of the size ladder under one tag, with the Stack Overflow base block first.
# usage: lane_sizes_closed_20261118.sh <card> <tag> <sources> [task ...]   (never card 1 or 2; default tasks: the nine ladder tasks)
#  1. run_bank_retry.sh: so_accepted_baseonly (so_votes and so_accepted read their base scores from it under the same tag)
#  2. run_score_v2.sh: judge + dense for every task
#  3. run_bank_retry.sh over every task: a judge step that failed at engine start-up is tried again (finished ones are skipped)
# Markers: LANE_TAG_DONE <tag> | LANE_TAG_FAILED <tag>: <tasks>
C=$1; TAG=$2; SRC=$3; shift 3
case "$C" in ""|1|2) echo "usage: lane_sizes_closed_20261118.sh <card> <tag> <sources> [task ...]   (cards 1 and 2 are kept free)"; exit 2;; esac
NR=/lfs/skampere3/0/alexspan/norm-research; P=$NR/methods/taste_decomposition/rung2/pools_ext; cd $P || exit 1
TASKS=${*:-patent_outcome homepage_curation_storygrouped bbc_mostread reedsy_contest so_votes hashtagwars_verdict so_accepted mathse_bounty peer_bestpaper}
NEEDBASE=0; for T in $TASKS; do case $T in so_votes|so_accepted) NEEDBASE=1;; esac; done
echo "=== $(date) lane_sizes_closed card $C tag $TAG sources $SRC tasks: $TASKS"
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$C | job=size ladder scoring $TAG $SRC | CLAIM" >> $NR/gpu_ledger.txt
[ $NEEDBASE = 1 ] && bash run_bank_retry.sh $C .45 $TAG $SRC so_accepted_baseonly > score_$TAG.log 2>&1
bash run_score_v2.sh $C .45 $TAG $SRC $TASKS >> score_$TAG.log 2>&1
bash run_bank_retry.sh $C .45 $TAG $SRC $TASKS >> score_$TAG.log 2>&1
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$C | job=size ladder scoring $TAG $SRC | RELEASE" >> $NR/gpu_ledger.txt
BAD=""; for T in $TASKS; do [ -f bank_scores_${T}__$TAG.npz ] && [ -f dense_scores_${T}__$TAG.csv ] || BAD="$BAD $T"; done
[ -z "$BAD" ] && echo "LANE_TAG_DONE $TAG $(date)" || echo "LANE_TAG_FAILED $TAG:$BAD (see score_$TAG.log)"
