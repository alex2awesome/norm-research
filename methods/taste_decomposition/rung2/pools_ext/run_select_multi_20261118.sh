#!/bin/bash
# laptop: one fit of the articulated model per ladder task, scoring every tag given.
# usage: run_select_multi_20261118.sh "<tag:sources;tag:sources>" [parallel tasks, default 3] [task ...]
# (2026-11-18: the first version used xargs -I, whose replaced command is capped at 255 bytes on macOS, so only three tasks ran)
cd "$(dirname "$0")"; TAGS=$1; PAR=${2:-3}; shift 2 2>/dev/null
TASKS=${*:-so_votes so_accepted mathse_bounty peer_bestpaper reedsy_contest hashtagwars_verdict bbc_mostread homepage_curation_storygrouped patent_outcome}
one() { OMP_NUM_THREADS=3 python3 select_multi.py --task $1 --tags "$TAGS" >> select_multi_$1.log 2>&1; echo "$(date +%T) $1: $(grep -E "SELECT_MULTI_DONE|Error|SKIPPED" select_multi_$1.log | tail -1 | cut -c1-150)"; }
PIDS=""
for T in $TASKS; do
  one $T & PIDS="$PIDS $!"
  while [ $(jobs -rp | wc -l) -ge $PAR ]; do sleep 5; done
done
for p in $PIDS; do wait $p; done
echo "SELECT_MULTI_ALL_DONE $(date +%T)"
