#!/bin/bash
# laptop: as each task finishes judge + dense scoring on sk3 (tag open), copy it back, fit the articulated model, read out
R=sk3:/lfs/skampere3/0/alexspan/norm-research/methods/taste_decomposition/rung2/pools_ext
cd "$(dirname "$0")"
todo="press_verdict hashtagwars_verdict aops_curation nc_responded"
while [ -n "$todo" ]; do
  done_list=$(ssh -o ConnectTimeout=20 sk3 "cd ${R#sk3:}; grep -o 'EXT_DENSE_DONE {\"task\": \"[a-z_]*' score_open.log | sed 's/.*\"//'; grep -c SCORE_CHAIN_DONE score_open.log" < /dev/null 2>/dev/null)
  for t in $todo; do
    if echo "$done_list" | grep -qx "$t"; then
      rsync -a "$R/bank_scores_${t}__open.*" "$R/dense_scores_${t}__open.*" "$R/candidates_${t}_*.csv" . 
      echo "=== $(date +%T) $t"; cat dense_scores_${t}__open.report.json | tr -d '\n' | cut -c1-260; echo
      python3 select_ext.py --task $t --sources qwen14b,phi4 --tag open 2>&1 | grep -E "^\[|block|seed|EXT_SELECT" | cut -c1-260
      python3 readout_ext.py $t
      todo=$(echo $todo | tr ' ' '\n' | grep -vx "$t" | tr '\n' ' ' | sed 's/ *$//')
    fi
  done
  if [ "$(echo "$done_list" | tail -1)" != "0" ] && [ -n "$todo" ]; then echo "chain finished but missing: $todo"; break; fi
  [ -n "$todo" ] && sleep 120
done
echo WATCH_OPEN_DONE
