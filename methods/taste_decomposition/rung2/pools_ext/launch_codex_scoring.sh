#!/bin/bash
# laptop: once the Codex AoPS fill is done and sk3's open-model scoring chain has finished, sync the Codex
# candidates to sk3, score them (tag codex) on card 6, then process each task locally as it finishes.
cd "$(dirname "$0")"
R=/lfs/skampere3/0/alexspan/norm-research/methods/taste_decomposition/rung2/pools_ext
while pgrep -f "codex_jobs_aops_curation|codex_jobs_e1_jokes" >/dev/null; do sleep 60; done
until ssh -o ConnectTimeout=20 sk3 "grep -q SCORE_CHAIN_DONE $R/score_open.log" < /dev/null 2>/dev/null; do sleep 120; done
T="peer_verdict press_verdict nc_responded hashtagwars_verdict aops_curation"
rsync -a codex_out_peer_verdict.jsonl codex_out_press_verdict.jsonl codex_out_nc_responded.jsonl codex_out_hashtagwars_verdict.jsonl codex_out_aops_curation.jsonl sk3:$R/
ssh -o ConnectTimeout=20 sk3 "cd $R && (nohup setsid ./run_score_v1.sh 6 codex codex $T > score_codex.log 2>&1 < /dev/null &)" < /dev/null
echo "codex scoring launched $(date +%T)"
todo="$T"
while [ -n "$todo" ]; do
  sleep 120
  dl=$(ssh -o ConnectTimeout=20 sk3 "cd $R; grep -o 'EXT_DENSE_DONE {\"task\": \"[a-z_]*' score_codex.log | sed 's/.*\"//'; grep -c SCORE_CHAIN_DONE score_codex.log" < /dev/null 2>/dev/null)
  for t in $todo; do
    if echo "$dl" | grep -qx "$t"; then
      rsync -a "sk3:$R/bank_scores_${t}__codex.*" "sk3:$R/dense_scores_${t}__codex.*" .
      echo "=== $(date +%T) $t"; tr -d '\n' < dense_scores_${t}__codex.report.json | cut -c1-260; echo
      python3 select_ext.py --task $t --sources codex --tag codex 2>&1 | grep -E "block|EXT_SELECT" | cut -c1-200
      python3 readout_ext.py $t
      todo=$(echo $todo | tr ' ' '\n' | grep -vx "$t" | tr '\n' ' ' | sed 's/ *$//')
    fi
  done
  if [ "$(echo "$dl" | tail -1)" != "0" ] && [ -n "$todo" ]; then echo "codex chain finished but missing: $todo"; break; fi
done
echo CODEX_SCORING_DONE
