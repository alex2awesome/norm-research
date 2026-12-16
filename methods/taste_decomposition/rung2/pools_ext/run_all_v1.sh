#!/bin/bash
# sk3 orchestrator: wait for the first generation chains, generate the comment task once its briefs are synced,
# then judge + dense scoring of the open-model candidates for all five tasks. Card 6 only.
cd /lfs/skampere3/0/alexspan/norm-research/methods/taste_decomposition/rung2/pools_ext
until grep -q GEN_CHAIN_DONE gen_qwen14b.log && grep -q GEN_CHAIN_DONE gen_phi4.log; do sleep 30; done
until [ "$(wc -l < briefs_nc_responded.jsonl)" -ge 148 ]; do sleep 30; done
pids=""
for F in qwen14b phi4; do ./run_gen_v1.sh $F 6 nc_responded > gen_nc_$F.log 2>&1 < /dev/null & pids="$pids $!"; done
wait $pids
./run_score_v1.sh 6 open qwen14b,phi4 peer_verdict press_verdict hashtagwars_verdict aops_curation nc_responded > score_open.log 2>&1
echo "ALL_V1_DONE $(date)"
