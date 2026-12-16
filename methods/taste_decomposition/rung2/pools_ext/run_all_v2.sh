#!/bin/bash
# sk3 orchestrator v2 (v1 failed: two engines started together on one card each saw the other's memory).
# One engine at a time on card 6: generation family by family, then judge + dense scoring.
cd /lfs/skampere3/0/alexspan/norm-research/methods/taste_decomposition/rung2/pools_ext
export GPU_MEM_UTIL=0.5
for F in qwen14b phi4; do
  ./run_gen_v1.sh $F 6 hashtagwars_verdict peer_verdict press_verdict aops_curation > gen2_$F.log 2>&1 < /dev/null
done
until [ "$(wc -l < briefs_nc_responded.jsonl)" -ge 148 ]; do sleep 30; done
for F in qwen14b phi4; do ./run_gen_v1.sh $F 6 nc_responded > gen2_nc_$F.log 2>&1 < /dev/null; done
./run_score_v1.sh 6 open qwen14b,phi4 peer_verdict press_verdict hashtagwars_verdict aops_curation nc_responded > score_open.log 2>&1
echo "ALL_V2_DONE $(date)"
