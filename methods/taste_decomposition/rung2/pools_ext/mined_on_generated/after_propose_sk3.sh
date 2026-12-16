#!/bin/bash
# sk3: wait for the proposer of a round, collect its criteria, then run the judge-scoring lane.  usage: after_propose_sk3.sh <round> <cards>
export HOME=/lfs/skampere3/0/alexspan; export PATH=/lfs/skampere3/0/alexspan/envs/gemma4/bin:$PATH
cd /lfs/skampere3/0/alexspan/norm-research/methods/taste_decomposition/rung2/pools_ext || exit 1
R=mined_on_generated/round$1
for i in $(seq 480); do grep -q "^PROPOSE_DONE round $1 " $R/propose_sk3.out 2>/dev/null && break; sleep 30; done
grep "^PROPOSE_DONE" $R/propose_sk3.out || { echo "MG_FAILED proposer did not finish $(date)"; exit 1; }
python3 mined_on_generated/collect_proposals.py $1 || { echo "MG_FAILED collect $(date)"; exit 1; }
{ sed -n 1,43p lane_patient_v3_20261119.sh; cat mined_on_generated/score_tail_sk3.txt; } > mined_on_generated/score_sk3.sh
exec bash mined_on_generated/score_sk3.sh $2 $1
