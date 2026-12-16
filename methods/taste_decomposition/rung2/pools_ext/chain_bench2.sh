#!/bin/bash
# sk3, side study: further benchmark pairings. usage: chain_bench2.sh <card> [log to wait for] [marker]
#   proof sets -> Math.SE bounty models; CodeJudgeBench -> Stack Overflow accepted-answer models (base block under so_accepted_baseonly first).
# The Stack Overflow part waits for the marker in the given log, so that two jobs never score one task at the same time.
C=$1; WAITLOG=$2; MARK=$3; cd /lfs/skampere3/0/alexspan/norm-research/methods/taste_decomposition/rung2/pools_ext
for N in bench_proofbench_mse bench_opc_mse; do
  bash run_bank_retry.sh $C 0.45 x_$N x:$N mathse_bounty
  bash run_dense_fix.sh $C x_$N x:$N mathse_bounty
  echo "BENCH_DONE $N $(date)"
done
if [ -n "$WAITLOG" ]; then until grep -q "$MARK" "$WAITLOG" 2>/dev/null; do sleep 120; done; fi
N=bench_codejudge
bash run_bank_retry.sh $C 0.45 x_$N x:$N so_accepted_baseonly so_accepted
bash run_dense_fix.sh $C x_$N x:$N so_accepted
echo "BENCH_DONE $N $(date)"
echo "CHAIN_BENCH2_DONE $(date)"
