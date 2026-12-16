#!/bin/bash
# sk3, restart after the GPU driver hang of 2026-11-15: the outcome and benchmark item sets that were frozen or queued, then compet_editorial.
# usage: lane_x_20261116.sh <card> [log to wait for before compet_editorial] [marker regex]
# NOT chain_so_mined.sh again: its first step would move the mined bank_scores_so_{bounty,accepted}__{open,codex}.npz over the base-only files.
#  1. dense scoring of the two sets whose judging finished before the hang (sovotes_to_accepted, bench_opc_mse);
#  2. sovotes_to_bounty: judge (base block under so_accepted_baseonly, reused by so_votes) + dense;
#  3. bench_codejudge: judge (so_accepted_baseonly, then so_accepted) + dense. Steps 2 and 3 are serial: both score so_accepted_baseonly.
#  4. compet_editorial (judge and dense both on <card>), after the marker appears in the given log (so the card is not over-committed).
C=$1; WAITLOG=$2; MARK=$3; cd /lfs/skampere3/0/alexspan/norm-research/methods/taste_decomposition/rung2/pools_ext || exit 1
case "$C" in ""|1|2) echo "usage: lane_x_20261116.sh <card>  (cards 1 and 2 are kept free)"; exit 2;; esac
bash run_dense_fix.sh $C x_sovotes_to_accepted x:sovotes_to_accepted so_votes; echo "X_DONE sovotes_to_accepted $(date)"
bash run_dense_fix.sh $C x_bench_opc_mse x:bench_opc_mse mathse_bounty;        echo "BENCH_DONE bench_opc_mse $(date)"
N=sovotes_to_bounty
bash run_bank_retry.sh $C 0.45 x_$N x:$N so_accepted_baseonly so_votes
bash run_dense_fix.sh $C x_$N x:$N so_votes; echo "X_DONE $N $(date)"
N=bench_codejudge
bash run_bank_retry.sh $C 0.45 x_$N x:$N so_accepted_baseonly so_accepted
bash run_dense_fix.sh $C x_$N x:$N so_accepted; echo "BENCH_DONE $N $(date)"
echo "LANE_X_SETS_DONE $(date)"
if [ -n "$WAITLOG" ]; then until grep -q -E "$MARK" "$WAITLOG" 2>/dev/null; do sleep 120; done; echo "=== $(date) card released by $WAITLOG"; fi
JUDGE_UTIL=0.45 bash chain_compet.sh $C $C
echo "LANE_X_DONE $(date)"
