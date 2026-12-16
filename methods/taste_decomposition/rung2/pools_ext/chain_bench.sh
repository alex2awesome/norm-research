#!/bin/bash
# sk3: side study, external benchmarks scored by our task models. usage: chain_bench.sh <card>
# Waits until the code_v3 generator has left the card, then judges and dense-scores each benchmark item set.
C=$1; cd /lfs/skampere3/0/alexspan/norm-research/methods/taste_decomposition/rung2/pools_ext
until grep -q "generation ended" chain_code_v3.log 2>/dev/null; do sleep 60; done
run () {  # <X task> <benchmark set>
  bash run_bank_retry.sh $C 0.41 x_$2 x:$2 $1
  bash run_dense_fix.sh $C x_$2 x:$2 $1
  echo "BENCH_DONE $2 $(date)"
}
run peer_verdict bench_brainbench
run aops_curation bench_proofbench
run aops_curation bench_opc
run bbc_mostread bench_upworthy
echo "CHAIN_BENCH_DONE $(date)"
