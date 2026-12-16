#!/bin/bash
# sk3: after chain_bench.sh ends, judge again any benchmark set whose judge pass failed for lack of free memory
# (run_bank_retry.sh skips a set that already has its bank_scores file). usage: chain_bench_retry.sh <card>
C=$1; cd /lfs/skampere3/0/alexspan/norm-research/methods/taste_decomposition/rung2/pools_ext
until grep -q "CHAIN_BENCH_DONE" chain_bench.log 2>/dev/null; do sleep 60; done
bash run_bank_retry.sh $C 0.41 x_bench_brainbench x:bench_brainbench peer_verdict
bash run_bank_retry.sh $C 0.41 x_bench_proofbench x:bench_proofbench aops_curation
bash run_bank_retry.sh $C 0.41 x_bench_opc x:bench_opc aops_curation
bash run_bank_retry.sh $C 0.41 x_bench_upworthy x:bench_upworthy bbc_mostread
echo "CHAIN_BENCH_RETRY_DONE $(date)"
