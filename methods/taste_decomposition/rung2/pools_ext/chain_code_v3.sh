#!/bin/bash
# sk3: GitHub PR merged (code_v3). usage: chain_code_v3.sh <generation card> <scoring card>
# generation (both open models), then judge (long prompts: own share .45) and dense scoring.
GC=$1; SC=$2; cd /lfs/skampere3/0/alexspan/norm-research/methods/taste_decomposition/rung2/pools_ext
bash run_gen_seq.sh $GC 0.22 code_v3 > gen_code_v3.log 2>&1
echo "=== $(date) generation ended"; wc -l candidates_code_v3_*.csv
bash run_bank_retry.sh $SC 0.45 open qwen14b,phi4 code_v3
bash run_dense_fix.sh $SC open qwen14b,phi4 code_v3
echo "CHAIN_CODE_V3_DONE $(date)"
