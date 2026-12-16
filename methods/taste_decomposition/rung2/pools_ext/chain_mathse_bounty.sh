#!/bin/bash
# sk3: after generation for the pool set mathse_bounty ends, judge the candidates (card 6), then, once the dense retrain is
# done, score them with the dense model (card 7).  Log: chain_mathse_bounty.log
cd /lfs/skampere3/0/alexspan/norm-research/methods/taste_decomposition/rung2/pools_ext
DD=/lfs/skampere3/0/alexspan/norm-research/datasets/math-se/mathse_bounty/dense_standard_mathse_bounty/rm_out_seed42_retrain20261115
export HOME=/lfs/skampere3/0/alexspan NR_REPO=/lfs/skampere3/0/alexspan/norm-research
until grep -q "GEN_SEQ_DONE" gen_mathse_bounty.log 2>/dev/null; do sleep 60; done
echo "=== $(date) generation ended"; wc -l candidates_mathse_bounty_*.csv
bash run_bank_retry.sh 6 0.41 open qwen14b,phi4 mathse_bounty
until [ -f "$DD/RUN_DONE" ] || grep -q DENSE_TRAIN_FAILED train_mathse_bounty_seed42.log; do sleep 60; done
[ -f "$DD/RUN_DONE" ] && bash run_dense_fix.sh 7 open qwen14b,phi4 mathse_bounty
echo "CHAIN_MATHSE_BOUNTY_DONE $(date)"
