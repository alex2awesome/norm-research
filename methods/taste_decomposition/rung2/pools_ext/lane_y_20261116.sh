#!/bin/bash
# sk3, restart after the GPU driver hang of 2026-11-15: finish law_se (population and candidates were judged before the hang; dense seed 42
# is trained), then wp_award. usage: lane_y_20261116.sh <card>
#  1. law_se: dense seeds 1 and 2 + eval pass (run_lawse_dense.sh skips seed 42, which has RUN_DONE), then dense scoring of the candidates;
#  2. wp_award: chain_wpextra.sh <card> <card> .45 (judge and dense on the same card), started only when law_se has released the card.
C=$1; NR=/lfs/skampere3/0/alexspan/norm-research; L=$NR/datasets/law_se; P=$NR/methods/taste_decomposition/rung2/pools_ext
case "$C" in ""|1|2) echo "usage: lane_y_20261116.sh <card>  (cards 1 and 2 are kept free)"; exit 2;; esac
cd $P || exit 1
echo "=== $(date) law_se dense (seeds 1, 2 + eval pass) on card $C"
bash $L/dense_standard/run_lawse_dense.sh $C > $L/dense_standard/run_lawse_dense.out 2>&1
if grep -q LAWSE_DENSE_OK $L/dense_standard/run_lawse_dense.out; then
  grep LAWSE_DENSE_OK $L/dense_standard/run_lawse_dense.out
  bash run_dense_fix.sh $C open qwen14b,phi4 law_se
  [ -f dense_scores_law_se__open.csv ] && echo "CHAIN_LAWSE_DONE $(date)" || echo "CHAIN_LAWSE_FAILED candidate dense scoring $(date)"
else
  echo "CHAIN_LAWSE_FAILED dense training (see $L/dense_standard/run_lawse_dense.out) $(date)"
fi
bash chain_wpextra.sh $C $C .45 > chain_wpextra_r2.log 2>&1
tail -1 chain_wpextra_r2.log
echo "LANE_Y_DONE $(date)"
