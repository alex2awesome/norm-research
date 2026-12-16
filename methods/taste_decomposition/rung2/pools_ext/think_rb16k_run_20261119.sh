#!/bin/bash
# sk3 (2026-11-19 evening): OLMo 7B Think (three stages) under the plain chat prompt with a 16,000-token reasoning budget (families *_rb16k of
# generate_ext.py). The three models generate at the same time, each on its own card with .80 of it; two passes (the second fills what a failed
# engine start left); then the patient lane scores all three under one tag.
# usage: think_rb16k_run_20261119.sh <card for SFT> <card for SFT+DPO> <card for the final model> <tag>
C1=$1; C2=$2; C3=$3; TAG=$4
for c in $C1 $C2 $C3; do case "$c" in 0|3|4|5|6|7) ;; *) echo "cards 1 and 2 are kept free"; exit 2;; esac; done
cd /lfs/skampere3/0/alexspan/norm-research/methods/taste_decomposition/rung2/pools_ext || exit 1
POOLSETS="hashtagwars_verdict bbc homepage patent_outcome so mathse_bounty peer_curation reedsy"
echo "=== $(date) think_rb16k generation on cards $C1 $C2 $C3, tag $TAG"
for pass in 1 2; do
  GPU_MEM_UTIL=.80 bash ./run_gen_sizes.sh olmo7b_think_sft_rb16k $C1 50 $POOLSETS > gen_think_rb16k_sft_pass$pass.log 2>&1 & P1=$!
  GPU_MEM_UTIL=.80 bash ./run_gen_sizes.sh olmo7b_think_dpo_rb16k $C2 50 $POOLSETS > gen_think_rb16k_dpo_pass$pass.log 2>&1 & P2=$!
  GPU_MEM_UTIL=.80 bash ./run_gen_sizes.sh olmo7b_think_rb16k $C3 50 $POOLSETS > gen_think_rb16k_final_pass$pass.log 2>&1 & P3=$!
  wait $P1; wait $P2; wait $P3
  echo "THINK_GEN_PASS_DONE $pass $(date) | $(grep -h "reasoning never closed" gen_think_rb16k_*_pass$pass.log | awk '{n+=$NF} END {print "prompts whose reasoning never closed: " n+0}')"
done
echo "4 7 6 3 5 0" > patient_cards.txt
bash ./lane_patient_v3_20261119.sh "4,7,6,3,5,0" $TAG "" "" "olmo7b_think_sft_rb16k olmo7b_think_dpo_rb16k olmo7b_think_rb16k" > lane_ptx_${TAG}p.log 2>&1
echo "THINK_RUN_DONE $TAG $(date) | $(grep -E "LANE_TAG_DONE|LANE_TAG_FAILED" lane_ptx_${TAG}p.log | tail -1)"
