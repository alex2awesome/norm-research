#!/bin/bash
# sk3: r/WritingPrompts awards (wp_award, registry t2_wpextra.py). usage: chain_wpextra.sh <judge card> <dense card>
# (wp_removal, the other task planned for t2_wpextra, was not built: see t2_wpextra.py's docstring.)
# 1. judge the frame rows (eval + test of the population, 1,501 rows x 45 criteria = 67,545 prompts) on <judge card>, one offline
#    vLLM batch (up to 3 engine starts; finished shards are kept); in parallel, on <dense card>, train the three dense seeds
#    (42, 1, 2) and run the eval pass that writes the preds the registry reads its registered AUC from;
# 2. no generation: the pool set is cw_community's stored second-generation candidates (Qwen2.5-14B, Phi-4; 150 prompt posts that
#    wp_award's dense model did not train on; t2_wpextra.py --cands-reuse);
# 3. when both are done, on <judge card>: judge (run_bank_retry.sh) and dense-score (run_dense_fix.sh) the 1,800 candidates and the
#    400 reference rows under the open tag. No Codex candidates exist for this pool set.
# Cards 1 and 2 are kept free (reserved). Run detached, e.g.
#   cd <pools_ext> && setsid nohup bash chain_wpextra.sh <JC> <DC> > chain_wpextra.log 2>&1 < /dev/null &
JC=$1; DC=$2; U=${3:-.55}      # optional third argument: the judge engine's own share of the card
for c in "$JC" "$DC"; do case "$c" in ""|1|2) echo "usage: chain_wpextra.sh <judge card> <dense card>  (cards 1 and 2 are kept free)"; exit 1;; esac; done
NR=/lfs/skampere3/0/alexspan/norm-research; W=$NR/datasets/creative-writing/wp_award; P=$NR/methods/taste_decomposition/rung2/pools_ext
echo "=== $(date) chain_wpextra judge card $JC, dense card $DC"
(bash $W/dense_standard/run_wp_award_dense.sh $DC > $W/dense_standard/run_wp_award_dense.out 2>&1 &)
ok=0
for k in 1 2 3; do
  bash $W/va/run_score_wp_award_bank.sh $JC $U > $W/va/run_score_wp_award_bank.out 2>&1
  if grep -q WP_AWARD_BANK_OK $W/va/run_score_wp_award_bank.out; then ok=1; break; fi
  echo "=== $(date) population judging attempt $k failed (see $W/va/score_wp_award_bank.log)"; sleep 75
done
[ $ok = 1 ] || { echo "CHAIN_WPEXTRA_FAILED population judging $(date)"; exit 1; }
echo "=== $(date) population judged"
until grep -q -E "WP_AWARD_DENSE_OK|WP_AWARD_DENSE_FAILED|WP_AWARD_DENSE_EVAL_FAILED" $W/dense_standard/run_wp_award_dense.out 2>/dev/null; do sleep 60; done
grep -q WP_AWARD_DENSE_OK $W/dense_standard/run_wp_award_dense.out || { echo "CHAIN_WPEXTRA_FAILED dense $(date)"; exit 1; }
echo "=== $(date) dense trained: $(grep WP_AWARD_DENSE_OK $W/dense_standard/run_wp_award_dense.out)"
cd $P || exit 1
bash run_bank_retry.sh $JC $U open qwen14b,phi4 wp_award
bash run_dense_fix.sh $JC open qwen14b,phi4 wp_award
echo "CHAIN_WPEXTRA_DONE $(date)"
