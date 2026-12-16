#!/bin/bash
# laptop, 2026-11-28: the two first-wave fits that fit_new_tags_20261128.sh skipped.
#  rb5: first5_tags.txt was built in zsh, which did not split the budget list (source "qwen3_14b__rb128 512 2048 8192"); sources rebuilt in bash.
#  osf5 mathse_vote_score: sk3 has no rung2/rung2_e1_candidates_mathse_qwen14b.csv, so its bank holds the other 11 models (3,700 items); fit on those.
cd "$(dirname "$0")"
bash run_select_multi_20261118.sh "$(cat fit_sources_20261128/first5_rb5_fixed.txt)" 3 cw_community jokes_community mathse_vote_score jokes_removal_v2 wp_award
bash run_select_multi_20261118.sh "$(cat fit_sources_20261128/osf5_mathse_no_qwen14b.txt)" 1 mathse_vote_score
echo "FIT_FIRST5_FIXES_DONE $(date +%T)"
