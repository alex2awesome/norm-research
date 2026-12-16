#!/bin/bash
# laptop, 2026-11-28: fits (select_multi.py via run_select_multi_20261118.sh) for the tags scored on sk3 since 2026-11-26: first-wave tasks with
# rb5 ag5 osf5 + the four 35-task tags; then the other 30 tasks with rb6oss ag6oss cs8 ca4. Tag:source strings in fit_sources_20261128/.
# RESULT (2026-11-28): two fits were SKIPPED here and redone by fit_first5_fixes_20261128.sh. (1) rb5 on all five first-wave tasks: first5_tags.txt was
# written from zsh, which does not split an unquoted $VAR in a for-loop, so its rb5 sources read "qwen3_14b__rb128 512 2048 8192" (the file is left as
# it ran; use fit_sources_20261128/first5_rb5_fixed.txt). (2) osf5 on mathse_vote_score: sk3 had no rung2/rung2_e1_candidates_mathse_qwen14b.csv, so
# its bank holds 11 models (3,700 items, no Qwen 2.5 14B); fitted with fit_sources_20261128/osf5_mathse_no_qwen14b.txt.
cd "$(dirname "$0")"
bash run_select_multi_20261118.sh "$(cat fit_sources_20261128/first5_tags.txt)" 3 cw_community jokes_community mathse_vote_score jokes_removal_v2 wp_award
bash run_select_multi_20261118.sh "$(cat fit_sources_20261128/t30_tags.txt)" 3 $(cat fit_sources_20261128/t30_tasks.txt)
echo "FIT_NEW_TAGS_DONE $(date +%T)"
