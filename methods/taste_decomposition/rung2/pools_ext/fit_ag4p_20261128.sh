#!/bin/bash
# laptop, 2026-11-28: fit (select_multi.py) of the GPT-6.2 Sol team scores, tag ag4p, fetched from sk3 after lane_closed_teams_v6_20261128.sh finished
# its parts "six" and "new16" (29 tasks; HashtagWars is not run for team writers). The five first-wave tasks follow when the lane's part "first5" ends.
# usage: fit_ag4p_20261128.sh [tasks file, default fit_sources_20261128/ag4p_tasks_29.txt]
cd "$(dirname "$0")"
TF=${1:-fit_sources_20261128/ag4p_tasks_29.txt}
bash run_select_multi_20261118.sh "$(cat fit_sources_20261128/ag4p_tag.txt)" 3 $(cat "$TF")
N=$(ls select_scores_*__ag4p.csv 2>/dev/null | wc -l | tr -d ' ')
echo "FIT_AG4P_DONE $(date +%T) select_scores files: $N"
