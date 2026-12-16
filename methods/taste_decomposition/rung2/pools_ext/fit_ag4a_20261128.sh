#!/bin/bash
# laptop, 2026-11-28: fit (select_multi.py) of the GPT-6.2 Astra team scores, tag ag4a, fetched from sk3 after lane_closed_teams_v6_20261128.sh finished
# its parts "six" and "new16" for Astra (29 tasks; HashtagWars is not run for team writers; the five first-wave tasks have no Astra texts yet).
# Same task list as Sol (fit_sources_20261128/ag4p_tasks_29.txt).
# usage: fit_ag4a_20261128.sh [tasks file, default fit_sources_20261128/ag4p_tasks_29.txt]
cd "$(dirname "$0")"
TF=${1:-fit_sources_20261128/ag4p_tasks_29.txt}
bash run_select_multi_20261118.sh "$(cat fit_sources_20261128/ag4a_tag.txt)" 3 $(cat "$TF")
N=$(ls select_scores_*__ag4a.csv 2>/dev/null | wc -l | tr -d ' ')
echo "FIT_AG4A_DONE $(date +%T) select_scores files: $N"
