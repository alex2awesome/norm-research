#!/bin/bash
# laptop, 2026-11-28 night: fits (select_multi.py via run_select_multi_20261118.sh) of the three open-weight tags that finished scoring on sk3 this evening,
# all 35 tasks each: rb6olmo (OLMo 3 7B and OLMo 3.1 32B: instruct single drafts and the Think models under reasoning caps), ag6olmo (OLMo 3 teams and
# their single drafts), ag6g4 (Gemma 4 teams and single drafts, four sizes: E2B, E4B, 12B, 31B). Source lists are the lane's own
# (open_rsn_state/20261126T030858/src_<tag> on sk3, copied to fit_sources_20261128/src_<tag>.txt). rb6g4 is not finished (11 of 35 tasks) and is fitted later.
# usage: fit_olmo_g4teams_20261128.sh [tags, default "rb6olmo ag6olmo ag6g4"]
cd "$(dirname "$0")"
TG=${1:-rb6olmo ag6olmo ag6g4}; STR=""
for t in $TG; do STR="$STR${STR:+;}$t:$(cat fit_sources_20261128/src_$t.txt)"; done
bash run_select_multi_20261118.sh "$STR" 3 $(cat fit_sources_20261128/t30_tasks.txt) cw_community jokes_community mathse_vote_score jokes_removal_v2 wp_award
for t in $TG; do echo "$t select_scores files: $(ls select_scores_*__$t.csv 2>/dev/null | wc -l | tr -d ' ')"; done
echo "FIT_OLMO_G4TEAMS_DONE $(date +%T)"
