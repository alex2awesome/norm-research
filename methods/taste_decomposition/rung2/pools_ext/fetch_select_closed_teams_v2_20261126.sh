#!/bin/bash
# laptop: fetch the closed-weight team scores of lane_closed_teams_v2_20261125.sh (sk3), fit the articulated model on every task with new
# scores, and read out each writer. Generalises fetch_select_sonnet_teams_20261124.sh (tag ag3) to the tags ag4o/ag4h/ag4s/ag4l/ag4t.
# v2 (2026-11-26): sets six | new16 | new18 | first5 | all (= six + new16 + first5; a task without both score files is skipped) (lane_closed_teams_v3_20261126.sh); MINP env (default 8) = --min-prompts; tasks of every set a writer has are read out together.
# usage: fetch_select_closed_teams_v2_20261126.sh [parallel fits, default 3] [writer:tag:set ...]
# Safe to run again: rsync copies only new files; a task is refitted only when its bank file is newer than its select file.
cd "$(dirname "$0")"; PAR=${1:-3}; shift 2>/dev/null
WRITERS=${*:-opus55agent:ag4o:all haiku55agent:ag4h:all sonnet55agent:ag4s:new18first5 gpt6lunaagent:ag4l:all gpt61terraagent:ag4t:all gpt62solagent:ag4p:all gpt62astraagent:ag4a:all}; MINP=${MINP:-8}
RS="ssh -o ControlMaster=auto -o ControlPath=$HOME/.ssh/sockets/scaling_20261124b -o ControlPersist=16h -o ConnectTimeout=25"
R=sk3:/lfs/skampere3/0/alexspan/norm-research/methods/taste_decomposition/rung2/pools_ext
SIX="patent_outcome homepage_curation_storygrouped bbc_mostread so_votes so_accepted mathse_bounty peer_bestpaper peer_curation chandra_humor_v2 cw_wigleaf_curation"
NEW18="journalism_tweets si_v2 chandra_humor_v2 chandra_cw_v2 rr_community peer_verdict peer_revealed compet_editorial code_v3 law_se so_bounty mathse_accepted_verdict aops_curation nc_responded nc_outcome nc_agree nc_cosign press_verdict cw_wigleaf_curation kindle_scout reedsy_contest"
FIRST5="cw_community jokes_community mathse_vote_score jokes_removal_v2 wp_award"
NEW16=""; for t in $NEW18; do [ "$t" = chandra_humor_v2 ] || [ "$t" = cw_wigleaf_curation ] || NEW16="$NEW16 $t"; done
INC=""; for wt in $WRITERS; do R1=${wt#*:}; TAG=${R1%%:*}; INC="$INC --include=bank_scores_*__$TAG.npz --include=dense_scores_*__$TAG.csv"; done
rsync -a -e "$RS" $INC --include='lane_closed_teams_v2.log' --include='lane_closed_teams_v4.log' --include='lane_closed_teams_v5.log' --exclude='*' $R/ ./ 2>&1 | grep -v "chdir to home"; [ ${PIPESTATUS[0]} = 0 ] || { echo "rsync failed"; exit 1; }
for wt in $WRITERS; do
  M=${wt%%:*}; R1=${wt#*:}; TAG=${R1%%:*}; SET=${R1##*:}
  SRC="agdraft__$M,agind1__$M,agind2__$M,agind4__$M,agind8__$M,agref2__$M,agref4__$M,agorc2__$M,agorc4__$M,agorc8__$M"   # the order of the sk3 lane
  case $SET in six) TASKS=$SIX;; new18) TASKS=$NEW18;; new16) TASKS=$NEW16;; first5) TASKS=$FIRST5;; new18first5) TASKS="$NEW18 $FIRST5";; all) TASKS="$SIX $NEW16 $FIRST5";; esac
  TODO=""
  for T in $TASKS; do
    B=bank_scores_${T}__$TAG.npz; D=dense_scores_${T}__$TAG.csv; S=select_scores_${T}__$TAG.csv
    if [ -f $B ] && [ -f $D ] && { [ ! -f $S ] || [ $B -nt $S ]; }; then TODO="$TODO $T"; fi
  done
  echo "$(date +%T) $M $TAG: tasks with new scores:${TODO:- none}"
  [ -n "$TODO" ] && bash run_select_multi_20261118.sh "$TAG:$SRC" $PAR $TODO | tail -1
  N=$(for T in $TASKS; do [ -f select_scores_${T}__$TAG.csv ] && echo $T; done | wc -l | tr -d ' ')
  echo "$(date +%T) $M $TAG: fitted $N of $(echo $TASKS | wc -w | tr -d ' ') tasks"
  [ "$N" -gt 0 ] && python3 scaling_readout_all_20261124.py --tags $TAG --team-model $M --min-prompts $MINP --with-first5 --teams-only --out scaling_agents_${M}_teams_20261126 \
    --title "Teams of $M: three protocols, 1 to 8 agents, up to 16 prompts per set (tag $TAG, set $SET, 2026-11-26)" > scaling_readout_${M}_teams.log 2>&1 && tail -2 scaling_readout_${M}_teams.log | cut -c1-200
done
