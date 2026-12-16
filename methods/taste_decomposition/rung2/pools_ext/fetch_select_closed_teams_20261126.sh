#!/bin/bash
# laptop: fetch the closed-weight team scores of lane_closed_teams_v2_20261125.sh (sk3), fit the articulated model on every task with new
# scores, and read out each writer. Generalises fetch_select_sonnet_teams_20261124.sh (tag ag3) to the tags ag4o/ag4h/ag4s/ag4l/ag4t.
# usage: fetch_select_closed_teams_20261126.sh [parallel fits, default 3] [writer:tag:set ...]     set = six | new18
# Safe to run again: rsync copies only new files; a task is refitted only when its bank file is newer than its select file.
cd "$(dirname "$0")"; PAR=${1:-3}; shift 2>/dev/null
WRITERS=${*:-opus55agent:ag4o:six haiku55agent:ag4h:six sonnet55agent:ag4s:new18 gpt6lunaagent:ag4l:six gpt61terraagent:ag4t:six}
RS="ssh -o ControlMaster=auto -o ControlPath=$HOME/.ssh/sockets/scaling_20261124b -o ControlPersist=16h -o ConnectTimeout=25"
R=sk3:/lfs/skampere3/0/alexspan/norm-research/methods/taste_decomposition/rung2/pools_ext
SIX="patent_outcome homepage_curation_storygrouped bbc_mostread so_votes so_accepted mathse_bounty peer_bestpaper peer_curation chandra_humor_v2 cw_wigleaf_curation"
NEW18="journalism_tweets si_v2 chandra_humor_v2 chandra_cw_v2 rr_community peer_verdict peer_revealed compet_editorial code_v3 law_se so_bounty mathse_accepted_verdict aops_curation nc_responded nc_outcome nc_agree nc_cosign press_verdict cw_wigleaf_curation kindle_scout reedsy_contest"
INC=""; for wt in $WRITERS; do R1=${wt#*:}; TAG=${R1%%:*}; INC="$INC --include=bank_scores_*__$TAG.npz --include=dense_scores_*__$TAG.csv"; done
rsync -a -e "$RS" $INC --include='lane_closed_teams_v2.log' --exclude='*' $R/ ./ 2>&1 | grep -v "chdir to home"; [ ${PIPESTATUS[0]} = 0 ] || { echo "rsync failed"; exit 1; }
for wt in $WRITERS; do
  M=${wt%%:*}; R1=${wt#*:}; TAG=${R1%%:*}; SET=${R1##*:}
  SRC="agdraft__$M,agind1__$M,agind2__$M,agind4__$M,agind8__$M,agref2__$M,agref4__$M,agorc2__$M,agorc4__$M,agorc8__$M"   # the order of the sk3 lane
  TASKS=$SIX; [ "$SET" = new18 ] && TASKS=$NEW18
  TODO=""
  for T in $TASKS; do
    B=bank_scores_${T}__$TAG.npz; D=dense_scores_${T}__$TAG.csv; S=select_scores_${T}__$TAG.csv
    if [ -f $B ] && [ -f $D ] && { [ ! -f $S ] || [ $B -nt $S ]; }; then TODO="$TODO $T"; fi
  done
  echo "$(date +%T) $M $TAG: tasks with new scores:${TODO:- none}"
  [ -n "$TODO" ] && bash run_select_multi_20261118.sh "$TAG:$SRC" $PAR $TODO | tail -1
  N=$(for T in $TASKS; do [ -f select_scores_${T}__$TAG.csv ] && echo $T; done | wc -l | tr -d ' ')
  echo "$(date +%T) $M $TAG: fitted $N of $(echo $TASKS | wc -w | tr -d ' ') tasks"
  [ "$N" -gt 0 ] && python3 scaling_readout_all_20261124.py --tags $TAG --team-model $M --min-prompts 14 --teams-only --out scaling_agents_${M}_teams_20261126 \
    --title "Teams of $M: three protocols, 1 to 8 agents, first 16 prompts (tag $TAG, 2026-11-26)" > scaling_readout_${M}_teams.log 2>&1 && tail -2 scaling_readout_${M}_teams.log | cut -c1-200
done
