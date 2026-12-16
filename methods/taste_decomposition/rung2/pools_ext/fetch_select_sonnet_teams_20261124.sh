#!/bin/bash
# laptop: fetch the scores of the Sonnet agent teams (lane_sonnet_teams_20261124.sh on sk3, tag ag3), fit the articulated model, read out.
# usage: fetch_select_sonnet_teams_20261124.sh [parallel fits, default 3]
cd "$(dirname "$0")"; PAR=${1:-3}
RS="ssh -o ProxyCommand=none -o ControlMaster=auto -o ControlPath=$HOME/.ssh/sockets/scaling_20261124b -o ControlPersist=16h -o ConnectTimeout=25"
R=sk3:/lfs/skampere3/0/alexspan/norm-research/methods/taste_decomposition/rung2/pools_ext
rsync -a -e "$RS" --include='bank_scores_*__ag3.npz' --include='dense_scores_*__ag3.csv' --include='lane_sonnet_teams*.log' --include='score_ag3*.log' --exclude='*' $R/ ./ 2>&1 | grep -v "chdir to home"; [ ${PIPESTATUS[0]} = 0 ] || { echo "rsync failed"; exit 1; }
M=sonnet55agent
SRC="agdraft__$M,agind1__$M,agind2__$M,agind4__$M,agind8__$M,agref2__$M,agref4__$M,agorc2__$M,agorc4__$M,agorc8__$M"     # the order of lane_sonnet_teams_20261124.sh
TODO=""
for T in patent_outcome homepage_curation_storygrouped bbc_mostread so_votes hashtagwars_verdict so_accepted mathse_bounty peer_bestpaper peer_curation; do
  B=bank_scores_${T}__ag3.npz; D=dense_scores_${T}__ag3.csv; S=select_scores_${T}__ag3.csv
  if [ -f $B ] && [ -f $D ] && { [ ! -f $S ] || [ $B -nt $S ]; }; then TODO="$TODO $T"; fi
done
echo "$(date +%T) tasks with new scores:${TODO:- none}"
[ -n "$TODO" ] && bash run_select_multi_20261118.sh "ag3:$SRC" $PAR $TODO
echo "$(date +%T) fitted: $(ls select_scores_*__ag3.csv 2>/dev/null | wc -l) of 9 tasks"
python3 scaling_readout_all_20261124.py --tags ag3 --team-model $M --min-prompts 14 --teams-only --out scaling_agents_sonnet_teams_20261124 \
  --title "Teams of Sonnet 5.5 subagents: three protocols, 1 to 8 agents, first 16 prompts of nine tasks (2026-11-24)" > scaling_readout_sonnet_teams.log 2>&1; tail -3 scaling_readout_sonnet_teams.log | cut -c1-200
