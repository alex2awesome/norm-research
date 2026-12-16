#!/bin/bash
# laptop: copy one writer's agent-team candidates (candidates_*_ag*__<writer>.csv, agents_trace_*_<writer>.jsonl) to sk3 and then touch
# teams_ready_<writer>__<set>.flag there, which starts that writer in lane_closed_teams_v3_20261126.sh. rsync copies only changed files.
# usage: ship_team_texts_20261126.sh <writer> <set>       e.g. ship_team_texts_20261126.sh opus55agent new16
cd "$(dirname "$0")"; M=$1; SET=$2
[ -n "$M" ] && [ -n "$SET" ] || { echo "usage: ship_team_texts_20261126.sh <writer> <set>"; exit 2; }
RS="ssh -o ControlMaster=auto -o ControlPath=$HOME/.ssh/sockets/scaling_20261124b -o ControlPersist=16h -o ConnectTimeout=25"
R=/lfs/skampere3/0/alexspan/norm-research/methods/taste_decomposition/rung2/pools_ext
N=$(ls candidates_*_ag*__$M.csv 2>/dev/null | wc -l | tr -d ' '); echo "$(date +%T) $M: $N candidate files"
[ "$N" -gt 0 ] || { echo "no candidate files for $M"; exit 1; }
rsync -a -e "$RS" --include="candidates_*_ag*__$M.csv" --include="agents_trace_*_$M.jsonl" --exclude='*' ./ sk3:$R/ 2>&1 | grep -v "chdir to home"
[ ${PIPESTATUS[0]} = 0 ] || { echo "rsync failed"; exit 1; }
$RS sk3 "touch $R/teams_ready_${M}__$SET.flag && ls $R/candidates_*_ag*__$M.csv | wc -l" 2>&1 | grep -v "chdir to home"
echo "$(date +%T) $M $SET shipped; flag teams_ready_${M}__$SET.flag touched"
