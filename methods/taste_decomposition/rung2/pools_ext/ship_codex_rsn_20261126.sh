#!/bin/bash
# laptop: once a Codex reasoning ladder (chain_codex_reasoning_v2_20261126.sh) has collected, copy its candidate and think-trace files to sk3 and
# touch codex_rsn_ready_<key>.flag there, which starts it in lane_codex_rsn_score_20261126.sh. A ladder counts as collected when its driver.log
# has a DRIVER_DONE after the 15:59 start, or the chain log has REASONING_V2_DONE (after a budget stop the chain runs --collect itself).
# Each ladder ships as soon as it is collected (Astra may finish first).
# usage: ship_codex_rsn_20261126.sh            Markers (ship_codex_rsn.log): SHIPPED <key> <n files> | SHIP_FAILED <key> | SHIP_CODEX_RSN_DONE
cd "$(dirname "$0")"
RS="ssh -o ControlMaster=auto -o ControlPath=$HOME/.ssh/sockets/scaling_20261124b -o ControlPersist=16h -o ConnectTimeout=25"
R=/lfs/skampere3/0/alexspan/norm-research/methods/taste_decomposition/rung2/pools_ext
LOG=ship_codex_rsn.log
done_run() { awk '/DRIVER_DONE/ && ($1" "$2) >= "2026-11-26 15:59:59" {f=1} END{exit !f}' $1/driver.log 2>/dev/null || grep -q REASONING_V2_DONE chain_codex_reasoning_v2.log 2>/dev/null; }
ship() {   # <key>
  local K=$1 N try
  N=$(ls candidates_*_cx*__$K.csv 2>/dev/null | wc -l | tr -d ' ')
  for try in 1 2 3; do
    if rsync -a -e "$RS" --include="candidates_*_cx*__$K.csv" --include="think_trace_*_cx*__$K.csv" --exclude='*' ./ sk3:$R/ 2>/dev/null \
       && $RS sk3 "touch $R/codex_rsn_ready_$K.flag && echo FLAG_OK" 2>/dev/null | grep -q FLAG_OK; then
      echo "$(date '+%F %T') SHIPPED $K $N candidate files" >> $LOG; return 0
    fi
    sleep 120
  done
  echo "$(date '+%F %T') SHIP_FAILED $K" >> $LOG; return 1
}
LEFT="gpt62solrsn:gpt62sol_reasoning_20261126 gpt62astrarsn:gpt62astra_reasoning_20261126"
while [ -n "$LEFT" ]; do
  for spec in $LEFT; do
    K=${spec%%:*}; RUN=${spec#*:}
    done_run $RUN || continue
    sleep 30; ship $K
    LEFT=$(echo " $LEFT " | sed "s| $spec | |; s|^ *||; s| *$||")
  done
  [ -n "$LEFT" ] && sleep 300
done
echo "$(date '+%F %T') SHIP_CODEX_RSN_DONE" >> $LOG
