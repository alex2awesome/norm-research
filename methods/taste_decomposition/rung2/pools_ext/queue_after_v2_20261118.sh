#!/bin/bash
# sk3: start a queue of lanes on a card once an earlier lane on that card has finished (2026-11-18).
# usage: queue_after_20261118.sh <log file> <marker text> <card> "<tag>|<doc models>|<chat models>" ...     (gives up after 36 h; v2: runs the v2 lane)
LOG=$1; MARK=$2; C=$3; shift 3
cd /lfs/skampere3/0/alexspan/norm-research/methods/taste_decomposition/rung2/pools_ext || exit 1
for i in $(seq 2160); do grep -q "$MARK" "$LOG" 2>/dev/null && break; sleep 60; done
grep -q "$MARK" "$LOG" 2>/dev/null || { echo "QUEUE_AFTER_TIMEOUT waiting for '$MARK' in $LOG $(date)"; exit 1; }
echo "QUEUE_AFTER_GO '$MARK' seen $(date)"
exec bash queue_ptx_v2_20261118.sh "$C" "$@"
