#!/bin/bash
# box: run one closed-model lane of the chat-with-examples condition again and again until it finishes (2026-11-18).
# The Codex endpoint rejects bursts of calls ("exceeded retry limit"), which fs_closed_lane.sh reports like a quota stop; the lane is
# resumable, so it is simply started again after a pause. One worker. The inner lane's lines go to <log>.inner; only the outcome is
# written to stdout: LANE_DONE <spec> | LANE_QUOTA <spec> gave up after <n> tries.
# usage: fs_lane_retry.sh <tries> <pause seconds> <backend> <family>=<model> ...
N=$1; PAUSE=$2; shift 2; cd "$(dirname "$0")" || exit 1
for i in $(seq $N); do
  CLOSED_WORKERS=1 bash fs_closed_lane.sh "$@" >> fs_lane_retry_inner_$3.log 2>&1 && { echo "LANE_DONE $* (try $i) $(date '+%F %T')"; exit 0; }
  sleep $PAUSE
done
echo "LANE_QUOTA $* gave up after $N tries $(date '+%F %T')"; exit 75
