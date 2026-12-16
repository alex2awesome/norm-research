#!/bin/bash
# sk3: run several lanes of the pre- vs post-training comparison one after another on ONE card (2026-11-18).
# Each lane is lane_ptx_20261118.sh (generate, then judge and dense-score under one tag); its log is lane_ptx_<tag>.log.
# usage: queue_ptx_20261118.sh <card> "<tag>|<doc models>|<chat models>|<models for chat with examples>" ["<tag>|<doc models>|<chat models>|<models for chat with examples>" ...]   (never card 1 or 2)
# Markers: QUEUE_START <tag>, QUEUE_END <tag> rc=<n>, QUEUE_DONE
C=$1; shift
case "$C" in ""|1|2) echo "usage: queue_ptx_20261118.sh <card> \"<tag>|<doc models>|<chat models>\" ...   (cards 1 and 2 are kept free)"; exit 2;; esac
cd /lfs/skampere3/0/alexspan/norm-research/methods/taste_decomposition/rung2/pools_ext || exit 1
for SPEC in "$@"; do
  IFS='|' read -r TAG DOCM CHATM FSM <<< "$SPEC"
  echo "QUEUE_START $TAG card $C doc: $DOCM | chat: $CHATM | $(date)"
  bash lane_ptx_v3_20261118.sh "$C" "$TAG" "$DOCM" "$CHATM" "$FSM" > lane_ptx_$TAG.log 2>&1
  echo "QUEUE_END $TAG rc=$? $(date)"
done
echo "QUEUE_DONE card $C $(date)"
