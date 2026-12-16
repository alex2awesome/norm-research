#!/bin/bash
# SK3 FALLBACK VARIANT, kept for parity with the jokes_community template (it was on
# the explicit file list this adapter was told to copy). NOT the authoritative scorer
# for this cell: rr_community's own A bank was judged on sk2
# (datasets/va_gemma_banks/score_rr_unified_banks.py, GPU4, 2026-08-22/23) and its dense
# arm also lives on sk2 (see cells.py, fetch_dense.py) -- use launch_score_sk2.sh
# instead unless sk3 capacity is specifically wanted. GPU lane: this is a NEW campaign
# (built 2026-09-22) with no queue/lane assignment yet, unlike jokes_community's
# registered LANE A = GPU 5 -- pass the GPU index explicitly, do not rely on the
# default below.
#
# Sync a round's routing + criteria to sk3 and launch the corpus-wide Gemma-4-31B pass
# under the stacking GPU claim.  Run from the LOCAL campaign dir.
#
#   bash launch_score.sh 1 <gpu_index>    # round tag rr_community_r1
#
# The population is 3,604 rows; ~45 criteria + a 150-text anchor battery is roughly
# 165k prompts per round. Prefix caching carries the shared item prefix across a
# round's criteria. Budget well under an hour on one card.
set -eu
R="$1"
GPU="${2:?pass a GPU index explicitly; no lane is assigned to this cell yet}"
TAG="rr_community_r${R}"
LOCAL="$(cd "$(dirname "$0")" && pwd)"
REMOTE=/lfs/skampere3/0/alexspan/norm-research/methods/taste_decomposition/closure/rr_community

rsync -a "$LOCAL/${TAG}_species.json" "$LOCAL/${TAG}_routing_final.json" \
      "$LOCAL/rr_community_population.csv" "$LOCAL/score_gemma_maps.py" \
      "$LOCAL/gpu_lane_runner.sh" sk3:"$REMOTE/" 2>/dev/null || \
rsync -a "$LOCAL/${TAG}_species.json" "$LOCAL/rr_community_population.csv" \
      "$LOCAL/score_gemma_maps.py" "$LOCAL/gpu_lane_runner.sh" sk3:"$REMOTE/"

ssh sk3 "export HOME=/lfs/skampere3/0/alexspan; cd $REMOTE && chmod +x gpu_lane_runner.sh && \
  setsid nohup ./gpu_lane_runner.sh $TAG \$HOME/norm-research/logs/${TAG}_gemma.log ${GPU} 100000 \
    \$HOME/envs/gemma4/bin/python score_gemma_maps.py --jobs $TAG --gpu-mem 0.60 --max-model-len 8192 \
    > \$HOME/norm-research/logs/${TAG}_runner.log 2>&1 & echo LAUNCHED \$!"
sleep 20
ssh sk3 "export HOME=/lfs/skampere3/0/alexspan; tail -5 \$HOME/norm-research/logs/${TAG}_runner.log; \
  pgrep -af score_gemma_maps | head -2"
