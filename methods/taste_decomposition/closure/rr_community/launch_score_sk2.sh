#!/bin/bash
# AUTHORITATIVE round-1+ scorer launcher for the rr_community closure campaign.
#
# NEW FILE (task instruction, 2026-09-22): written and left UNRUN by the round-0 adapter
# build. rr_community's own A bank was judged on sk2
# (datasets/va_gemma_banks/score_rr_unified_banks.py, GPU4, 2026-08-22/23) and its dense
# arm was also trained on sk2 (see cells.py / fetch_dense.py) -- this campaign's mined
# criteria are scored on the SAME box and the SAME Gemma-4-31B snapshot, unlike
# jokes_community/launch_score.sh which targets sk3.
#
# REMOTE LAYOUT, as specified: this rsyncs to a standalone campaigns directory,
# /lfs/skampere2/0/alexspan/campaigns/rr_community/ -- NOT the norm-research repo clone
# path fetch_dense.py reads from (/lfs/skampere2/0/alexspan/norm-research/...). Only the
# files this scorer needs (routing + criteria + population + the scorer script itself +
# the GPU runner) are synced there; the dense preds and the A-bank shards are NOT synced
# by this script (round 1's scorer only needs the population csv and the round's mined
# criteria).
#
#   bash launch_score_sk2.sh 1            # round tag rr_community_r1
#
# The population is 3,604 rows; ~45 criteria + a 150-text anchor battery is roughly
# 165k prompts per round -- far smaller than jokes_community's 400k, so budget well
# under an hour on one card, even before accounting for sk2's typically emptier cards.
set -eu
R="$1"
GPU="${2:-4}"        # CUDA_VISIBLE_DEVICES=4 (task instruction; verify via nvidia-smi
                      # on sk2 before relying on this default -- no lane is registered)
TAG="rr_community_r${R}"
LOCAL="$(cd "$(dirname "$0")" && pwd)"
REMOTE=/lfs/skampere2/0/alexspan/campaigns/rr_community
GEMMA4_PATH=/lfs/skampere2/0/shared_hf_cache/models--google--gemma-4-31b-it/snapshots/3548789868c5356dbf307c98e6f609007b82b3eb

ssh sk2 "mkdir -p $REMOTE"

rsync -a "$LOCAL/${TAG}_species.json" "$LOCAL/${TAG}_routing_final.json" \
      "$LOCAL/rr_community_population.csv" "$LOCAL/score_gemma_maps.py" \
      "$LOCAL/gpu_lane_runner.sh" sk2:"$REMOTE/" 2>/dev/null || \
rsync -a "$LOCAL/${TAG}_species.json" "$LOCAL/rr_community_population.csv" \
      "$LOCAL/score_gemma_maps.py" "$LOCAL/gpu_lane_runner.sh" sk2:"$REMOTE/"

ssh sk2 "export HOME=/lfs/skampere2/0/alexspan; cd $REMOTE && chmod +x gpu_lane_runner.sh && \
  setsid nohup env GEMMA4_PATH=$GEMMA4_PATH ./gpu_lane_runner.sh $TAG \$HOME/norm-research/logs/${TAG}_gemma.log ${GPU} 100000 \
    \$HOME/envs/gemma4/bin/python score_gemma_maps.py --jobs $TAG --gpu-mem 0.60 --max-model-len 8192 \
    > \$HOME/norm-research/logs/${TAG}_runner.log 2>&1 & echo LAUNCHED \$!"
sleep 20
ssh sk2 "export HOME=/lfs/skampere2/0/alexspan; tail -5 \$HOME/norm-research/logs/${TAG}_runner.log; \
  pgrep -af score_gemma_maps | head -2"
