#!/bin/bash
# sk2 VARIANT of launch_score.sh, written per the task brief. NOT RUN as part of round
# 0 (no round exists to score yet, and this task must not touch a GPU) -- written and
# left ready for whoever dispatches round 1 to use, on sk2 instead of sk3.
#
# Differences from launch_score.sh:
#   * remote dir is sk2:/lfs/skampere2/0/alexspan/campaigns/peer_verdict/ (NOT the
#     norm-research checkout path sk3 uses -- sk2's shared campaign area);
#   * GEMMA4_PATH is exported so score_gemma_maps.py's GEMMA4 constant (which now reads
#     os.environ.get("GEMMA4_PATH", <sk3 default>)) resolves to sk2's own shared_hf_cache
#     copy instead of sk3's;
#   * CUDA_VISIBLE_DEVICES=2 is pinned directly (no polling GPU claim/release the way
#     gpu_runner.sh does for sk3 -- sk2 GPU 2 is the box explicitly named in the brief,
#     so this script does NOT call gpu_runner.sh / touch sk3's GPU ledger).
#
#   bash launch_score_sk2.sh 1            # round tag peer_verdict_r1
set -eu
R="$1"
TAG="peer_verdict_r${R}"
LOCAL="$(cd "$(dirname "$0")" && pwd)"
REMOTE=/lfs/skampere2/0/alexspan/campaigns/peer_verdict
GEMMA4_PATH_SK2=/lfs/skampere2/0/shared_hf_cache/models--google--gemma-4-31b-it/snapshots/3548789868c5356dbf307c98e6f609007b82b3eb

ssh sk2 "mkdir -p $REMOTE"
rsync -a "$LOCAL/${TAG}_species.json" "$LOCAL/${TAG}_routing_final.json" \
      "$LOCAL/peer_verdict_population.csv" "$LOCAL/score_gemma_maps.py" \
      sk2:"$REMOTE/" 2>/dev/null || \
rsync -a "$LOCAL/${TAG}_species.json" "$LOCAL/peer_verdict_population.csv" \
      "$LOCAL/score_gemma_maps.py" sk2:"$REMOTE/"

ssh sk2 "export HOME=/lfs/skampere2/0/alexspan; cd $REMOTE && \
  export GEMMA4_PATH=$GEMMA4_PATH_SK2; export CUDA_VISIBLE_DEVICES=2; \
  nohup \$HOME/envs/gemma4/bin/python score_gemma_maps.py --jobs $TAG --gpu-mem 0.60 \
    > $REMOTE/${TAG}_runner.log 2>&1 & disown; echo LAUNCHED \$!"
sleep 20
ssh sk2 "tail -5 $REMOTE/${TAG}_runner.log; pgrep -af score_gemma_maps | head -2"
