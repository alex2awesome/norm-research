#!/bin/bash
# Sync a round's routing + criteria to sk3 and launch the corpus-wide Gemma-4-31B pass
# under the polling GPU claim (gpu_runner.sh).  Run from the LOCAL campaign dir.
#
#   bash launch_score.sh 1            # round tag peer_verdict_r1
#
# NOT run as part of round 0 (no round exists to score yet); written and left ready for
# round 1's dispatch, per the task brief. The population is 6,030 rows; 25 criteria + a
# 150-text anchor battery is ~155k prompts. Prefix caching carries the shared item
# prefix across a round's criteria. Budget well under an hour on one B200/H200.
set -eu
R="$1"
TAG="peer_verdict_r${R}"
LOCAL="$(cd "$(dirname "$0")" && pwd)"
REMOTE=/lfs/skampere3/0/alexspan/norm-research/methods/taste_decomposition/closure/peer_verdict

rsync -a "$LOCAL/${TAG}_species.json" "$LOCAL/${TAG}_routing_final.json" \
      "$LOCAL/peer_verdict_population.csv" "$LOCAL/score_gemma_maps.py" \
      "$LOCAL/gpu_runner.sh" sk3:"$REMOTE/" 2>/dev/null || \
rsync -a "$LOCAL/${TAG}_species.json" "$LOCAL/peer_verdict_population.csv" \
      "$LOCAL/score_gemma_maps.py" "$LOCAL/gpu_runner.sh" sk3:"$REMOTE/"

ssh sk3 "export HOME=/lfs/skampere3/0/alexspan; cd $REMOTE && chmod +x gpu_runner.sh && \
  setsid nohup ./gpu_runner.sh $TAG \$HOME/norm-research/logs/${TAG}_gemma.log \
    \$HOME/envs/gemma4/bin/python score_gemma_maps.py --jobs $TAG --gpu-mem 0.60 \
    > \$HOME/norm-research/logs/${TAG}_runner.log 2>&1 & echo LAUNCHED \$!"
sleep 20
ssh sk3 "export HOME=/lfs/skampere3/0/alexspan; tail -5 \$HOME/norm-research/logs/${TAG}_runner.log; \
  pgrep -af score_gemma_maps | head -2"
