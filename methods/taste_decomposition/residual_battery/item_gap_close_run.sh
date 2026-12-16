#!/usr/bin/env bash
# Close-the-gap test driver (2026-09-24 evening). Scores the four tasks whose synthesis exists,
# waits for stage 2 (per-item + synthesis on N&C responded and HashtagWars), scores those two,
# then runs the CPU readout for all six. New file; nothing running reads it yet.
#   usage: GPU=2 item_gap_close_run.sh
set -u
export HOME=/lfs/skampere3/0/alexspan
NR=$HOME/norm-research
export NR_REPO=$NR PATH=$HOME/.npm-global/bin:$PATH
export HF_HUB_OFFLINE=1 HF_HOME=/lfs/skampere3/0/shared_hf_cache
export VLLM_CACHE_ROOT=$HOME/.cache/vllm TRITON_CACHE_DIR=$HOME/.cache/triton XDG_CACHE_HOME=$HOME/.cache
export VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=8
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-2}
RB=$NR/methods/taste_decomposition/residual_battery
O=$NR/outputs/item_gaps
PY=$HOME/envs/ai_usage/bin/python
GPY=$HOME/envs/gemma4/bin/python
cd $NR || exit 1
log () { echo "[$(date '+%F %T')] $*"; }
READY="cw_community jokes_community peer_revealed peer_verdict"
LATER="nc_responded hashtagwars_verdict"
cellargs () { for c in $*; do printf -- "--cell %s " $c; done; }

log "score: $READY"
$GPY $RB/item_gap_close.py --phase score --backend codex $(cellargs $READY) >> $O/close_score.log 2>&1; log "rc=$?"

log "waiting for stage 2 (queue2.log)"
while ! grep -q "QUEUE2 DONE\|quota hit" $O/queue2.log 2>/dev/null; do sleep 120; done
log "score: $LATER"
$GPY $RB/item_gap_close.py --phase score --backend codex $(cellargs $LATER) >> $O/close_score.log 2>&1; log "rc=$?"

log "readout"
$PY $RB/item_gap_close.py --phase readout --backend codex $(cellargs $READY $LATER) >> $O/close_readout.log 2>&1; log "rc=$?"
log "CLOSE DONE"
