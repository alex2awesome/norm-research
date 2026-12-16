#!/usr/bin/env bash
# Feature test (2026-09-25): the Claude-read properties as (a) new bank criteria ('genuine' arm) and (b) judge-scored
# spurious channels ('spurious_judge' arm), scored by the judge of record on every E item of 14 tasks; then the
# close-the-gap readout (VA and VAT per arm, unseen items only) and the nuisance readout (within-strata and
# residualized gap with regex + structural + judge-scored channels).   usage: GPU=2 item_gap_features_run.sh
set -u
export HOME=/lfs/skampere3/0/alexspan
NR=$HOME/norm-research
export NR_REPO=$NR ITEM_GAPS_OUT=item_gaps_v2 HF_HUB_OFFLINE=1 HF_HOME=/lfs/skampere3/0/shared_hf_cache
export VLLM_CACHE_ROOT=$HOME/.cache/vllm TRITON_CACHE_DIR=$HOME/.cache/triton XDG_CACHE_HOME=$HOME/.cache
export VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=8 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-2}
RB=$NR/methods/taste_decomposition/residual_battery
O=$NR/outputs/item_gaps_v2
PY=$HOME/envs/ai_usage/bin/python
GPY=$HOME/envs/gemma4/bin/python
cd $NR || exit 1
log () { echo "[$(date '+%F %T')] $*"; }
CELLS="cw_community jokes_community mathse_vote_score mathse_accepted_verdict peer_verdict peer_revealed press_verdict nc_outcome nc_responded aops_curation bbc_mostread hashtagwars_verdict code_v3 homepage_curation_storygrouped"
CA=""; for c in $CELLS; do CA="$CA --cell $c"; done
log "score (judge) $CELLS"
$GPY $RB/item_gap_close.py --phase score --backend codex --tag feat1 --features-json $RB/item_gap_features_v1.json $CA >> $O/features_score.log 2>&1; log "rc=$?"
log "readout"
$PY $RB/item_gap_close.py --phase readout --backend codex --tag feat1 --features-json $RB/item_gap_features_v1.json $CA >> $O/features_readout.log 2>&1; log "rc=$?"
log "nuisance readout (regex + structural + judge-scored spurious channels)"
$PY $RB/item_gap_nuisance.py --judge-npz feat1 $CA >> $O/features_nuisance.log 2>&1; log "rc=$?"
log "FEATURES DONE"
