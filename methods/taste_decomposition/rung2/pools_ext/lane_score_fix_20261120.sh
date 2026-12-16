#!/bin/bash
# sk3, 2026-11-20. Scoring that the teach lane and the training-draft lane could not finish: so_accepted and so_votes read their base judge
# scores from so_accepted_baseonly under the SAME tag (base_from), and neither lane scored it. Here, per tag: judge so_accepted_baseonly
# first, then the remaining banks, then the full model for every task without one.
#   tc1 (teach, source llama70b__tc): so_accepted_baseonly, so_accepted, so_votes, mathse_bounty, reedsy_contest     (starts now; the teach lane was stopped)
#   tr1 (training cause, source tulu8b_sft__tr): so_accepted_baseonly, so_accepted     (starts after the training-draft lane prints LANE_TAG_DONE|FAILED tr1)
# Memory x time: judge 84.5 GB (util .45), about 5 to 8 minutes per task and tag; full model 40 GB, about 2 minutes; about 1 card-hour in all.
# Only cards with NO compute process; never cards 1 or 2. Markers: FIX_TAG_DONE|FIX_TAG_FAILED <tag>, LANE_SCORE_FIX_DONE
export HOME=/lfs/skampere3/0/alexspan HF_HOME=/lfs/skampere3/0/shared_hf_cache HF_MODULES_CACHE=/lfs/skampere3/0/alexspan/.hf_modules XDG_CACHE_HOME=/lfs/skampere3/0/alexspan/.cache
export VLLM_CACHE_ROOT=$HOME/.cache/vllm TRITON_CACHE_DIR=$HOME/.cache/triton HF_HUB_OFFLINE=1
export NR_REPO=/lfs/skampere3/0/alexspan/norm-research HF_SHARED=/lfs/skampere3/0/shared_hf_cache CUDA_DEVICE_ORDER=PCI_BUS_ID
export HF_HUB_CACHE=/lfs/skampere3/0/shared_hf_cache GEMMA4_PATH=/lfs/skampere3/0/shared_hf_cache/models--google--gemma-4-31b-it
P=$NR_REPO/methods/taste_decomposition/rung2/pools_ext; cd $P || exit 1
PY=/lfs/skampere3/0/alexspan/envs/gemma4/bin/python; PYD=/lfs/skampere3/0/alexspan/envs/ai_usage/bin/python
empty() {
  U=$(timeout 25 nvidia-smi --query-gpu=uuid --format=csv,noheader -i $1 2>/dev/null); [ -n "$U" ] || return 1
  timeout 25 nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | grep -q "$U" && return 1
  F=$(timeout 25 nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits -i $1 | awk -F, '{print $2-$1}'); [ "${F:-0}" -ge $2 ]; }
card() { for i in $(seq 720); do for c in 4 6 3 0 5 7; do f=/tmp/alexspan_claim_$c; if [ -f $f ] && [ $(( $(date +%s) - $(stat -c %Y $f) )) -lt 150 ]; then continue; fi
           if empty $c $1; then touch $f; echo $c; return 0; fi; done; sleep 60; done; return 1; }
score() {  # $1 tag, $2 source, $3 bank tasks (in order), $4 dense tasks
  TAG=$1; SRC=$2
  for T in $3; do
    [ -f bank_scores_${T}__$TAG.npz ] && continue
    for t in 1 2 3 4; do C=$(card 84500) || break; echo "=== $(date) fix bank $T $TAG try $t card $C" >> score_$TAG.log; echo "$(date +%H:%M:%S) bank $T $TAG card $C try $t"
      CUDA_VISIBLE_DEVICES=$C $PY score_bank_ext.py --task $T --sources $SRC --tag $TAG --util .45 >> score_$TAG.log 2>&1 && break; sleep 90; done
  done
  for T in $4; do
    [ -f dense_scores_${T}__$TAG.csv ] && continue
    for t in 1 2 3 4; do C=$(card 40000) || break; echo "=== $(date) fix dense $T $TAG try $t card $C" >> score_$TAG.log; echo "$(date +%H:%M:%S) dense $T $TAG card $C try $t"
      CUDA_VISIBLE_DEVICES=$C $PYD dense_score_ext.py --task $T --sources $SRC --tag $TAG >> score_$TAG.log 2>&1 && break; sleep 90; done
  done
  BAD=""; for T in $4; do [ -f bank_scores_${T}__$TAG.npz ] && [ -f dense_scores_${T}__$TAG.csv ] || BAD="$BAD $T"; done
  [ -z "$BAD" ] && echo "FIX_TAG_DONE $TAG $(date)" || echo "FIX_TAG_FAILED $TAG:$BAD $(date)"
}
score tc1 llama70b__tc "so_accepted_baseonly so_accepted so_votes mathse_bounty reedsy_contest" "so_accepted so_votes mathse_bounty reedsy_contest"
for i in $(seq 480); do grep -q -E "LANE_TAG_(DONE|FAILED) tr1" lane_train_drafts_20261120.log 2>/dev/null && break; sleep 60; done
score tr1 tulu8b_sft__tr "so_accepted_baseonly so_accepted" "so_accepted mathse_bounty bbc_mostread"
echo "LANE_SCORE_FIX_DONE $(date)"
