#!/bin/bash
# sk3, 2026-11-20. Training-cause experiment (G4), step 1: drafts of Tulu 3 8B after supervised tuning (plain chat, six per prompt, prompts 1 to 150
# of so, mathse_bounty, bbc = 2,700 drafts), then judge and full-model scores under tag tr1 for so_accepted, mathse_bounty, bbc_mostread.
# Memory x time: drafts about 45 GB for about 15 minutes; judge 84.5 GB and full model 40 GB, about 1 to 1.5 card-hours in all.
# Only cards with NO compute process; never cards 1 or 2. Markers: TRAIN_DRAFTS_OK|FAILED, LANE_TAG_DONE|FAILED tr1, LANE_TRAIN_DRAFTS_DONE
export HOME=/lfs/skampere3/0/alexspan HF_HOME=/lfs/skampere3/0/shared_hf_cache HF_MODULES_CACHE=/lfs/skampere3/0/alexspan/.hf_modules XDG_CACHE_HOME=/lfs/skampere3/0/alexspan/.cache
export VLLM_CACHE_ROOT=$HOME/.cache/vllm TRITON_CACHE_DIR=$HOME/.cache/triton HF_HUB_OFFLINE=1
export NR_REPO=/lfs/skampere3/0/alexspan/norm-research HF_SHARED=/lfs/skampere3/0/shared_hf_cache CUDA_DEVICE_ORDER=PCI_BUS_ID
P=$NR_REPO/methods/taste_decomposition/rung2/pools_ext; cd $P || exit 1
PY=/lfs/skampere3/0/alexspan/envs/gemma4/bin/python; PYD=/lfs/skampere3/0/alexspan/envs/ai_usage/bin/python
TAG=${TAG:-tr1}; NAME=${NAME:-tr}; SRC=tulu8b_sft__$NAME; TASKS="so_accepted mathse_bounty bbc_mostread"; LORA=${LORA:-}; POOLS=${POOLS:-0:150}
empty() {
  U=$(timeout 25 nvidia-smi --query-gpu=uuid --format=csv,noheader -i $1 2>/dev/null); [ -n "$U" ] || return 1
  timeout 25 nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | grep -q "$U" && return 1
  F=$(timeout 25 nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits -i $1 | awk -F, '{print $2-$1}'); [ "${F:-0}" -ge $2 ]; }
card() { for i in $(seq 720); do for c in 4 6 3 0 5 7; do f=/tmp/alexspan_claim_$c; if [ -f $f ] && [ $(( $(date +%s) - $(stat -c %Y $f) )) -lt 150 ]; then continue; fi
           if empty $c $1; then touch $f; echo $c; return 0; fi; done; sleep 60; done; return 1; }
mkdir -p train; L=train/gen_$SRC.log
for t in 1 2 3; do C=$(card 60000) || break; echo "$(date +%H:%M:%S) drafts $SRC card $C try $t"
  CUDA_VISIBLE_DEVICES=$C GPU_MEM_UTIL=.24 timeout 2h $PY generate_train_drafts_20261120.py --family tulu8b_sft --name $NAME --pools $POOLS ${LORA:+--lora $LORA} >> $L 2>&1
  tail -n 40 $L | grep -q -E "TRAIN_DRAFTS_DONE|nothing to do" && break; sleep 120; done
tail -n 40 $L | grep -q -E "TRAIN_DRAFTS_DONE|nothing to do" && echo TRAIN_DRAFTS_OK || { echo TRAIN_DRAFTS_FAILED; echo LANE_TRAIN_DRAFTS_DONE; exit 1; }
export HF_HUB_CACHE=/lfs/skampere3/0/shared_hf_cache GEMMA4_PATH=/lfs/skampere3/0/shared_hf_cache/models--google--gemma-4-31b-it
for T in $TASKS; do
  [ -f bank_scores_${T}__$TAG.npz ] && continue
  for t in 1 2 3 4; do C=$(card 84500) || break; echo "=== $(date) bank $T $TAG try $t card $C" >> score_$TAG.log
    CUDA_VISIBLE_DEVICES=$C $PY score_bank_ext.py --task $T --sources $SRC --tag $TAG --util .45 >> score_$TAG.log 2>&1 && break; sleep 90; done
done
for T in $TASKS; do
  [ -f dense_scores_${T}__$TAG.csv ] && continue
  for t in 1 2 3 4; do C=$(card 40000) || break; echo "=== $(date) dense $T $TAG try $t card $C" >> score_$TAG.log
    CUDA_VISIBLE_DEVICES=$C $PYD dense_score_ext.py --task $T --sources $SRC --tag $TAG >> score_$TAG.log 2>&1 && break; sleep 90; done
done
BAD=""; for T in $TASKS; do [ -f bank_scores_${T}__$TAG.npz ] && [ -f dense_scores_${T}__$TAG.csv ] || BAD="$BAD $T"; done
[ -z "$BAD" ] && echo "LANE_TAG_DONE $TAG $(date)" || echo "LANE_TAG_FAILED $TAG:$BAD (see score_$TAG.log)"
echo LANE_TRAIN_DRAFTS_DONE
