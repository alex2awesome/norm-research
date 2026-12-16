#!/bin/bash
# sk3, 2026-11-20. Training-cause experiment (G4), step 4: evaluation drafts and their scores.
# Waits for LANE_DPO_DONE (lane_train_dpo_20261120.log). For every finished adapter train/adapters/<label>_s<seed>: Tulu 3 8B (supervised)
# with the adapter writes 6 drafts per prompt on the HELD-OUT prompts 1 to 50 of so, mathse_bounty, bbc (900 drafts; family
# tulu8b_sft__tr_<label>_s<seed>; plain chat, as the training drafts). The adapter-free drafts of the same prompts are in tag tr1.
# Then judge and full-model scores of all adapters' drafts under tag tr2 (so_accepted_baseonly first: so_accepted reads its base scores from it).
# Memory x time: drafts about 45 GB, about 3 minutes per adapter (engine start included) = about .5 card-hours; judge 84.5 GB about 10 to 15
# minutes per task; full model 40 GB a few minutes per task; about 1.5 card-hours in all.
# Only cards with NO compute process; never cards 1 or 2. Markers: EVAL_DRAFTS_OK|FAILED <name>, LANE_TAG_DONE|FAILED tr2, LANE_TRAIN_EVAL_DONE
export HOME=/lfs/skampere3/0/alexspan HF_HOME=/lfs/skampere3/0/shared_hf_cache HF_MODULES_CACHE=/lfs/skampere3/0/alexspan/.hf_modules XDG_CACHE_HOME=/lfs/skampere3/0/alexspan/.cache
export VLLM_CACHE_ROOT=$HOME/.cache/vllm TRITON_CACHE_DIR=$HOME/.cache/triton HF_HUB_OFFLINE=1
export NR_REPO=/lfs/skampere3/0/alexspan/norm-research HF_SHARED=/lfs/skampere3/0/shared_hf_cache CUDA_DEVICE_ORDER=PCI_BUS_ID
P=$NR_REPO/methods/taste_decomposition/rung2/pools_ext; cd $P || exit 1
PY=/lfs/skampere3/0/alexspan/envs/gemma4/bin/python; PYD=/lfs/skampere3/0/alexspan/envs/ai_usage/bin/python; TAG=tr2
empty() {
  U=$(timeout 25 nvidia-smi --query-gpu=uuid --format=csv,noheader -i $1 2>/dev/null); [ -n "$U" ] || return 1
  timeout 25 nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | grep -q "$U" && return 1
  F=$(timeout 25 nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits -i $1 | awk -F, '{print $2-$1}'); [ "${F:-0}" -ge $2 ]; }
card() { for i in $(seq 720); do for c in 4 6 3 0 5 7; do f=/tmp/alexspan_claim_$c; if [ -f $f ] && [ $(( $(date +%s) - $(stat -c %Y $f) )) -lt 150 ]; then continue; fi
           if empty $c $1; then touch $f; echo $c; return 0; fi; done; sleep 60; done; return 1; }
for i in $(seq 720); do grep -q LANE_DPO_DONE lane_train_dpo_20261120.log 2>/dev/null && break; sleep 60; done
SRCS=""
for lab in crit full random; do for s in 1 2 3; do A=train/adapters/${lab}_s$s; NAME=tr_${lab}_s$s
  [ -f $A.json ] && [ -f $A/adapter_config.json ] || { echo "EVAL_SKIP $NAME no adapter"; continue; }
  L=train/gen_tulu8b_sft__$NAME.log
  for t in 1 2 3; do C=$(card 60000) || break; echo "$(date +%H:%M:%S) drafts $NAME card $C try $t"
    CUDA_VISIBLE_DEVICES=$C GPU_MEM_UTIL=.24 timeout 1h $PY generate_train_drafts_20261120.py --family tulu8b_sft --name $NAME --pools 0:50 --lora $P/$A >> $L 2>&1
    tail -n 40 $L | grep -q -E "TRAIN_DRAFTS_DONE|nothing to do" && break; sleep 120; done
  if tail -n 40 $L | grep -q -E "TRAIN_DRAFTS_DONE|nothing to do"; then echo "EVAL_DRAFTS_OK $NAME"; SRCS="$SRCS,tulu8b_sft__$NAME"; else echo "EVAL_DRAFTS_FAILED $NAME"; fi
done; done
SRCS=${SRCS#,}; [ -n "$SRCS" ] || { echo "LANE_TAG_FAILED $TAG: no drafts"; echo LANE_TRAIN_EVAL_DONE; exit 1; }
echo "sources: $SRCS"
export HF_HUB_CACHE=/lfs/skampere3/0/shared_hf_cache GEMMA4_PATH=/lfs/skampere3/0/shared_hf_cache/models--google--gemma-4-31b-it
for T in so_accepted_baseonly so_accepted mathse_bounty bbc_mostread; do
  [ -f bank_scores_${T}__$TAG.npz ] && continue
  for t in 1 2 3 4; do C=$(card 84500) || break; echo "=== $(date) bank $T $TAG try $t card $C" >> score_$TAG.log; echo "$(date +%H:%M:%S) bank $T card $C try $t"
    CUDA_VISIBLE_DEVICES=$C $PY score_bank_ext.py --task $T --sources $SRCS --tag $TAG --util .45 >> score_$TAG.log 2>&1 && break; sleep 90; done
done
for T in so_accepted mathse_bounty bbc_mostread; do
  [ -f dense_scores_${T}__$TAG.csv ] && continue
  for t in 1 2 3 4; do C=$(card 40000) || break; echo "=== $(date) dense $T $TAG try $t card $C" >> score_$TAG.log; echo "$(date +%H:%M:%S) dense $T card $C try $t"
    CUDA_VISIBLE_DEVICES=$C $PYD dense_score_ext.py --task $T --sources $SRCS --tag $TAG >> score_$TAG.log 2>&1 && break; sleep 90; done
done
BAD=""; for T in so_accepted mathse_bounty bbc_mostread; do [ -f bank_scores_${T}__$TAG.npz ] && [ -f dense_scores_${T}__$TAG.csv ] || BAD="$BAD $T"; done
[ -z "$BAD" ] && echo "LANE_TAG_DONE $TAG $(date)" || echo "LANE_TAG_FAILED $TAG:$BAD (see score_$TAG.log)"
echo "LANE_TRAIN_EVAL_DONE $(date)"
