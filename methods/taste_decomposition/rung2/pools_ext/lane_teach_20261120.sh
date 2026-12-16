#!/bin/bash
# sk3, 2026-11-20. Teach experiment (teach_write_advice_20261120.py -> generate_teach_20261120.py -> scoring under tag tc1).
# Waits for the recognition lane (LANE_RECOG_DONE in lane_recognize_20261120.log), then:
#   advice: four 8B checkpoints in sequence, one card, about 45 GB, a few minutes each (= about .3 card-hours)
#   recipient: Llama 3.1 70B Instruct, about 166 GB (.88 of a card), 8 conditions x 50 prompts x 3 pool sets = up to 1,200 drafts, about 1 hour
#   scoring: judge (Gemma 4 31B, 84.5 GB at .45 or 77.5 GB at .41) and full model (40 GB) for four tasks, about 1 to 2 card-hours
# Only cards with NO compute process at all; never cards 1 or 2. Markers: TEACH_ADVICE_OK|FAILED <m>, TEACH_GEN_OK|FAILED, LANE_TAG_DONE|FAILED tc1, LANE_TEACH_DONE
export HOME=/lfs/skampere3/0/alexspan HF_HOME=/lfs/skampere3/0/shared_hf_cache HF_MODULES_CACHE=/lfs/skampere3/0/alexspan/.hf_modules XDG_CACHE_HOME=/lfs/skampere3/0/alexspan/.cache
export VLLM_CACHE_ROOT=$HOME/.cache/vllm TRITON_CACHE_DIR=$HOME/.cache/triton HF_HUB_OFFLINE=1
export NR_REPO=/lfs/skampere3/0/alexspan/norm-research HF_SHARED=/lfs/skampere3/0/shared_hf_cache CUDA_DEVICE_ORDER=PCI_BUS_ID
P=$NR_REPO/methods/taste_decomposition/rung2/pools_ext; cd $P || exit 1
PY=/lfs/skampere3/0/alexspan/envs/gemma4/bin/python; PYD=/lfs/skampere3/0/alexspan/envs/ai_usage/bin/python
TAG=tc1; SRC=llama70b__tc; TASKS="so_accepted so_votes mathse_bounty reedsy_contest"
empty() {
  U=$(timeout 25 nvidia-smi --query-gpu=uuid --format=csv,noheader -i $1 2>/dev/null); [ -n "$U" ] || return 1
  timeout 25 nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | grep -q "$U" && return 1
  F=$(timeout 25 nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits -i $1 | awk -F, '{print $2-$1}'); [ "${F:-0}" -ge $2 ]; }
card() { for i in $(seq 720); do for c in 4 6 3 0 5 7; do f=/tmp/alexspan_claim_$c; if [ -f $f ] && [ $(( $(date +%s) - $(stat -c %Y $f) )) -lt 150 ]; then continue; fi
           if empty $c $1; then touch $f; echo $c; return 0; fi; done; sleep 60; done; return 1; }
for i in $(seq 480); do grep -q LANE_RECOG_DONE lane_recognize_20261120.log 2>/dev/null && break; sleep 60; done
echo "$(date +%H:%M:%S) start (recognition lane: $(grep -c RECOG_OK lane_recognize_20261120.log) checkpoints done)"
for M in llama8b_base tulu8b_sft tulu8b_dpo tulu8b; do
  [ -f teach/advice_$M.json ] && { echo "TEACH_ADVICE_OK $M (exists)"; continue; }
  for t in 1 2 3; do C=$(card 60000) || break; echo "$(date +%H:%M:%S) advice $M card $C try $t"
    CUDA_VISIBLE_DEVICES=$C GPU_MEM_UTIL=.24 timeout 1h $PY teach_write_advice_20261120.py --model $M > teach/advice_$M.log 2>&1
    [ -f teach/advice_$M.json ] && break; sleep 120; done
  [ -f teach/advice_$M.json ] && echo "TEACH_ADVICE_OK $M" || echo "TEACH_ADVICE_FAILED $M"
done
for t in 1 2 3; do C=$(card 170000) || break; echo "$(date +%H:%M:%S) recipient llama70b card $C try $t"
  CUDA_VISIBLE_DEVICES=$C GPU_MEM_UTIL=.88 timeout 4h $PY generate_teach_20261120.py --family llama70b >> teach/gen_llama70b.log 2>&1
  grep -q -E "TEACH_GEN_DONE|nothing to do" teach/gen_llama70b.log && break; sleep 120; done
grep -q -E "TEACH_GEN_DONE|nothing to do" teach/gen_llama70b.log && echo TEACH_GEN_OK || { echo TEACH_GEN_FAILED; echo LANE_TEACH_DONE; exit 1; }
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
echo LANE_TEACH_DONE
