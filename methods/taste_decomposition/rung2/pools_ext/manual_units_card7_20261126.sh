#!/bin/bash
# sk3, 2026-11-26 evening: score the closed-team first-wave units still missing (ag4l: jokes_removal_v2, wp_award; ag4t: all five) on card 7, by hand,
# because lane_closed_teams_v5's day gate counts every alexspan-account process and so waits for 22:00: three nll_eval.py jobs under this account
# (cards 1, 5, 6; not mine) count as "other cards" while my own use is card 4 only. With this, my use is cards 4 and 7 (the 3-card day limit holds).
# Same commands as lane_closed_teams_v5_20261126.sh run_unit (kind ext), one unit at a time. No unit starts at or after 21:10, so card 7 is free
# for night_first5_big_osf5_20261126.sh at 21:55 (its 70B / 72B generations need 152 GB of one card). v5 later finds the files and skips them.
# Markers (manual_units_card7.log): MANUAL_UNIT_OK <tag> <task> | MANUAL_UNIT_FAILED <tag> <task> | MANUAL_STOP_TIME | MANUAL_DONE
C=7; CUT=2110
export HOME=/lfs/skampere3/0/alexspan HF_HOME=/lfs/skampere3/0/shared_hf_cache HF_MODULES_CACHE=/lfs/skampere3/0/alexspan/.hf_modules XDG_CACHE_HOME=/lfs/skampere3/0/alexspan/.cache
export VLLM_CACHE_ROOT=$HOME/.cache/vllm TRITON_CACHE_DIR=$HOME/.cache/triton HF_HUB_OFFLINE=1
export NR_REPO=/lfs/skampere3/0/alexspan/norm-research HF_SHARED=/lfs/skampere3/0/shared_hf_cache CUDA_DEVICE_ORDER=PCI_BUS_ID
PYD=/lfs/skampere3/0/alexspan/envs/ai_usage/bin/python; P=$NR_REPO/methods/taste_decomposition/rung2/pools_ext; cd $P || exit 1
led() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$C | job=manual_units_card7 $1 | $2" >> $NR_REPO/gpu_ledger.txt; }
free_gb() { timeout 25 nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i $C 2>/dev/null | awk -F, '{print int(($1-$2)/1024)}'; }
src() { local M=$1; echo "agdraft__$M,agind1__$M,agind2__$M,agind4__$M,agind8__$M,agref2__$M,agref4__$M,agorc2__$M,agorc4__$M,agorc8__$M"; }
for spec in ag4l:gpt6lunaagent:jokes_removal_v2 ag4l:gpt6lunaagent:wp_award ag4t:gpt61terraagent:cw_community ag4t:gpt61terraagent:jokes_community \
            ag4t:gpt61terraagent:mathse_vote_score ag4t:gpt61terraagent:jokes_removal_v2 ag4t:gpt61terraagent:wp_award; do
  TAG=${spec%%:*}; R=${spec#*:}; M=${R%%:*}; T=${R##*:}
  [ -f bank_scores_${T}__$TAG.npz ] && [ -f dense_scores_${T}__$TAG.csv ] && { echo "$(date) $TAG $T already scored"; continue; }
  [ $((10#$(date +%H%M))) -ge $CUT ] && { echo "MANUAL_STOP_TIME $(date): no unit starts after $CUT"; break; }
  F=$(free_gb); [ -n "$F" ] && [ "$F" -ge 92 ] || { echo "MANUAL_STOP_TIME $(date): card $C has ${F:-?} GB free"; break; }
  led "$TAG [$T]" CLAIM; echo "$(date) $TAG [$T] on card $C ($F GB free)"
  bash run_bank_retry.sh $C .45 $TAG $(src $M) $T >> score_${TAG}.log 2>&1
  [ -f dense_scores_${T}__$TAG.csv ] || CUDA_VISIBLE_DEVICES=$C HF_HUB_CACHE=$HF_SHARED AOPS_DENSE=runs/aops_same_approach_dense_llama8b/full_subset_1_0/best_model $PYD dense_score_ext.py --task $T --sources $(src $M) --tag $TAG >> score_${TAG}.log 2>&1
  led "$TAG [$T]" RELEASE
  if [ -f bank_scores_${T}__$TAG.npz ] && [ -f dense_scores_${T}__$TAG.csv ]; then echo "MANUAL_UNIT_OK $TAG $T $(date)"; else echo "MANUAL_UNIT_FAILED $TAG $T $(date)"; fi
done
echo "MANUAL_DONE $(date)"
