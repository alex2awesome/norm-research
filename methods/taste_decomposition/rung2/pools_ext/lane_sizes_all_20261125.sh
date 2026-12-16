#!/bin/bash
# sk3, ONE card: the generator size ladder (open-weight families) on the 21 tasks of the all-tasks scaling lane (2026-11-25:
# all tasks). The size ladder of 2026-11-18 covered nine tasks; this adds
# the other 21 (17 prompt sets; peer_curation's texts already exist from the ladder's own prompt set).
# Same design as 2026-11-18: first 50 prompts x six instruction conditions, generate_ext.py per family (one offline vLLM batch engine
# per prompt set, then it exits), then judge bank + dense model per task under the tag "osall" (run_bank_retry.sh / dense_score_ext.py,
# the calls of lane_scaling_all_20261124.sh). Qwen 2.5 14B texts exist already (the second-wave generator) and are scored with the rest.
# usage: lane_sizes_all_20261125.sh <card>        (never card 1 or 2). Stacked beside a co-tenant: utils are shares of the TOTAL card.
# Markers: GEN_OK|GEN_FAILED <family> | UNIT_OK|UNIT_FAILED osall [tasks] | SIZES_ALL_LANE_DONE
C=$1
case "$C" in ""|1|2) echo "usage: lane_sizes_all_20261125.sh <card>   (cards 1 and 2 are kept free)"; exit 2;; esac
export HOME=/lfs/skampere3/0/alexspan HF_HOME=/lfs/skampere3/0/shared_hf_cache HF_MODULES_CACHE=/lfs/skampere3/0/alexspan/.hf_modules XDG_CACHE_HOME=/lfs/skampere3/0/alexspan/.cache
export VLLM_CACHE_ROOT=$HOME/.cache/vllm TRITON_CACHE_DIR=$HOME/.cache/triton HF_HUB_OFFLINE=1
export NR_REPO=/lfs/skampere3/0/alexspan/norm-research HF_SHARED=/lfs/skampere3/0/shared_hf_cache
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$C
PY=/lfs/skampere3/0/alexspan/envs/gemma4/bin/python; PYD=/lfs/skampere3/0/alexspan/envs/ai_usage/bin/python
P=$NR_REPO/methods/taste_decomposition/rung2/pools_ext; cd $P || exit 1
TAG=osall
PS="tweets si chandra_humor chandra_cw rr_blurb peer_verdict peer_revealed compet_editorial code_v3 law_se so_bounty mathse_accepted aops_curation nc_responded press_verdict wigleaf kindle"
UNITS=("journalism_tweets" "si_v2" "chandra_humor_v2" "chandra_cw_v2" "rr_community" "peer_verdict" "peer_revealed" "peer_curation" "compet_editorial" "code_v3" "law_se"
       "so_bounty_baseonly so_bounty" "mathse_accepted_verdict" "aops_curation" "nc_responded nc_outcome nc_agree nc_cosign" "press_verdict" "cw_wigleaf_curation" "kindle_scout")
# smallest first, so the ladder has its lower end early; util = share of the whole card for the generation engine
FAMS=("llama1b .12" "llama3b .14" "qwen3b .14" "gemma4b .16" "qwen7b .20" "llama8bi .20" "gemma12b .26" "gemma27b .36" "qwen32b .42" "llama70b .84" "qwen72b .84")
SRC="qwen14b"; for f in "${FAMS[@]}"; do set -- $f; SRC="$SRC,$1"; done
rows() { $PY -c "import csv, sys; csv.field_size_limit(10 ** 9); print(sum(1 for _ in csv.DictReader(open(sys.argv[1]))))" "$1" 2>/dev/null || echo 0; }
led() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$C | job=lane_sizes_all $1 | $2" >> $NR_REPO/gpu_ledger.txt; }
echo "=== $(date) lane_sizes_all card $C"
led "generator size ladder, 11 open families x 17 prompt sets, then judge+dense (tag $TAG); STACKED-ok beside co-tenant" CLAIM
for spec in "${FAMS[@]}"; do
  set -- $spec; F=$1; U=$2
  for try in 1 2 3; do
    GPU_MEM_UTIL=$U bash ./run_gen_sizes.sh $F $C 50 $PS > gen_sizes_all_${F}_try$try.log 2>&1
    grep -q "^FAILED $F" gen_sizes_all_${F}_try$try.log || break
    sleep 120
  done
  SHORT=""; for X in $PS; do [ "$(rows candidates_${X}_$F.csv)" -ge 280 ] || SHORT="$SHORT $X($(rows candidates_${X}_$F.csv))"; done
  [ -z "$SHORT" ] && echo "GEN_OK $F $(date)" || echo "GEN_FAILED $F:$SHORT $(date)"
done
echo "=== $(date) scoring sources $SRC under $TAG"
for U in "${UNITS[@]}"; do
  bash run_bank_retry.sh $C .45 $TAG $SRC $U >> score_${TAG}.log 2>&1
  BAD=""
  for T in $U; do
    [ -f bank_scores_${T}__$TAG.npz ] || BAD="$BAD $T(bank)"
    case $T in *_baseonly) continue;; esac
    if [ ! -f dense_scores_${T}__$TAG.csv ]; then
      echo "=== $(date) dense $T $TAG" >> score_${TAG}.log
      HF_HUB_CACHE=/lfs/skampere3/0/shared_hf_cache AOPS_DENSE=runs/aops_same_approach_dense_llama8b/full_subset_1_0/best_model $PYD dense_score_ext.py --task $T --sources $SRC --tag $TAG >> score_${TAG}.log 2>&1
    fi
    [ -f dense_scores_${T}__$TAG.csv ] || BAD="$BAD $T(dense)"
  done
  [ -z "$BAD" ] && echo "UNIT_OK $TAG [$U] $(date)" || echo "UNIT_FAILED $TAG [$U]:$BAD $(date)"
done
led "generator size ladder all tasks" "RELEASE rc=0"
echo "SIZES_ALL_LANE_DONE $(date)"
