#!/bin/bash
# sk3: generator size ladder, open models (2026-11-17: the whole size ladder, including other families (Llama, Gemma), as vLLM batch jobs).
# Three families at several sizes, each on the first 50 pools x 6 conditions of eight pool sets (the pools of the closed-model jobs), then
# the candidates are judged and dense-scored under the tag "osize".
# usage: chain_sizes.sh <card> [judge util, default .45]   (never card 1 or 2; ONE card, one engine at a time, every engine exits)
# A family whose engine does not fit the card's free memory at that moment is skipped and reported; rerun the chain to fill it in
# (generation resumes from the candidate files; scoring skips nothing, so rerun scoring only with the new sizes).
# Markers: SIZES_GEN_OK <family> | SIZES_GEN_SKIPPED <family> | CHAIN_SIZES_DONE | CHAIN_SIZES_FAILED
C=$1; JU=${2:-.45}
case "$C" in ""|1|2) echo "usage: chain_sizes.sh <card> [judge util]   (cards 1 and 2 are kept free)"; exit 2;; esac
NR=/lfs/skampere3/0/alexspan/norm-research; P=$NR/methods/taste_decomposition/rung2/pools_ext; cd $P || exit 1
POOLSETS="hashtagwars_verdict bbc homepage patent_outcome so mathse_bounty peer_curation reedsy"
TASKS="patent_outcome homepage_curation_storygrouped bbc_mostread reedsy_contest so_votes hashtagwars_verdict so_accepted mathse_bounty peer_bestpaper"
echo "=== $(date) chain_sizes card $C (judge util $JU)"
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$C | job=chain_sizes generator size ladder (open models) | CLAIM" >> $NR/gpu_ledger.txt
FAMS=""
#            family   own share  GB the engine needs free
for spec in "qwen3b .12 26" "llama1b .10 22" "llama3b .12 26" "gemma4b .14 30" "qwen7b .16 34" "llama8bi .16 34" "gemma12b .22 46" "gemma27b .38 76" "qwen32b .45 88" "llama70b .88 164" "qwen72b .88 164"; do
  set -- $spec; F=$1; U=$2; NEED=$3
  FREE=$(timeout 25 nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i $C | awk -F, '{print int(($1-$2)/1024)}')
  if [ "${FREE:-0}" -lt "$NEED" ]; then echo "SIZES_GEN_SKIPPED $F: card $C has ${FREE:-?} GB free, the engine needs about $NEED GB"; continue; fi
  GPU_MEM_UTIL=$U ./run_gen_sizes.sh $F $C 50 $POOLSETS > gen_sizes_$F.log 2>&1
  if grep -q "^FAILED $F" gen_sizes_$F.log; then echo "SIZES_GEN_SKIPPED $F: generation failed for $(grep "^FAILED $F" gen_sizes_$F.log | awk '{print $3}' | tr '\n' ' ')(see gen_sizes_$F.log)"; continue; fi
  echo "SIZES_GEN_OK $F $(date)"; FAMS="$FAMS,$F"
done
FAMS=${FAMS#,}
[ -n "$FAMS" ] || { echo "CHAIN_SIZES_FAILED no size was generated $(date)"; echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$C | job=chain_sizes | RELEASE rc=1" >> $NR/gpu_ledger.txt; exit 1; }
echo "=== $(date) scoring sizes: $FAMS"
bash run_score_v2.sh $C $JU osize $FAMS $TASKS > score_osize.log 2>&1
BAD=""
for T in $TASKS; do grep -q "BANK_OK $T" score_osize.log && grep -q "DENSE_OK $T" score_osize.log || BAD="$BAD $T"; done
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$C | job=chain_sizes | RELEASE rc=0" >> $NR/gpu_ledger.txt
[ -z "$BAD" ] && echo "CHAIN_SIZES_DONE sizes $FAMS $(date)" || echo "CHAIN_SIZES_FAILED scoring:$BAD (see score_osize.log) sizes $FAMS $(date)"
