#!/bin/bash
# sk3: generator size ladder (2026-11-17). One model family, Qwen2.5-Instruct, at 3B, 7B, 32B and 72B (14B is the existing "qwen14b"),
# on eight pool sets that cover the seven fields; then the candidates are judged and dense-scored under the tag "qsize".
# usage: chain_qsize.sh <card> [judge util, default .45]     (never card 1 or 2; survey nvidia-smi first; ONE card, one engine at a time)
#   1. download the sizes that are not on disk (anonymous);
#   2. per size: generate the candidates of every pool set (one offline batch engine per pool set, each exits). The 72B engine needs the
#      card nearly empty (about 165 GB); if it is not, that size is skipped and reported, and the chain goes on;
#   3. judge (Gemma-4) and dense-score the new candidates and the reference rows, task by task, cheapest first.
# Logs: pools_ext/{qsize_download.log, gen_qsize_<family>.log, score_qsize.log}. Markers in this script's own output:
#   QSIZE_GEN_OK <family> | QSIZE_GEN_SKIPPED <family> | CHAIN_QSIZE_DONE | CHAIN_QSIZE_FAILED <step>
C=$1; JU=${2:-.45}
case "$C" in ""|1|2) echo "usage: chain_qsize.sh <card> [judge util]   (cards 1 and 2 are kept free)"; exit 2;; esac
NR=/lfs/skampere3/0/alexspan/norm-research; P=$NR/methods/taste_decomposition/rung2/pools_ext; cd $P || exit 1
export HOME=/lfs/skampere3/0/alexspan HF_HOME=/lfs/skampere3/0/shared_hf_cache HF_MODULES_CACHE=/lfs/skampere3/0/alexspan/.hf_modules HF_SHARED=/lfs/skampere3/0/shared_hf_cache
PY=/lfs/skampere3/0/alexspan/envs/gemma4/bin/python
POOLSETS="hashtagwars_verdict bbc homepage patent_outcome so mathse_bounty peer_curation reedsy"
TASKS="patent_outcome homepage_curation_storygrouped bbc_mostread reedsy_contest so_votes hashtagwars_verdict so_accepted mathse_bounty peer_bestpaper"
echo "=== $(date) chain_qsize card $C (judge util $JU)"
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$C | job=chain_qsize generator size ladder | CLAIM" >> $NR/gpu_ledger.txt
$PY qsize_download.py > qsize_download.log 2>&1
grep -E "^QSIZE_" qsize_download.log
FAMS=""
for spec in "qwen3b .25 20" "qwen7b .25 30" "qwen32b .50 85" "qwen72b .90 165"; do
  set -- $spec; F=$1; U=$2; NEED=$3
  grep -q "^QSIZE_MODEL_OK $F " qsize_download.log || { echo "QSIZE_GEN_SKIPPED $F: model not on disk"; continue; }
  FREE=$(timeout 25 nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i $C | awk -F, '{print int(($1-$2)/1024)}')
  if [ "${FREE:-0}" -lt "$NEED" ]; then echo "QSIZE_GEN_SKIPPED $F: card $C has ${FREE:-?} GB free, the engine needs about $NEED GB"; continue; fi
  GPU_MEM_UTIL=$U ./run_gen_v1.sh $F $C $POOLSETS > gen_qsize_$F.log 2>&1
  if grep -q "^FAILED $F" gen_qsize_$F.log; then echo "QSIZE_GEN_SKIPPED $F: generation failed for $(grep "^FAILED $F" gen_qsize_$F.log | awk '{print $3}' | tr '\n' ' ')(see gen_qsize_$F.log)"; continue; fi
  echo "QSIZE_GEN_OK $F $(date)"; FAMS="$FAMS,$F"
done
FAMS=${FAMS#,}
[ -n "$FAMS" ] || { echo "CHAIN_QSIZE_FAILED no size was generated $(date)"; echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$C | job=chain_qsize | RELEASE rc=1" >> $NR/gpu_ledger.txt; exit 1; }
echo "=== $(date) scoring sizes: $FAMS"
bash run_score_v2.sh $C $JU qsize $FAMS $TASKS > score_qsize.log 2>&1
BAD=""
for T in $TASKS; do grep -q "BANK_OK $T" score_qsize.log && grep -q "DENSE_OK $T" score_qsize.log || BAD="$BAD $T"; done
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$C | job=chain_qsize | RELEASE rc=0" >> $NR/gpu_ledger.txt
[ -z "$BAD" ] && echo "CHAIN_QSIZE_DONE sizes $FAMS $(date)" || echo "CHAIN_QSIZE_FAILED scoring:$BAD (see score_qsize.log) sizes $FAMS $(date)"
