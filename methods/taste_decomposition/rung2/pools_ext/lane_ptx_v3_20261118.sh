#!/bin/bash
# (v3 of lane_ptx_20261118.sh: v2's share(), plus a fifth argument = models for the chat prompt that carries the document's examples, candidates <model>__fs)
# sk3: one group of the pre- vs post-training comparison: generate, then judge and dense-score under one tag (2026-11-18).
# usage: lane_ptx_20261118.sh <card> <tag> "<models for document-style prompts>" ["<models for chat prompts>"]   (never card 1 or 2)
#   document mode: generate_doc.py (variant and temperature fixed by the pilot: DOC_VARIANT, DOC_TEMP), candidates named <model>__doc
#   chat mode:     generate_ext.py through run_gen_sizes.sh, candidates named <model>
# One engine at a time on the card; each exits. A model whose candidates are incomplete is left out of scoring and reported.
# Markers: PTX_GEN_OK|PTX_GEN_SKIPPED <source>, LANE_TAG_DONE|LANE_TAG_FAILED <tag>, LANE_PTX_DONE <tag>
C=$1; TAG=$2; DOCM=$3; CHATM=$4; FSM=$5
case "$C" in ""|1|2) echo "usage: lane_ptx_20261118.sh <card> <tag> \"<doc models>\" [\"<chat models>\"]   (cards 1 and 2 are kept free)"; exit 2;; esac
export HOME=/lfs/skampere3/0/alexspan HF_HOME=/lfs/skampere3/0/shared_hf_cache HF_MODULES_CACHE=/lfs/skampere3/0/alexspan/.hf_modules XDG_CACHE_HOME=/lfs/skampere3/0/alexspan/.cache
export VLLM_CACHE_ROOT=$HOME/.cache/vllm TRITON_CACHE_DIR=$HOME/.cache/triton HF_HUB_OFFLINE=1
export NR_REPO=/lfs/skampere3/0/alexspan/norm-research HF_SHARED=/lfs/skampere3/0/shared_hf_cache CUDA_DEVICE_ORDER=PCI_BUS_ID
P=$NR_REPO/methods/taste_decomposition/rung2/pools_ext; cd $P || exit 1
PY=/lfs/skampere3/0/alexspan/envs/gemma4/bin/python
POOLSETS="hashtagwars_verdict bbc homepage patent_outcome so mathse_bounty peer_curation reedsy"
rows() { $PY -c "import csv, sys; csv.field_size_limit(10 ** 9); print(sum(1 for r in csv.DictReader(open(sys.argv[1])) if r['text'].strip()))" "$1" 2>/dev/null || echo 0; }
share() { case "$1" in *70b*|*72b*) echo .88;; *32b*|*31b*|*27b*|*26b*) echo .50;; *14b*|*12b*) echo .32;; *) echo .24;; esac; }   # v2: 26B to 32B models get half a card
complete() { S=""; for PS in $POOLSETS; do [ "$(rows candidates_${PS}_$1.csv)" -ge 240 ] || S="$S $PS($(rows candidates_${PS}_$1.csv))"; done; echo "$S"; }
echo "=== $(date) lane_ptx card $C tag $TAG | doc: $DOCM | chat: $CHATM | chat with examples: $FSM"
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$C | job=lane_ptx $TAG generation | CLAIM" >> $NR_REPO/gpu_ledger.txt
SRC=""
for M in $DOCM; do
  for try in 1 2 3; do
    CUDA_VISIBLE_DEVICES=$C GPU_MEM_UTIL=$(share $M) $PY generate_doc.py --model $M --variant ${DOC_VARIANT:-D} --temp ${DOC_TEMP:-1.0} > gen_doc_${M}_try$try.log 2>&1 && break
    sleep 90
  done
  S=$(complete ${M}__doc); if [ -z "$S" ]; then echo "PTX_GEN_OK ${M}__doc $(date)"; SRC="$SRC,${M}__doc"; else echo "PTX_GEN_SKIPPED ${M}__doc: incomplete:$S | $(grep -E "Error|error:" gen_doc_${M}_try*.log | grep -v core.py | tail -1 | cut -c1-160)"; fi
done
for M in $CHATM; do
  for try in 1 2 3; do
    GPU_MEM_UTIL=$(share $M) bash ./run_gen_sizes.sh $M $C 50 $POOLSETS > gen_chat_${M}_try$try.log 2>&1
    grep -q "^FAILED $M" gen_chat_${M}_try$try.log || break
    sleep 90
  done
  S=$(complete $M); if [ -z "$S" ]; then echo "PTX_GEN_OK $M $(date)"; SRC="$SRC,$M"; else echo "PTX_GEN_SKIPPED $M: incomplete:$S | $(grep -E "Error|error:" gen_chat_${M}_try*.log | grep -v core.py | tail -1 | cut -c1-160)"; fi
done
for M in $FSM; do
  for try in 1 2 3; do
    CUDA_VISIBLE_DEVICES=$C GPU_MEM_UTIL=$(share $M) $PY generate_doc.py --model $M --wrap --variant ${DOC_VARIANT:-D} --temp ${DOC_TEMP:-1.0} > gen_fs_${M}_try$try.log 2>&1 && break
    sleep 90
  done
  S=$(complete ${M}__fs); if [ -z "$S" ]; then echo "PTX_GEN_OK ${M}__fs $(date)"; SRC="$SRC,${M}__fs"; else echo "PTX_GEN_SKIPPED ${M}__fs: incomplete:$S | $(grep -E "Error|error:" gen_fs_${M}_try*.log | grep -v core.py | tail -1 | cut -c1-160)"; fi
done
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$C | job=lane_ptx $TAG generation | RELEASE" >> $NR_REPO/gpu_ledger.txt
SRC=${SRC#,}
[ -n "$SRC" ] || { echo "LANE_TAG_FAILED $TAG: nothing was generated"; exit 1; }
bash lane_sizes_closed_20261118.sh $C $TAG $SRC | grep -E "^LANE_TAG"
echo "LANE_PTX_DONE $TAG sources $SRC $(date)"
