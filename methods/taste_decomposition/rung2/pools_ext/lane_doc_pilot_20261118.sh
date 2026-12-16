#!/bin/bash
# sk3: pilot of the document-style prompts on pretrained-only models (and two post-trained partners): which variant yields usable text?
# usage: lane_doc_pilot_20261118.sh <card> <model> [model ...]    (never card 1 or 2; one small engine at a time, each exits)
C=$1; shift
case "$C" in ""|1|2) echo "cards 1 and 2 are kept free"; exit 2;; esac
export HOME=/lfs/skampere3/0/alexspan HF_HOME=/lfs/skampere3/0/shared_hf_cache HF_MODULES_CACHE=/lfs/skampere3/0/alexspan/.hf_modules XDG_CACHE_HOME=/lfs/skampere3/0/alexspan/.cache
export VLLM_CACHE_ROOT=$HOME/.cache/vllm TRITON_CACHE_DIR=$HOME/.cache/triton HF_HUB_OFFLINE=1
export NR_REPO=/lfs/skampere3/0/alexspan/norm-research HF_SHARED=/lfs/skampere3/0/shared_hf_cache CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$C
cd $NR_REPO/methods/taste_decomposition/rung2/pools_ext || exit 1
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$C | job=doc-prompt pilot $* | CLAIM" >> $NR_REPO/gpu_ledger.txt
for M in "$@"; do
  echo "=== $(date) pilot $M"
  GPU_MEM_UTIL=${GPU_MEM_UTIL:-.30} /lfs/skampere3/0/alexspan/envs/gemma4/bin/python generate_doc.py --model $M --pilot "A:1.0,B:1.0,B:0.7,C:1.0" --n-pools 8 --samples 2 > doc_pilot_$M.log 2>&1 \
    && echo "PILOT_OK $M" || echo "PILOT_FAILED $M: $(grep -E "Error|error:" doc_pilot_$M.log | grep -v "core.py" | tail -1 | cut -c1-200)"
done
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$C | job=doc-prompt pilot | RELEASE" >> $NR_REPO/gpu_ledger.txt
echo "DOC_PILOT_LANE_DONE $(date)"
