#!/bin/bash
# usage: run_gen_v1.sh <family> <card> <task> [task ...]   (sk3; one family per process)
FAM=$1; CARD=$2; shift 2
export HOME=/lfs/skampere3/0/alexspan HF_HOME=/lfs/skampere3/0/shared_hf_cache HF_MODULES_CACHE=/lfs/skampere3/0/alexspan/.hf_modules XDG_CACHE_HOME=/lfs/skampere3/0/alexspan/.cache
export VLLM_CACHE_ROOT=$HOME/.cache/vllm TRITON_CACHE_DIR=$HOME/.cache/triton HF_HUB_OFFLINE=1
export NR_REPO=/lfs/skampere3/0/alexspan/norm-research HF_SHARED=/lfs/skampere3/0/shared_hf_cache
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$CARD GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.30}
cd $NR_REPO/methods/taste_decomposition/rung2/pools_ext
for T in "$@"; do
  echo "=== $(date) $FAM $T"
  /lfs/skampere3/0/alexspan/envs/gemma4/bin/python generate_ext.py --task $T --family $FAM || echo "FAILED $FAM $T"
done
echo "GEN_CHAIN_DONE $FAM $(date)"
