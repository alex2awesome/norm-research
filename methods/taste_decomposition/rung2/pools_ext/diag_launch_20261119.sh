#!/bin/bash
# sk3: one diagnostic generation run on one card (2026-11-19). usage: diag_launch_20261119.sh <card> <memory share> <script.py> <args ...>
# Refuses cards 1 and 2 (kept free, reserved), a card hosting a recon_train_lora job, and a card without the free memory the share needs.
C=$1; U=$2; SCR=$3; shift 3
case "$C" in 1|2) echo "REFUSED: card $C is kept free"; exit 2;; esac
export HOME=/lfs/skampere3/0/alexspan HF_HOME=/lfs/skampere3/0/shared_hf_cache HF_MODULES_CACHE=/lfs/skampere3/0/alexspan/.hf_modules XDG_CACHE_HOME=/lfs/skampere3/0/alexspan/.cache
export VLLM_CACHE_ROOT=$HOME/.cache/vllm TRITON_CACHE_DIR=$HOME/.cache/triton HF_HUB_OFFLINE=1
export NR_REPO=/lfs/skampere3/0/alexspan/norm-research HF_SHARED=/lfs/skampere3/0/shared_hf_cache CUDA_DEVICE_ORDER=PCI_BUS_ID
cd $NR_REPO/methods/taste_decomposition/rung2/pools_ext || exit 1
PY=/lfs/skampere3/0/alexspan/envs/gemma4/bin/python
FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $C); NEED=$(python3 -c "print(int(183359*$U)+4000)")
UUID=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $C)
if nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | grep "$UUID" | awk -F', ' '{print $2}' | xargs -r -n1 -I{} ps -o args= -p {} | grep -q recon_train_lora; then echo "REFUSED: card $C hosts a recon job"; exit 2; fi
[ "$FREE" -ge "$NEED" ] || { echo "REFUSED: card $C has $FREE MiB free, need $NEED"; exit 2; }
LOG=diag_$(basename $SCR .py)_$1.log
CUDA_VISIBLE_DEVICES=$C GPU_MEM_UTIL=$U nohup setsid $PY $SCR "$@" > $LOG 2>&1 < /dev/null &
echo "started $SCR $* on card $C (share $U), log $LOG"
