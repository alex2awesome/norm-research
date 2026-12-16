#!/bin/bash
# Detached launcher for the residual battery on sk3.
#   ./launch_sk3.sh <gpu|cpu> <tag> <python-args...>
# GPU jobs run the gemma4 env python (vLLM 0.23, Gemma-4 support) pinned to ONE physical card
# (CUDA_DEVICE_ORDER=PCI_BUS_ID + spawn, the sk3 wedge fix); HOME is pinned to /lfs (AFS tokens
# die on nohup).  Logs: outputs/residual_battery/logs/<tag>.log ; pid file beside it.
set -u
GPU="$1"; TAG="$2"; shift 2
export HOME=/lfs/skampere3/0/alexspan
export NR_REPO=$HOME/norm-research
export HF_HUB_OFFLINE=1 HF_HOME=/lfs/skampere3/0/shared_hf_cache
export VLLM_CACHE_ROOT=$HOME/.cache/vllm TRITON_CACHE_DIR=$HOME/.cache/triton XDG_CACHE_HOME=$HOME/.cache
export CUDA_DEVICE_ORDER=PCI_BUS_ID VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=8
LOGDIR=$NR_REPO/outputs/residual_battery/logs; mkdir -p "$LOGDIR"
cd $NR_REPO/methods/taste_decomposition/residual_battery || exit 1
if [ "$GPU" = "cpu" ]; then
  PY=$HOME/envs/ai_usage/bin/python
  [ -x "$PY" ] || PY=$HOME/envs/gemma4/bin/python
  setsid nohup env HOME=$HOME NR_REPO=$NR_REPO "$PY" -u "$@" > "$LOGDIR/$TAG.log" 2>&1 < /dev/null &
else
  PY=$HOME/envs/gemma4/bin/python
  setsid nohup env HOME=$HOME NR_REPO=$NR_REPO HF_HUB_OFFLINE=1 HF_HOME=$HF_HOME \
      CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU VLLM_WORKER_MULTIPROC_METHOD=spawn \
      OMP_NUM_THREADS=8 "$PY" -u "$@" > "$LOGDIR/$TAG.log" 2>&1 < /dev/null &
fi
echo $! > "$LOGDIR/$TAG.pid"
echo "launched $TAG pid $(cat "$LOGDIR/$TAG.pid") -> $LOGDIR/$TAG.log"
