#!/bin/bash
# sk3, 2026-11-20. v2 of lane_recognize_20261120.sh (that file is running and is not edited): replication ladders for recognition.
# Changes: memory share by model size (70B: .88 of a card, needs 170 GB free; 7B/8B: .24, 60 GB), done check over the whole log tail, waits for v1 to finish.
# Memory x time: Llama 3.1 70B pretrained + Tulu 3 70B (supervised, preference, final): about 166 GB x 4 x about 15 min = about 1 card-hour;
#                OLMo 3 7B (pretrained, Instruct supervised, preference, final): about 45 GB x 4 x 5 min = about .3 card-hours.
# Only cards with NO compute process; never cards 1 or 2. Markers: RECOG_OK|RECOG_FAILED <model>, LANE_RECOG2_DONE
export HOME=/lfs/skampere3/0/alexspan HF_HOME=/lfs/skampere3/0/shared_hf_cache HF_MODULES_CACHE=/lfs/skampere3/0/alexspan/.hf_modules XDG_CACHE_HOME=/lfs/skampere3/0/alexspan/.cache
export VLLM_CACHE_ROOT=$HOME/.cache/vllm TRITON_CACHE_DIR=$HOME/.cache/triton HF_HUB_OFFLINE=1
export NR_REPO=/lfs/skampere3/0/alexspan/norm-research HF_SHARED=/lfs/skampere3/0/shared_hf_cache CUDA_DEVICE_ORDER=PCI_BUS_ID
P=$NR_REPO/methods/taste_decomposition/rung2/pools_ext; cd $P || exit 1
PY=/lfs/skampere3/0/alexspan/envs/gemma4/bin/python
MODELS=${1:-"olmo7b_base olmo7b_inst_sft olmo7b_inst_dpo olmo7b_inst llama70b_base tulu70b_sft tulu70b_dpo tulu70b"}
empty() {
  U=$(timeout 25 nvidia-smi --query-gpu=uuid --format=csv,noheader -i $1 2>/dev/null); [ -n "$U" ] || return 1
  timeout 25 nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | grep -q "$U" && return 1
  F=$(timeout 25 nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits -i $1 | awk -F, '{print $2-$1}'); [ "${F:-0}" -ge $2 ]; }
card() { for i in $(seq 720); do for c in 4 6 3 0 5 7; do f=/tmp/alexspan_claim_$c; if [ -f $f ] && [ $(( $(date +%s) - $(stat -c %Y $f) )) -lt 150 ]; then continue; fi
           if empty $c $1; then touch $f; echo $c; return 0; fi; done; sleep 60; done; return 1; }
for i in $(seq 240); do grep -q LANE_RECOG_DONE lane_recognize_20261120.log 2>/dev/null && break; sleep 60; done
for M in $MODELS; do
  case $M in *70b*) U=.88; N=170000;; *) U=.24; N=60000;; esac
  for t in 1 2 3; do C=$(card $N) || break; echo "$(date +%H:%M:%S) $M on card $C (try $t)"
    CUDA_VISIBLE_DEVICES=$C GPU_MEM_UTIL=$U timeout 3h $PY recognize_by_checkpoint.py --model $M >> recognize/lane_$M.log 2>&1
    tail -n 40 recognize/lane_$M.log | grep -q -E "RECOGNIZE_DONE|nothing to do" && break; sleep 120; done
  tail -n 40 recognize/lane_$M.log | grep -q -E "RECOGNIZE_DONE|nothing to do" && echo "RECOG_OK $M" || echo "RECOG_FAILED $M $(grep -E "Error" recognize/lane_$M.log | tail -1 | cut -c1-160)"
done
echo LANE_RECOG2_DONE
