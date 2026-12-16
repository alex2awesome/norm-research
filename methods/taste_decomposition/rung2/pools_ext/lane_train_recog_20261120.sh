#!/bin/bash
# sk3, 2026-11-20. Training-cause experiment (G4), recognition by each tuned copy (recognize_by_checkpoint.py --lora): the same 1,500 human
# pairs as G1 (Stack Overflow accepted, Math.SE bounty, Reedsy), document prompt, both orders; Tulu 3 8B (supervised) + each adapter.
# Waits for LANE_DPO_DONE. One engine per adapter, in sequence, on ONE card with no other compute process (never cards 1 or 2).
# Memory x time: about 45 GB (util .24), about 4 minutes per adapter = about .6 card-hours for nine.
# Markers: TRECOG_OK|TRECOG_FAILED <name>, LANE_TRAIN_RECOG_DONE
export HOME=/lfs/skampere3/0/alexspan HF_HOME=/lfs/skampere3/0/shared_hf_cache HF_MODULES_CACHE=/lfs/skampere3/0/alexspan/.hf_modules XDG_CACHE_HOME=/lfs/skampere3/0/alexspan/.cache
export VLLM_CACHE_ROOT=$HOME/.cache/vllm TRITON_CACHE_DIR=$HOME/.cache/triton HF_HUB_OFFLINE=1
export NR_REPO=/lfs/skampere3/0/alexspan/norm-research HF_SHARED=/lfs/skampere3/0/shared_hf_cache CUDA_DEVICE_ORDER=PCI_BUS_ID
P=$NR_REPO/methods/taste_decomposition/rung2/pools_ext; cd $P || exit 1
PY=/lfs/skampere3/0/alexspan/envs/gemma4/bin/python
empty() {
  U=$(timeout 25 nvidia-smi --query-gpu=uuid --format=csv,noheader -i $1 2>/dev/null); [ -n "$U" ] || return 1
  timeout 25 nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | grep -q "$U" && return 1
  F=$(timeout 25 nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits -i $1 | awk -F, '{print $2-$1}'); [ "${F:-0}" -ge $2 ]; }
card() { for i in $(seq 720); do for c in 4 6 3 0 5 7; do f=/tmp/alexspan_claim_$c; if [ -f $f ] && [ $(( $(date +%s) - $(stat -c %Y $f) )) -lt 150 ]; then continue; fi
           if empty $c $1; then touch $f; echo $c; return 0; fi; done; sleep 60; done; return 1; }
for i in $(seq 720); do grep -q LANE_DPO_DONE lane_train_dpo_20261120.log 2>/dev/null && break; sleep 60; done
for lab in crit full random; do for s in 1 2 3; do A=$P/train/adapters/${lab}_s$s; NM=tulu8b_sft_${lab}_s$s; L=recognize/lane_$NM.log
  [ -f $A/adapter_config.json ] || { echo "TRECOG_SKIP $NM no adapter"; continue; }
  for t in 1 2 3; do C=$(card 60000) || break; echo "$(date +%H:%M:%S) $NM card $C try $t"
    CUDA_VISIBLE_DEVICES=$C GPU_MEM_UTIL=.24 timeout 1h $PY recognize_by_checkpoint.py --model tulu8b_sft --lora $A --name $NM >> $L 2>&1
    tail -n 40 $L | grep -q -E "RECOGNIZE_DONE|nothing to do" && break; sleep 120; done
  tail -n 40 $L | grep -q -E "RECOGNIZE_DONE|nothing to do" && echo "TRECOG_OK $NM" || echo "TRECOG_FAILED $NM"
done; done
echo "LANE_TRAIN_RECOG_DONE $(date)"
