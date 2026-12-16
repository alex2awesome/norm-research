#!/bin/bash
# sk3, 2026-11-20. Recognition by checkpoint (recognize_by_checkpoint.py): the Tulu 3 8B ladder, one offline vLLM engine per checkpoint, in sequence on ONE card.
# Memory x time: one card, about 45 GB (gpu_memory_utilization .24 of 183 GB), four 8B checkpoints, about 10 to 20 minutes each = about 1 card-hour.
# Card choice: only a card with NO compute process at all (other projects' training jobs swing in memory), never cards 1 or 2.
# Smoke test first: 10 pairs per task on the first checkpoint; stops unless the letters A and B carry at least half of the next-token mass.
# Markers: RECOG_SMOKE_OK|RECOG_SMOKE_FAILED, RECOG_OK|RECOG_FAILED <model>, LANE_RECOG_DONE
export HOME=/lfs/skampere3/0/alexspan HF_HOME=/lfs/skampere3/0/shared_hf_cache HF_MODULES_CACHE=/lfs/skampere3/0/alexspan/.hf_modules XDG_CACHE_HOME=/lfs/skampere3/0/alexspan/.cache
export VLLM_CACHE_ROOT=$HOME/.cache/vllm TRITON_CACHE_DIR=$HOME/.cache/triton HF_HUB_OFFLINE=1
export NR_REPO=/lfs/skampere3/0/alexspan/norm-research HF_SHARED=/lfs/skampere3/0/shared_hf_cache CUDA_DEVICE_ORDER=PCI_BUS_ID
P=$NR_REPO/methods/taste_decomposition/rung2/pools_ext; cd $P || exit 1
PY=/lfs/skampere3/0/alexspan/envs/gemma4/bin/python
MODELS=${1:-"tulu8b_sft llama8b_base tulu8b_dpo tulu8b"}
empty() {   # true if card $1 has no compute process and at least $2 MiB free
  U=$(timeout 25 nvidia-smi --query-gpu=uuid --format=csv,noheader -i $1 2>/dev/null); [ -n "$U" ] || return 1
  timeout 25 nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | grep -q "$U" && return 1
  F=$(timeout 25 nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits -i $1 | awk -F, '{print $2-$1}'); [ "${F:-0}" -ge $2 ]; }
card() { for i in $(seq 720); do for c in 4 6 3 0 5 7; do f=/tmp/alexspan_claim_$c; if [ -f $f ] && [ $(( $(date +%s) - $(stat -c %Y $f) )) -lt 150 ]; then continue; fi
           if empty $c 60000; then touch $f; echo $c; return 0; fi; done; sleep 60; done; return 1; }
run() {   # <model> [extra args]
  M=$1; shift
  for t in 1 2 3; do C=$(card) || return 1; echo "$(date +%H:%M:%S) $M on card $C (try $t) $*"
    CUDA_VISIBLE_DEVICES=$C GPU_MEM_UTIL=.24 timeout 3h $PY recognize_by_checkpoint.py --model $M "$@" >> recognize/lane_$M.log 2>&1
    tail -n 3 recognize/lane_$M.log | grep -q -E "RECOGNIZE_DONE|nothing to do" && return 0; sleep 120; done; return 1; }
FIRST=${MODELS%% *}
run $FIRST --limit 10 || { echo RECOG_SMOKE_FAILED engine; exit 1; }
$PY - $FIRST <<'EOF' || { echo RECOG_SMOKE_FAILED mass; exit 1; }
import json, sys, glob
r = [json.loads(l) for f in glob.glob(f"recognize/{sys.argv[1]}__*.jsonl") for l in open(f)]; m = sum(x["p_A"] + x["p_B"] for x in r) / max(len(r), 1)
print(f"smoke: {len(r)} documents, mean probability on A or B {m:.3f}, top tokens {sorted({x['top'] for x in r})[:8]}"); sys.exit(0 if r and m >= .5 else 1)
EOF
echo RECOG_SMOKE_OK
for M in $MODELS; do run $M && echo "RECOG_OK $M" || echo "RECOG_FAILED $M"; done
echo LANE_RECOG_DONE
