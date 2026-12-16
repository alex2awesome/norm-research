#!/bin/bash
# sk3, 2026-11-20. Relational criteria, two more tasks (relational_build_v2_20261120.py): judge Gemma 4 31B on peer_verdict (22,176 jobs) and
# cw_community (126,144 jobs). Memory x time: 84.5 GB (util .45) on one card, about 30 to 45 minutes in all (the pilot ran ~100,000 jobs in ~17 min).
# Only cards with NO compute process; never cards 1 or 2. Markers: REL_OK|REL_FAILED <cell>, REL_LANE2_DONE
export HOME=/lfs/skampere3/0/alexspan HF_HOME=/lfs/skampere3/0/shared_hf_cache HF_MODULES_CACHE=/lfs/skampere3/0/alexspan/.hf_modules XDG_CACHE_HOME=/lfs/skampere3/0/alexspan/.cache
export VLLM_CACHE_ROOT=$HOME/.cache/vllm TRITON_CACHE_DIR=$HOME/.cache/triton HF_HUB_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export HF_HUB_CACHE=/lfs/skampere3/0/shared_hf_cache GEMMA4_PATH=/lfs/skampere3/0/shared_hf_cache/models--google--gemma-4-31b-it
cd /lfs/skampere3/0/alexspan/norm-research/methods/taste_decomposition/residual_battery/relational || exit 1
PY=/lfs/skampere3/0/alexspan/envs/gemma4/bin/python
empty() {
  U=$(timeout 25 nvidia-smi --query-gpu=uuid --format=csv,noheader -i $1 2>/dev/null); [ -n "$U" ] || return 1
  timeout 25 nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | grep -q "$U" && return 1
  F=$(timeout 25 nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits -i $1 | awk -F, '{print $2-$1}'); [ "${F:-0}" -ge $2 ]; }
card() { for i in $(seq 720); do for c in 4 6 3 0 5 7; do f=/tmp/alexspan_claim_$c; if [ -f $f ] && [ $(( $(date +%s) - $(stat -c %Y $f) )) -lt 150 ]; then continue; fi
           if empty $c $1; then touch $f; echo $c; return 0; fi; done; sleep 60; done; return 1; }
for C in peer_verdict cw_community; do
  [ -f jobs_$C.ready ] || { echo "REL_SKIP $C no jobs"; continue; }
  grep -q "^JUDGE_DONE" judge_$C.log 2>/dev/null && { echo "REL_OK $C (done before)"; continue; }
  for t in 1 2 3 4; do G=$(card 84500) || break; echo "=== $(date) $C try $t card $G" >> judge_$C.log; echo "$(date +%H:%M:%S) $C card $G try $t"
    CUDA_VISIBLE_DEVICES=$G timeout 4h $PY judge_jobs.py --jobs jobs_$C.jsonl --out scores_$C.jsonl --util .45 >> judge_$C.log 2>&1 && break; sleep 90; done
  grep -q "^JUDGE_DONE" judge_$C.log && echo "REL_OK $C $(date)" || echo "REL_FAILED $C $(date)"
done
echo "REL_LANE2_DONE $(date)"
