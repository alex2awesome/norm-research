#!/bin/bash
# H2b experiment 2 queue on sk2 GPU 3: prompts optimized for DIFFERENT post-trained judges.
# Each judge waits until GPU 3 has enough free memory (stacks behind the rung-2 generation).
export HOME=/lfs/skampere2/0/alexspan
export PATH=$HOME/.npm-global/bin:$PATH
export NR_REPO=$HOME/norm-research
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3
cd $NR_REPO/methods/taste_decomposition/rung2
C=/lfs/skampere2/0/shared_hf_cache; A=$HOME/.cache/huggingface/hub
PY=$HOME/envs/gemma4/bin/python
TOTAL=143771
log() { echo "=== $(date) $*" >> h2b_queue_sk2.log; }
freemb() { nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$1==3 {print '"$TOTAL"'-$2}'; }
run() {  # judge style model need_mb extra...   (GPU 3 must be essentially free: judges run one at a time at util .85)
  j=$1; s=$2; m=$3; need=$4; shift 4
  n=0; while [ "$(freemb)" -lt 120000 ] && [ $n -lt 2880 ]; do sleep 60; n=$((n+1)); done
  log "START $j free=$(freemb)MB util=0.85"
  $PY h2b_gepa_judge.py --judge $j --style $s --model-path $m --cells peer,nc,cw --rounds 3 --util 0.85 --max-num-seqs 32 "$@" > h2b_parts/$j.log 2>&1 || { log "$j failed; retry eager"; $PY h2b_gepa_judge.py --judge $j --style $s --model-path $m --cells peer,nc,cw --rounds 3 --util 0.85 --max-num-seqs 32 --eager "$@" > h2b_parts/${j}_retry.log 2>&1; }
  log "END $j rc=$?"
}
mkdir -p h2b_parts
n=0; while ! grep -q SCORE_QUEUE_DONE rung2_e1_score_queue_sk2.log 2>/dev/null && [ $n -lt 2880 ]; do sleep 60; n=$((n+1)); done
run gemma4_31b   chat $C/models--google--gemma-4-31b-it/snapshots/3548789868c5356dbf307c98e6f609007b82b3eb 92000
run qwen25_32b   chat $A/models--Qwen--Qwen2.5-32B-Instruct                 92000
run phi4         chat $C/models--microsoft--phi-4                          46000
run mistral24b   chat $A/models--mistralai--Mistral-Small-24B-Instruct-2501 72000 --mistral
log "QUEUE_DONE"
