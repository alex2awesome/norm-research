#!/bin/bash
# RUNG 2 E1 scoring queue on sk2 GPU 3: waits for the generation queue, then bank (Gemma-4-31B) and dense (LoRA) passes per cell.
export HOME=/lfs/skampere2/0/alexspan
export NR_REPO=$HOME/norm-research
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3
export HF_HUB_OFFLINE=1 HF_HUB_CACHE=/lfs/skampere2/0/shared_hf_cache
cd $NR_REPO/methods/taste_decomposition/rung2
PYG=$HOME/envs/gemma4/bin/python; PYD=${PYD:-$HOME/envs/nemotron_external_eval_v2/bin/python}
TOTAL=143771
log() { echo "=== $(date) $*" >> rung2_e1_score_queue_sk2.log; }
freemb() { nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$1==3 {print '"$TOTAL"'-$2}'; }
waitfree() { n=0; while [ "$(freemb)" -lt "$1" ] && [ $n -lt 2880 ]; do sleep 60; n=$((n+1)); done; }
n=0; while ! grep -q QUEUE_DONE rung2_e1_queue_sk2.log 2>/dev/null && [ $n -lt 1440 ]; do sleep 60; n=$((n+1)); done
for c in jokes mathse; do
  waitfree 120000; log "START bank $c free=$(freemb)"; $PYG rung2_score_bank_e1.py --cell $c --util 0.80 > rung2_e1_bank_$c.log 2>&1 || { log "bank $c failed; retry util .88 seqs 64"; $PYG rung2_score_bank_e1.py --cell $c --util 0.88 --max-num-seqs 64 > rung2_e1_bank_${c}_retry.log 2>&1; }; log "END bank $c rc=$?"
done
for c in jokes mathse; do
  waitfree 60000; log "START dense $c free=$(freemb)"; $PYD rung2_dense_score_e1.py --cell $c > rung2_e1_dense_$c.log 2>&1; log "END dense $c rc=$?"
done
log "SCORE_QUEUE_DONE"
