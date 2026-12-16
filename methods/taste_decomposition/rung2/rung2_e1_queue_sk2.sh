#!/bin/bash
# RUNG 2 E1 generation queue on sk2 GPU 3: jokes x 3 families, then Math.SE x 3 families once the bodies file lands.
export HOME=/lfs/skampere2/0/alexspan
export NR_REPO=$HOME/norm-research
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3 GPU_MEM_UTIL=0.45
cd $NR_REPO/methods/taste_decomposition/rung2
PY=$HOME/envs/gemma4/bin/python
log() { echo "=== $(date) $*" >> rung2_e1_queue_sk2.log; }
for fam in llama8b qwen14b phi4; do log "START jokes $fam"; $PY rung2_generate_pools.py --cell jokes --family $fam > rung2_e1_gen_jokes_$fam.log 2>&1; log "END jokes $fam rc=$?"; done
n=0; while [ ! -s rung2_mathse_bodies.json ] && [ $n -lt 720 ]; do sleep 60; n=$((n+1)); done
[ -s rung2_mathse_bodies.json ] || { log "NO BODIES after 12h; skipping mathse"; exit 0; }
for fam in llama8b qwen14b phi4; do log "START mathse $fam"; $PY rung2_generate_pools.py --cell mathse --family $fam > rung2_e1_gen_mathse_$fam.log 2>&1; log "END mathse $fam rc=$?"; done
log "QUEUE_DONE"
