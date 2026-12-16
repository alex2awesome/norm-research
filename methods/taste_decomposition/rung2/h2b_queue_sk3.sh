#!/bin/bash
# H2b experiment 1 queue on sk3 GPU 6 (squeezed next to the VLM trainer): base vs post-trained pairs.
export HOME=/lfs/skampere3/0/alexspan
export PATH=$HOME/.npm-global/bin:$PATH
export NR_REPO=$HOME/norm-research
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=6
cd $NR_REPO/methods/taste_decomposition/rung2
C=/lfs/skampere3/0/shared_hf_cache
PY=$HOME/envs/gemma4/bin/python
run() {  # judge style model
  echo "=== $(date) START $1" >> h2b_queue_sk3.log
  $PY h2b_gepa_judge.py --judge $1 --style $2 --model-path $3 --cells peer,nc,cw --rounds 3 \
      --util ${H2B_UTIL:-0.18} --max-num-seqs 16 --eager > h2b_parts/$1.log 2>&1
  echo "=== $(date) END $1 rc=$?" >> h2b_queue_sk3.log
}
mkdir -p h2b_parts
run gemma3_12b_pt base $C/models--google--gemma-3-12b-pt
run gemma3_12b_it  chat $C/models--google--gemma-3-12b-it
run llama8b_base   base $C/models--meta-llama--Llama-3.1-8B
run llama8b_it     chat $C/models--meta-llama--Llama-3.1-8B-Instruct
echo "=== $(date) QUEUE_DONE" >> h2b_queue_sk3.log
