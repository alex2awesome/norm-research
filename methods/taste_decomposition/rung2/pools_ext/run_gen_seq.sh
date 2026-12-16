#!/bin/bash
# usage: run_gen_seq.sh <card> <util> <poolset> [poolset ...]   (sk3)  both generator families, one engine at a time
# <util> is this engine's OWN share of the card (vLLM needs that much FREE at start-up).
CARD=$1; export GPU_MEM_UTIL=$2; shift 2
cd /lfs/skampere3/0/alexspan/norm-research/methods/taste_decomposition/rung2/pools_ext
for F in qwen14b phi4; do ./run_gen_v1.sh $F $CARD "$@"; done
echo "GEN_SEQ_DONE $* $(date)"
