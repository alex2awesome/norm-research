#!/bin/bash
# sk3: agent-team pilot (generate_agents_20261124.py) and reasoning-budget ladder (generate_think_budget_20261124.py) on ONE card.
# usage: lane_scaling_20261124.sh <card> test|full     (never card 1 or 2)
#   test  two prompts of pool sets bbc and so, one after the other; nothing is scored; outputs carry the suffix _test
#   full  both generations side by side on the card (0.28 of the card each), then scoring one tag after the other with
#         lane_sizes_closed_20261118.sh (judge + dense at 0.45): tag ag1 = the 12 agent sources, tag rb1 = the reasoning sources
# Models: AG_MODEL (default qwen14b) for the teams, RB_MODEL (default qwen3_14b) and RB_BUDGETS (default "128 512 2048 8192") for reasoning.
# Markers: SCALING_GEN_DONE | SCALING_GEN_FAILED <which> | LANE_TAG_DONE <tag> | SCALING_LANE_DONE
C=$1; MODE=${2:-full}
case "$C" in ""|1|2) echo "usage: lane_scaling_20261124.sh <card> test|full   (cards 1 and 2 are kept free)"; exit 2;; esac
export HOME=/lfs/skampere3/0/alexspan HF_HOME=/lfs/skampere3/0/shared_hf_cache HF_MODULES_CACHE=/lfs/skampere3/0/alexspan/.hf_modules XDG_CACHE_HOME=/lfs/skampere3/0/alexspan/.cache
export VLLM_CACHE_ROOT=$HOME/.cache/vllm TRITON_CACHE_DIR=$HOME/.cache/triton HF_HUB_OFFLINE=1
export NR_REPO=/lfs/skampere3/0/alexspan/norm-research HF_SHARED=/lfs/skampere3/0/shared_hf_cache
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$C GPU_MEM_UTIL=0.28
PY=/lfs/skampere3/0/alexspan/envs/gemma4/bin/python; P=$NR_REPO/methods/taste_decomposition/rung2/pools_ext; cd $P || exit 1
AG=${AG_MODEL:-qwen14b}; RB=${RB_MODEL:-qwen3_14b}; BUD=${RB_BUDGETS:-128 512 2048 8192}
POOLSETS="hashtagwars_verdict bbc homepage patent_outcome so mathse_bounty peer_curation reedsy"
echo "=== $(date) lane_scaling card $C mode $MODE teams $AG reasoning $RB budgets $BUD"
if [ "$MODE" = test ]; then
  $PY generate_agents_20261124.py --model $AG --tasks bbc so --test > agents_gen_${AG}_test.log 2>&1; echo "agents test exit $?"
  $PY generate_think_budget_20261124.py --model $RB --budgets 128 2048 --tasks bbc so --test > think_gen_${RB}_test.log 2>&1; echo "think test exit $?"
  echo "SCALING_TEST_DONE $(date)"; exit 0
fi
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$C | job=lane_scaling generation $AG teams + $RB reasoning | CLAIM" >> $NR_REPO/gpu_ledger.txt
$PY generate_agents_20261124.py --model $AG --tasks $POOLSETS > agents_gen_${AG}.log 2>&1 & P1=$!
sleep 240                                                # the second engine starts after the first has taken its share
$PY generate_think_budget_20261124.py --model $RB --budgets $BUD --tasks $POOLSETS > think_gen_${RB}.log 2>&1 & P2=$!
wait $P1; E1=$?; wait $P2; E2=$?
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$C | job=lane_scaling generation $AG teams + $RB reasoning | RELEASE" >> $NR_REPO/gpu_ledger.txt
[ $E1 = 0 ] || echo "SCALING_GEN_FAILED agents (exit $E1, see agents_gen_${AG}.log)"
[ $E2 = 0 ] || echo "SCALING_GEN_FAILED reasoning (exit $E2, see think_gen_${RB}.log)"
echo "SCALING_GEN_DONE $(date)"
AGSRC="agdraft__$AG"; for n in 2 4 8 16; do AGSRC="$AGSRC,agind${n}__$AG,agorc${n}__$AG"; done; for n in 2 4 8; do AGSRC="$AGSRC,agref${n}__$AG"; done
RBSRC=""; for b in $BUD; do RBSRC="$RBSRC,${RB}__rb$b"; done; RBSRC=${RBSRC#,}
[ $E1 = 0 ] && bash lane_sizes_closed_20261118.sh $C ag1 $AGSRC
[ $E2 = 0 ] && bash lane_sizes_closed_20261118.sh $C rb1 $RBSRC
echo "SCALING_LANE_DONE $(date)"
