#!/bin/bash
# sk3, ONE card: agent-team pilot and reasoning-budget ladders, generation and scoring (v2 of lane_scaling_20261124.sh, which stays as the test lane).
# usage: lane_scaling_v2_20261124.sh <card>      (never card 1 or 2)
#  phase 1  generation side by side: teams of Qwen 2.5 14B (0.26 of the card) and Qwen 3 14B at four reasoning caps (0.26)
#           each generation is followed at once by its scoring lane (lane_sizes_closed_20261118.sh, 0.45): tag ag1 (13 team sources), tag rb1
#  phase 2  Qwen 3 8B (0.16) and Qwen 3 4B (0.12) at the same reasoning caps, then scoring under tag rb2
# Peak share of the card: 0.90 (two scoring engines). A failed generation is started again up to three times (both generators resume).
# Markers: GEN_OK <which> | GEN_FAILED <which> | LANE_TAG_DONE <tag> | LANE_TAG_FAILED <tag> | SCALING_LANE_DONE
C=$1
case "$C" in ""|1|2) echo "usage: lane_scaling_v2_20261124.sh <card>   (cards 1 and 2 are kept free)"; exit 2;; esac
export HOME=/lfs/skampere3/0/alexspan HF_HOME=/lfs/skampere3/0/shared_hf_cache HF_MODULES_CACHE=/lfs/skampere3/0/alexspan/.hf_modules XDG_CACHE_HOME=/lfs/skampere3/0/alexspan/.cache
export VLLM_CACHE_ROOT=$HOME/.cache/vllm TRITON_CACHE_DIR=$HOME/.cache/triton HF_HUB_OFFLINE=1
export NR_REPO=/lfs/skampere3/0/alexspan/norm-research HF_SHARED=/lfs/skampere3/0/shared_hf_cache
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$C
PY=/lfs/skampere3/0/alexspan/envs/gemma4/bin/python; P=$NR_REPO/methods/taste_decomposition/rung2/pools_ext; cd $P || exit 1
AG=qwen14b; BUD="128 512 2048 8192"
POOLSETS="hashtagwars_verdict bbc homepage patent_outcome so mathse_bounty peer_curation reedsy"
led() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$C | job=lane_scaling_v2 $1 | $2" >> $NR_REPO/gpu_ledger.txt; }
gen_agents() { for try in 1 2 3; do GPU_MEM_UTIL=0.26 $PY generate_agents_20261124.py --model $AG --tasks $POOLSETS > agents_gen_${AG}_try$try.log 2>&1 && return 0; sleep 120; done; return 1; }
gen_think() { for try in 1 2 3; do GPU_MEM_UTIL=$2 $PY generate_think_budget_20261124.py --model $1 --budgets $BUD --tasks $POOLSETS > think_gen_$1_try$try.log 2>&1 && return 0; sleep 120; done; return 1; }
rbsrc() { S=""; for b in $BUD; do S="$S,$1__rb$b"; done; echo ${S#,}; }
AGSRC="agdraft__$AG,agind1__$AG"; for n in 2 4 8 16; do AGSRC="$AGSRC,agind${n}__$AG,agorc${n}__$AG"; done; for n in 2 4 8; do AGSRC="$AGSRC,agref${n}__$AG"; done
echo "=== $(date) lane_scaling_v2 card $C"
led "generation teams $AG + reasoning qwen3_14b" CLAIM
gen_agents & PA=$!
sleep 200                                                # the second engine starts after the first has taken its share
gen_think qwen3_14b 0.26 & PT=$!
SA=""; SR=""; PSA=""; PSR=""
while [ -z "$SA" ] || [ -z "$SR" ]; do
  if [ -z "$SA" ] && ! kill -0 $PA 2>/dev/null; then
    wait $PA; if [ $? = 0 ]; then echo "GEN_OK agents $(date)"; bash lane_sizes_closed_20261118.sh $C ag1 $AGSRC > lane_scaling_ag1.log 2>&1 & PSA=$!; else echo "GEN_FAILED agents $(date)"; fi; SA=1
  fi
  if [ -z "$SR" ] && ! kill -0 $PT 2>/dev/null; then
    wait $PT; if [ $? = 0 ]; then echo "GEN_OK reasoning qwen3_14b $(date)"; bash lane_sizes_closed_20261118.sh $C rb1 $(rbsrc qwen3_14b) > lane_scaling_rb1.log 2>&1 & PSR=$!; else echo "GEN_FAILED reasoning qwen3_14b $(date)"; fi; SR=1
  fi
  sleep 20
done
led "generation teams $AG + reasoning qwen3_14b" RELEASE
[ -n "$PSA" ] && { wait $PSA; tail -1 lane_scaling_ag1.log; }
[ -n "$PSR" ] && { wait $PSR; tail -1 lane_scaling_rb1.log; }
echo "=== $(date) phase 2: reasoning qwen3_8b and qwen3_4b"
led "generation reasoning qwen3_8b + qwen3_4b" CLAIM
gen_think qwen3_8b 0.16 & P8=$!
sleep 200
gen_think qwen3_4b 0.12 & P4=$!
wait $P8; E8=$?; wait $P4; E4=$?
led "generation reasoning qwen3_8b + qwen3_4b" RELEASE
SRC2=""; [ $E8 = 0 ] && { echo "GEN_OK reasoning qwen3_8b $(date)"; SRC2="$(rbsrc qwen3_8b)"; } || echo "GEN_FAILED reasoning qwen3_8b $(date)"
[ $E4 = 0 ] && { echo "GEN_OK reasoning qwen3_4b $(date)"; SRC2="${SRC2:+$SRC2,}$(rbsrc qwen3_4b)"; } || echo "GEN_FAILED reasoning qwen3_4b $(date)"
[ -n "$SRC2" ] && { bash lane_sizes_closed_20261118.sh $C rb2 $SRC2 > lane_scaling_rb2.log 2>&1; tail -1 lane_scaling_rb2.log; }
echo "SCALING_LANE_DONE $(date)"
