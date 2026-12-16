#!/bin/bash
# sk3, ONE card: the agent-team and reasoning-budget experiments of 2026-11-24 on ALL tasks that share the generation layout
# (2026-11-24: these experiments scaled across all tasks instead of samples).
# Last night: nine tasks (eight prompt sets). Here: the other 21 tasks (17 prompt sets + the task peer_curation, whose texts exist), and
# stories for teams. Same design: first 50 prompts; teams of Qwen 2.5 14B (13 sources); Qwen 3 14B, 8B and 4B with thinking off and with
# reasoning capped at 128, 512, 2,048 and 8,192 tokens, six instruction conditions.
# RULE FIXED BEFORE THESE TEXTS EXIST: "long-form" = answer limit of 1,200 tokens or more (gen_spec.maxtok), the split found post hoc on the
# nine tasks. By that rule the new long-form tasks are aops_curation, press_verdict, nc_responded, nc_outcome, nc_agree, nc_cosign, so_bounty,
# mathse_accepted_verdict, cw_wigleaf_curation, kindle_scout, law_se and compet_editorial (12); the other nine are short.
# usage: lane_scaling_all_20261124.sh <card>      (never card 1 or 2)
#  generation, side by side (0.88 of the card): teams (0.36), Qwen 3 14B (0.24), 8B (0.16), 4B (0.12); each is tried up to three times
#  scoring workers (0.45 each, judge bank then dense, one unit of tasks at a time, units claimed by mkdir so two workers never share one):
#    R1  tag rb3 (15 reasoning sources)  starts when the three Qwen 3 generators are done and the card has room
#    A1  tag ag2 (13 team sources)       starts when the team generator is done and the card has room
#    R2  tag rb3, units in reverse order starts when A1 is done, to help R1
# Markers: GEN_OK <which> | GEN_FAILED <which> | UNIT_OK / UNIT_FAILED <tag> <tasks> | SCALING_ALL_LANE_DONE
C=$1
case "$C" in ""|1|2) echo "usage: lane_scaling_all_20261124.sh <card>   (cards 1 and 2 are kept free)"; exit 2;; esac
export HOME=/lfs/skampere3/0/alexspan HF_HOME=/lfs/skampere3/0/shared_hf_cache HF_MODULES_CACHE=/lfs/skampere3/0/alexspan/.hf_modules XDG_CACHE_HOME=/lfs/skampere3/0/alexspan/.cache
export VLLM_CACHE_ROOT=$HOME/.cache/vllm TRITON_CACHE_DIR=$HOME/.cache/triton HF_HUB_OFFLINE=1
export NR_REPO=/lfs/skampere3/0/alexspan/norm-research HF_SHARED=/lfs/skampere3/0/shared_hf_cache
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$C
PY=/lfs/skampere3/0/alexspan/envs/gemma4/bin/python; PYD=/lfs/skampere3/0/alexspan/envs/ai_usage/bin/python
P=$NR_REPO/methods/taste_decomposition/rung2/pools_ext; cd $P || exit 1
AG=qwen14b; BUD="128 512 2048 8192"; TAG_R=rb3; TAG_A=ag2
NEWPS="tweets si chandra_humor chandra_cw rr_blurb peer_verdict peer_revealed compet_editorial code_v3 law_se so_bounty mathse_accepted aops_curation nc_responded press_verdict wigleaf kindle"
UNITS_R=("journalism_tweets" "si_v2" "chandra_humor_v2" "chandra_cw_v2" "rr_community" "peer_verdict" "peer_revealed" "peer_curation" "compet_editorial" "code_v3" "law_se"
         "so_bounty_baseonly so_bounty" "mathse_accepted_verdict" "aops_curation" "nc_responded nc_outcome nc_agree nc_cosign" "press_verdict" "cw_wigleaf_curation" "kindle_scout")
UNITS_A=("${UNITS_R[@]}" "reedsy_contest")
SRC_R=""; for m in qwen3_14b qwen3_8b qwen3_4b; do SRC_R="$SRC_R,$m"; for b in $BUD; do SRC_R="$SRC_R,${m}__rb$b"; done; done; SRC_R=${SRC_R#,}
SRC_A="agdraft__$AG,agind1__$AG"; for n in 2 4 8 16; do SRC_A="$SRC_A,agind${n}__$AG,agorc${n}__$AG"; done; for n in 2 4 8; do SRC_A="$SRC_A,agref${n}__$AG"; done
mkdir -p claims_scaling
led() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$C | job=lane_scaling_all $1 | $2" >> $NR_REPO/gpu_ledger.txt; }
gen_agents() { for try in 1 2 3; do GPU_MEM_UTIL=0.36 $PY generate_agents_20261124.py --model $AG --tasks $NEWPS reedsy --cap-n reedsy=8 kindle=8 > agents_all_${AG}_try$try.log 2>&1 && return 0; sleep 120; done; return 1; }
gen_think() { for try in 1 2 3; do GPU_MEM_UTIL=$2 $PY generate_think_budget_20261124.py --model $1 --with-off --budgets $BUD --tasks $NEWPS > think_all_$1_try$try.log 2>&1 && return 0; sleep 120; done; return 1; }
score_worker() {   # <tag> <sources> <fwd|rev> <name>: claim a unit, judge its tasks in order (a base block before the tasks that reuse it), then dense
  local TAG=$1 SRC=$2 ORD=$3 NAME=$4 U T K BAD i; local -a US
  if [ "$TAG" = "$TAG_A" ]; then US=("${UNITS_A[@]}"); else US=("${UNITS_R[@]}"); fi
  if [ "$ORD" = rev ]; then local -a RV=(); for ((i=${#US[@]}-1; i>=0; i--)); do RV+=("${US[$i]}"); done; US=("${RV[@]}"); fi
  for U in "${US[@]}"; do
    K="claims_scaling/${TAG}__${U// /+}"; mkdir "$K" 2>/dev/null || continue
    echo "$(date) $NAME claims [$U] $TAG"
    bash run_bank_retry.sh $C .45 $TAG $SRC $U >> score_${TAG}_$NAME.log 2>&1
    BAD=""
    for T in $U; do
      [ -f bank_scores_${T}__$TAG.npz ] || BAD="$BAD $T(bank)"
      case $T in *_baseonly) continue;; esac
      if [ ! -f dense_scores_${T}__$TAG.csv ]; then
        echo "=== $(date) dense $T $TAG" >> score_${TAG}_$NAME.log
        HF_HUB_CACHE=/lfs/skampere3/0/shared_hf_cache AOPS_DENSE=runs/aops_same_approach_dense_llama8b/full_subset_1_0/best_model $PYD dense_score_ext.py --task $T --sources $SRC --tag $TAG >> score_${TAG}_$NAME.log 2>&1
      fi
      [ -f dense_scores_${T}__$TAG.csv ] || BAD="$BAD $T(dense)"
    done
    [ -z "$BAD" ] && echo "UNIT_OK $TAG [$U] $(date)" || echo "UNIT_FAILED $TAG [$U]:$BAD $(date)"
  done
  echo "WORKER_DONE $NAME $TAG $(date)"
}
alive() { [ -n "$1" ] && kill -0 $1 2>/dev/null; }
echo "=== $(date) lane_scaling_all card $C"
led "generation teams $AG + reasoning qwen3 14b/8b/4b (17 prompt sets + stories for teams)" CLAIM
gen_agents & PA=$!
sleep 200; gen_think qwen3_14b 0.24 & P14=$!
sleep 200; gen_think qwen3_8b 0.16 & P8=$!
sleep 200; gen_think qwen3_4b 0.12 & P4=$!
PR1=""; PA1=""; PR2=""; SA=""; S14=""; S8=""; S4=""
while :; do
  if [ -z "$SA" ]  && ! alive $PA;  then wait $PA;  [ $? = 0 ] && echo "GEN_OK agents $(date)" || echo "GEN_FAILED agents $(date)"; SA=1; fi
  if [ -z "$S14" ] && ! alive $P14; then wait $P14; [ $? = 0 ] && echo "GEN_OK reasoning qwen3_14b $(date)" || echo "GEN_FAILED reasoning qwen3_14b $(date)"; S14=1; fi
  if [ -z "$S8" ]  && ! alive $P8;  then wait $P8;  [ $? = 0 ] && echo "GEN_OK reasoning qwen3_8b $(date)" || echo "GEN_FAILED reasoning qwen3_8b $(date)"; S8=1; fi
  if [ -z "$S4" ]  && ! alive $P4;  then wait $P4;  [ $? = 0 ] && echo "GEN_OK reasoning qwen3_4b $(date)" || echo "GEN_FAILED reasoning qwen3_4b $(date)"; S4=1; fi
  L=0; [ -z "$SA" ] && L=$((L+36)); [ -z "$S14" ] && L=$((L+24)); [ -z "$S8" ] && L=$((L+16)); [ -z "$S4" ] && L=$((L+12))
  for w in $PR1 $PA1 $PR2; do alive $w && L=$((L+45)); done
  Q3=""; [ -n "$S14" ] && [ -n "$S8" ] && [ -n "$S4" ] && Q3=1
  if [ -z "$PR1" ] && [ -n "$Q3" ] && [ $((L+45)) -le 92 ]; then score_worker $TAG_R $SRC_R fwd R1 & PR1=$!; echo "$(date) worker R1 started (card share then $((L+45))%)"; sleep 240; continue; fi
  if [ -z "$PA1" ] && [ -n "$SA" ] && [ $((L+45)) -le 92 ]; then score_worker $TAG_A $SRC_A fwd A1 & PA1=$!; echo "$(date) worker A1 started (card share then $((L+45))%)"; sleep 240; continue; fi
  if [ -z "$PR2" ] && [ -n "$PR1" ] && alive $PR1 && [ -n "$PA1" ] && ! alive $PA1 && [ $((L+45)) -le 92 ]; then score_worker $TAG_R $SRC_R rev R2 & PR2=$!; echo "$(date) worker R2 started (card share then $((L+45))%)"; sleep 240; continue; fi
  if [ -n "$PR1" ] && ! alive $PR1 && [ -n "$PA1" ] && ! alive $PA1 && ! alive $PR2; then break; fi
  sleep 30
done
led "generation + scoring" RELEASE
echo "SCALING_ALL_LANE_DONE $(date)"
