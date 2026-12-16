#!/bin/bash
# sk3, ONE card: the three generator-scaling experiments on the five FIRST-WAVE pool tasks (t2_first5.py; notes_first5_port_20261125.md),
# so that the scaling readouts cover all 35 tasks. NOT LAUNCHED as of 2026-11-25.
#   prompt sets  jokes (jokes_community, jokes_removal_v2), mathse (mathse_vote_score), wp_stories (cw_community, wp_award); first 50 prompts
#   rb5   reasoning budgets: Qwen 3 14B / 8B / 4B, thinking off and capped at 128, 512, 2,048, 8,192 tokens (15 sources), six conditions
#   ag5   agent teams of Qwen 2.5 14B (13 sources), as lane_scaling_all_20261124.sh
#   osf5  generator size ladder: the 11 open families of lane_sizes_all_20261125.sh, plus the first-wave Qwen 2.5 14B texts (12 sources)
#   then judge bank (run_bank_retry.sh) + dense model (dense_score_ext.py) per task and tag, as the three templates do.
# usage: nohup bash lane_first5_20261125.sh <card> [cap] > lane_first5.log 2>&1 &      (never card 1 or 2)
#   cap = the most of the card (percent of TOTAL memory) this lane holds at once; default 50, to stack beside a co-tenant. A step starts only
#   when it fits under the cap AND nvidia-smi shows its share (+10 GB) free. One judge worker takes 45, so at cap 50 the judge runs one task
#   at a time; at cap 92 (a card of its own) two workers run side by side and the four 2026-11-24 generators start together (0.88).
#   The two 70B-class families (share 84) start only when nothing else of this lane runs and the card has 166 GB free; if that has not
#   happened FIRST5_BIG_WAIT_H hours (default 6) after everything else is done, they are skipped (GEN_SKIPPED) and osf5 is judged without them.
#   FIRST5_WITHOUT_MATHSE=1 drops Math.SE when pools_mathse.json cannot be built (rung2_mathse_bodies.json missing); default: stop.
# Markers: PREFLIGHT_OK | PREFLIGHT_FAILED <why> | GEN_OK <which> | GEN_FAILED <which> | GEN_SKIPPED <family> | READY <tag>
#          UNIT_OK <tag> <task> | UNIT_FAILED <tag> <task>: bank/dense | WORKER_DONE <name> | FIRST5_LANE_DONE
# No repetition penalty anywhere (the generators set temperature, top_p 0.95, max_tokens and seed only).
C=$1; CAP=${2:-50}
case "$C" in ""|1|2) echo "usage: lane_first5_20261125.sh <card> [cap]   (cards 1 and 2 are kept free)"; exit 2;; esac
case "$CAP" in ""|*[!0-9]*) echo "cap is a whole percent of the card, 45 to 92"; exit 2;; esac
{ [ "$CAP" -ge 45 ] && [ "$CAP" -le 92 ]; } || { echo "cap is a whole percent of the card, 45 to 92 (one judge worker alone takes 45)"; exit 2; }
export HOME=/lfs/skampere3/0/alexspan HF_HOME=/lfs/skampere3/0/shared_hf_cache HF_MODULES_CACHE=/lfs/skampere3/0/alexspan/.hf_modules XDG_CACHE_HOME=/lfs/skampere3/0/alexspan/.cache
export VLLM_CACHE_ROOT=$HOME/.cache/vllm TRITON_CACHE_DIR=$HOME/.cache/triton HF_HUB_OFFLINE=1
export NR_REPO=/lfs/skampere3/0/alexspan/norm-research HF_SHARED=/lfs/skampere3/0/shared_hf_cache
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$C
PY=/lfs/skampere3/0/alexspan/envs/gemma4/bin/python; PYD=/lfs/skampere3/0/alexspan/envs/ai_usage/bin/python
P=$NR_REPO/methods/taste_decomposition/rung2/pools_ext; cd $P || exit 1
AG=qwen14b; BUD="128 512 2048 8192"; PS="jokes mathse wp_stories"; TAGS_ORDER="ag5 rb5 osf5"
UNITS=("cw_community" "jokes_community" "mathse_vote_score" "jokes_removal_v2" "wp_award")     # largest judge load first (prompts per tag: 632k, 475k, 314k, 212k, 203k for rb5)
# size ladder, smallest first; share = percent of the whole card for the generation engine (lane_sizes_all_20261125.sh)
FAMS=("llama1b 12" "llama3b 14" "qwen3b 14" "gemma4b 16" "qwen7b 20" "llama8bi 20" "gemma12b 26" "gemma27b 36" "qwen32b 42" "llama70b 84" "qwen72b 84")
SRC_R=""; for m in qwen3_14b qwen3_8b qwen3_4b; do SRC_R="$SRC_R,$m"; for b in $BUD; do SRC_R="$SRC_R,${m}__rb$b"; done; done; SRC_R=${SRC_R#,}
SRC_A="agdraft__$AG,agind1__$AG"; for n in 2 4 8 16; do SRC_A="$SRC_A,agind${n}__$AG,agorc${n}__$AG"; done; for n in 2 4 8; do SRC_A="$SRC_A,agref${n}__$AG"; done
SRC_S="qwen14b"; for f in "${FAMS[@]}"; do set -- $f; SRC_S="$SRC_S,$1"; done
src_of() { case $1 in rb5) echo $SRC_R;; ag5) echo $SRC_A;; osf5) echo $SRC_S;; esac; }
RUN=$(date +%Y%m%dT%H%M%S); CL=claims_first5/$RUN; ST=first5_state/$RUN; mkdir -p $CL $ST       # per run, so a rerun re-claims (finished files are skipped)
BIG_WAIT=$(( ${FIRST5_BIG_WAIT_H:-6} * 3600 ))
led() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$C | job=lane_first5 $1 | $2" >> $NR_REPO/gpu_ledger.txt; }
rows() { $PY -c "import csv, sys; csv.field_size_limit(10 ** 9); print(sum(1 for _ in csv.DictReader(open(sys.argv[1]))))" "$1" 2>/dev/null || echo 0; }
mem() { timeout 25 nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i $C 2>/dev/null | awk -F, -v w=$1 '{print (w == "total") ? int($1/1024) : int(($1-$2)/1024)}'; }
alive() { [ -n "$1" ] && kill -0 $1 2>/dev/null; }
echo "=== $(date) lane_first5 card $C cap $CAP% run $RUN"

# ------------------------------------------------------------------ preflight (CPU; nothing is claimed before it passes)
TOTAL=$(mem total); [ -n "$TOTAL" ] && [ "$TOTAL" -gt 0 ] || { echo "PREFLIGHT_FAILED nvidia-smi gives no memory total for card $C"; exit 1; }
for X in jokes wp_stories; do [ -f pools_$X.json ] || { echo "PREFLIGHT_FAILED pools_$X.json missing (rsync it from the laptop)"; exit 1; }; done
if [ ! -f pools_mathse.json ]; then
  if $PY build_pools2.py mathse > preflight_first5_pools_mathse.log 2>&1; then echo "pools_mathse.json built here: $(tail -1 preflight_first5_pools_mathse.log)"
  elif [ "${FIRST5_WITHOUT_MATHSE:-0}" = 1 ]; then
    echo "MATHSE_LEFT_OUT: pools_mathse.json cannot be built ($(tail -1 preflight_first5_pools_mathse.log | cut -c1-160))"
    PS="jokes wp_stories"; UNITS=("cw_community" "jokes_community" "jokes_removal_v2" "wp_award")
  else
    echo "PREFLIGHT_FAILED pools_mathse.json cannot be built: $(tail -1 preflight_first5_pools_mathse.log | cut -c1-200)"; exit 1
  fi
fi
NPS=$(echo $PS | wc -w)
$PY t2_first5.py gen > preflight_first5_gen.log 2>&1 && [ "$(grep -c 'identical to the first-wave' preflight_first5_gen.log)" -ge "$NPS" ] \
  || { echo "PREFLIGHT_FAILED generation prompts differ from the first-wave generators' (preflight_first5_gen.log)"; exit 1; }
: > preflight_first5_build.log
for T in "${UNITS[@]}"; do
  $PY score_bank_ext.py --task $T --sources qwen14b --tag first5check --build-only >> preflight_first5_build.log 2>&1 \
    || { echo "PREFLIGHT_FAILED judge prompts of $T do not build (preflight_first5_build.log)"; exit 1; }
  HF_HUB_CACHE=$HF_SHARED $PYD dense_score_ext.py --task $T --sources qwen14b --tag first5check --dry >> preflight_first5_build.log 2>&1 \
    || { echo "PREFLIGHT_FAILED dense items of $T do not load (preflight_first5_build.log)"; exit 1; }
done
MISS=""
while read T D; do [ -n "$(ls -A $NR_REPO/$D 2>/dev/null)" ] || MISS="$MISS $T($D)"; done < <($PY -c "
import tasks2 as T2
for t in ('cw_community', 'jokes_community', 'mathse_vote_score', 'jokes_removal_v2', 'wp_award'):
    d = T2.get(t)['dense'][0]
    for x in (d if isinstance(d, (list, tuple)) else [d]):
        print(t, x)" 2>/dev/null)
[ -n "$MISS" ] && echo "PREFLIGHT_WARNING dense model directory missing or empty:$MISS (the judge runs; dense fails for these tasks until the adapter is copied here, then rerun)"
echo "PREFLIGHT_OK $(date) prompt sets: $PS; tasks: ${UNITS[*]}; card total ${TOTAL} GB"

# ------------------------------------------------------------------ steps
# step i: name JOB[i], share SHR[i] (percent of the card), state STA[i] ("" / run / done), pid JPID[i], predecessor AFT[i] (-1 = none)
JOB=(teams q14 q8 q4); SHR=(36 24 16 12); AFT=(-1 -1 -1 -1)
for f in "${FAMS[@]}"; do set -- $f; AFT+=($(( ${#JOB[@]} > 4 ? ${#JOB[@]} - 1 : -1 ))); JOB+=("fam_$1"); SHR+=($2); done     # families one at a time, in order
NJ=${#JOB[@]}; STA=(); JPID=(); for ((i=0; i<NJ; i++)); do STA[$i]=""; JPID[$i]=""; done
FAMI=$(seq 4 $((NJ-1)))
gen_job() {   # <step index>: one generation step, up to three tries; return 0 = finished
  local J=${JOB[$1]} U=${SHR[$1]} try M F
  case $J in
    teams) for try in 1 2 3; do GPU_MEM_UTIL=0.$U $PY generate_agents_20261124.py --model $AG --tasks $PS > agents_first5_${AG}_try$try.log 2>&1 && return 0; sleep 120; done; return 1;;
    q14|q8|q4) M=qwen3_${J#q}b
      for try in 1 2 3; do GPU_MEM_UTIL=0.$U $PY generate_think_budget_20261124.py --model $M --with-off --budgets $BUD --tasks $PS > think_first5_${M}_try$try.log 2>&1 && return 0; sleep 120; done; return 1;;
    fam_*) F=${J#fam_}
      for try in 1 2 3; do GPU_MEM_UTIL=0.$U bash ./run_gen_sizes.sh $F $C 50 $PS > gen_sizes_first5_${F}_try$try.log 2>&1
        grep -q "^FAILED $F" gen_sizes_first5_${F}_try$try.log || return 0; sleep 120; done; return 1;;
  esac
}
report() {    # <step index> <rc>
  local J=${JOB[$1]} RC=$2 F X SHORT
  case $J in
    teams) [ $RC = 0 ] && echo "GEN_OK teams $AG $(date)" || echo "GEN_FAILED teams $AG $(date)";;
    q*) [ $RC = 0 ] && echo "GEN_OK reasoning qwen3_${J#q}b $(date)" || echo "GEN_FAILED reasoning qwen3_${J#q}b $(date)";;
    fam_*) F=${J#fam_}; SHORT=""; for X in $PS; do [ "$(rows candidates_${X}_$F.csv)" -ge 280 ] || SHORT="$SHORT $X($(rows candidates_${X}_$F.csv))"; done
      [ -z "$SHORT" ] && echo "GEN_OK $F $(date)" || echo "GEN_FAILED $F:$SHORT $(date)";;
  esac
}
judge_worker() {   # <name>: take the first unclaimed (tag, task) whose generation is finished; leave when none is claimable now
  local NAME=$1 TAG T SRC BAD GOT
  while :; do
    GOT=""
    for TAG in $TAGS_ORDER; do
      [ -f $ST/ready_$TAG ] || continue
      for T in "${UNITS[@]}"; do
        mkdir "$CL/${TAG}__$T" 2>/dev/null || continue
        GOT=1; SRC=$(src_of $TAG); echo "$(date) $NAME claims $T $TAG"
        bash run_bank_retry.sh $C .45 $TAG $SRC $T >> score_first5_${TAG}_$NAME.log 2>&1
        BAD=""; [ -f bank_scores_${T}__$TAG.npz ] || BAD="$BAD bank"
        if [ ! -f dense_scores_${T}__$TAG.csv ]; then
          echo "=== $(date) dense $T $TAG" >> score_first5_${TAG}_$NAME.log
          HF_HUB_CACHE=$HF_SHARED $PYD dense_score_ext.py --task $T --sources $SRC --tag $TAG >> score_first5_${TAG}_$NAME.log 2>&1
        fi
        [ -f dense_scores_${T}__$TAG.csv ] || BAD="$BAD dense"
        [ -z "$BAD" ] && echo "UNIT_OK $TAG $T $(date)" || echo "UNIT_FAILED $TAG $T:$BAD $(date)"
        break 2
      done
    done
    [ -z "$GOT" ] && break
  done
  echo "WORKER_DONE $NAME $(date)"
}
pending() { local n=0 TAG T; for TAG in $TAGS_ORDER; do [ -f $ST/ready_$TAG ] || continue; for T in "${UNITS[@]}"; do [ -d "$CL/${TAG}__$T" ] || n=$((n+1)); done; done; echo $n; }
held() { local s=0 i w; for ((i=0; i<NJ; i++)); do [ "${STA[$i]}" = run ] && s=$((s + ${SHR[$i]})); done; for w in $WPIDS; do alive $w && s=$((s+45)); done; echo $s; }
fits() { local H F; H=$(held); F=$(mem free); [ -n "$F" ] && [ $((H+$1)) -le $CAP ] && [ "$F" -ge $(( $1 * TOTAL / 100 + 10 )) ]; }
done_all() { local i; for i in "$@"; do [ "${STA[$i]}" = done ] || return 1; done; return 0; }     # <step index> ...
busy() { local i w; for ((i=0; i<NJ; i++)); do [ "${STA[$i]}" = run ] && return 0; done; for w in $WPIDS; do alive $w && return 0; done; return 1; }

trap 'led "first5 (lane shell stopped; steps it started may still run, check nvidia-smi)" RELEASE; exit 1' INT TERM
led "first5: teams $AG + reasoning qwen3 14b/8b/4b + 11-family size ladder on $PS, then judge+dense (tags ag5 rb5 osf5); cap $CAP% (stacks beside a co-tenant)" CLAIM
WPIDS=""; NW=0; BIGT0=""
while :; do
  for ((i=0; i<NJ; i++)); do                      # finished steps
    if [ "${STA[$i]}" = run ] && ! alive ${JPID[$i]}; then wait ${JPID[$i]}; report $i $?; STA[$i]=done; fi
  done
  [ -f $ST/ready_ag5 ] || { done_all 0 && touch $ST/ready_ag5 && echo "READY ag5 $(date)"; }
  [ -f $ST/ready_rb5 ] || { done_all 1 2 3 && touch $ST/ready_rb5 && echo "READY rb5 $(date)"; }
  [ -f $ST/ready_osf5 ] || { done_all $FAMI && touch $ST/ready_osf5 && echo "READY osf5 $(date)"; }
  LAUNCHED=""
  for ((i=0; i<NJ; i++)); do                      # generation first, in order; a family waits for the one before it
    [ -z "${STA[$i]}" ] || continue
    [ "${AFT[$i]}" -ge 0 ] && [ "${STA[${AFT[$i]}]}" != done ] && continue
    if [ "${SHR[$i]}" -lt 80 ]; then
      fits ${SHR[$i]} || continue
    else                                          # a 70B-class family (share 84): only on an otherwise idle card with 166 GB free, cap or not
      if busy || [ "$(pending)" -gt 0 ]; then continue; fi
      [ -n "$BIGT0" ] || BIGT0=$(date +%s)
      F=$(mem free)
      if [ -z "$F" ] || [ "$F" -lt 166 ]; then
        if [ $(( $(date +%s) - BIGT0 )) -gt $BIG_WAIT ]; then STA[$i]=done; echo "GEN_SKIPPED ${JOB[$i]#fam_}: the card never had 166 GB free in ${FIRST5_BIG_WAIT_H:-6} h $(date)"; fi
        continue
      fi
      BIGT0=""
    fi
    gen_job $i & JPID[$i]=$!; STA[$i]=run; LAUNCHED=1
    echo "$(date) start ${JOB[$i]} (share ${SHR[$i]}%, lane then holds $(held)%, card free $(mem free) GB)"; break
  done
  if [ -n "$LAUNCHED" ]; then sleep 200; continue; fi
  if [ "$(pending)" -gt 0 ] && fits 45; then
    NW=$((NW+1)); judge_worker W$NW & WPIDS="$WPIDS $!"; echo "$(date) judge worker W$NW started (lane then holds $(held)%)"; sleep 240; continue
  fi
  if done_all $(seq 0 $((NJ-1))) && [ -f $ST/ready_ag5 ] && [ -f $ST/ready_rb5 ] && [ -f $ST/ready_osf5 ] && [ "$(pending)" = 0 ] && ! busy; then break; fi
  sleep 30
done
for w in $WPIDS; do wait $w; done
led "first5" RELEASE
echo "=== $(date) files per tag (bank / dense):"
for TAG in $TAGS_ORDER; do for T in "${UNITS[@]}"; do
  echo "  $TAG $T $([ -f bank_scores_${T}__$TAG.npz ] && echo bank || echo NO-bank) $([ -f dense_scores_${T}__$TAG.csv ] && echo dense || echo NO-dense)"
done; done
echo "FIRST5_LANE_DONE $(date)"
