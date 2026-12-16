#!/bin/bash
# sk3, ONE card: reasoning ladders and agent teams for three more open-weight families (2026-11-26: gpt-oss 20B (and 120B if there is
# space to download it), Gemma 4 all sizes, OLMo 3 all sizes), on EVERY task: the 25 prompt sets of lane_scaling_v2_20261124.sh and
# lane_scaling_all_20261124.sh (30 tasks) plus the three first-wave sets of lane_first5_20261125.sh (jokes, mathse, wp_stories; 5 tasks).
# NOT LAUNCHED as of 2026-11-26. Generators: generate_think_budget_20261124.py (ladder) and generate_agents_20261124.py (teams: the protocols,
# team sizes and instruction text of the Qwen 2.5 14B teams), both through open_rsn_20261126.py (each family's reasoning switch and markers).
#   gptoss  gpt-oss 20B, 120B   effort low / medium / high (reasoning up to 16,384 tokens) + caps 128..8192 at effort high (OSS_CAPS);
#                               teams at effort low                                                        tags rb6oss, ag6oss
#   gemma4  Gemma 4 E2B, E4B, 12B, 26B-A4B, 31B   thinking off + caps 128..8192; teams thinking off        tags rb6g4, ag6g4
#                               (the criteria judge's family: its own tags, never pooled with the other open models)
#   olmo3   OLMo 3 Think 7B, 32B   caps 128..8192 (the checkpoints have no off mode); Instruct 7B and 3.1-32B = the thinking-off
#                               siblings, read separately, and the team writers                              tags rb6olmo, ag6olmo
#   then judge bank (run_bank_retry.sh) + dense model (dense_score_ext.py) per task and tag, as the 2026-11-24 lanes do.
# usage: nohup bash lane_open_rsn_teams_20261126.sh <card> [--n-prompts N] [--cap P] [family ...] > lane_open_rsn_<family>_c<card>.log 2>&1 &
#   family  gptoss | gemma4 | olmo3; default all three on this card. Plan: one copy per family, each on its own card (never card 1 or 2).
#           Two copies of the SAME family refuse to run together (lock file claims_open_rsn/lock_<family>).
#   N       prompts per set (the first N; default 16, the prompts of the closed-weight teams). Files already written are skipped, not
#           extended: a second run with a larger N needs new tags (OPEN_TAG_SFX) and new file names, i.e. a new design.
#   P       percent of the card (of TOTAL memory) the lane holds at once, 45..92 (default 92). A step starts only when it fits under P AND
#           nvidia-smi shows its share + 10 GB free, so a copy stacks beside a co-tenant. One judge worker takes 45.
# env: OSS_CAPS (default "128 512 2048 8192"; "" = effort levels only) | OPEN_TAG_SFX (appended to every tag) | OPEN_PS (prompt sets; default
#      all 28) | OPEN_WITHOUT_MATHSE=1 (drop the first-wave Math.SE set if pools_mathse.json cannot be built) | OPEN_DL_WAIT_H (default 4: wait
#      for another process's gpt-oss download, download_gptoss.log, before checking) | OPEN_STEP_WAIT_H (default 12: a step that never fits on
#      an otherwise idle lane is skipped) | OPEN_PLAN_ONLY=1 (print the plan and exit; CPU, no files)
# Markers: PREFLIGHT_OK | PREFLIGHT_FAILED <why> | MODEL_OK | MODEL_MISSING <key> | GEN_OK | GEN_FAILED | GEN_SKIPPED <step> | READY <tag> |
#          TAG_EMPTY <tag> | UNIT_OK | UNIT_FAILED <tag> [tasks] | OPEN_RSN_LANE_DONE
# No repetition penalty anywhere (the generators set temperature, top_p, max_tokens, seed and the families' stop markers only).
C=$1; shift
case "$C" in ""|1|2|*[!0-9]*) echo "usage: lane_open_rsn_teams_20261126.sh <card> [--n-prompts N] [--cap P] [gptoss|gemma4|olmo3 ...]   (cards 1 and 2 are kept free)"; exit 2;; esac
NP=16; CAP=92; FAMS=()
while [ $# -gt 0 ]; do
  case $1 in
    --n-prompts) NP=$2; shift 2;;
    --cap) CAP=$2; shift 2;;
    gptoss|gemma4|olmo3) FAMS+=("$1"); shift;;
    *) echo "unknown argument: $1"; exit 2;;
  esac
done
[ ${#FAMS[@]} = 0 ] && FAMS=(gptoss gemma4 olmo3)
case "$NP" in ""|*[!0-9]*) echo "--n-prompts is a whole number"; exit 2;; esac
{ [ "$NP" -ge 2 ] && [ "$NP" -le 150 ]; } || { echo "--n-prompts is 2..150"; exit 2; }
case "$CAP" in ""|*[!0-9]*) echo "--cap is a whole percent, 45..92"; exit 2;; esac
{ [ "$CAP" -ge 45 ] && [ "$CAP" -le 92 ]; } || { echo "--cap is a whole percent, 45..92 (one judge worker alone takes 45)"; exit 2; }
export HOME=/lfs/skampere3/0/alexspan HF_HOME=/lfs/skampere3/0/shared_hf_cache HF_MODULES_CACHE=/lfs/skampere3/0/alexspan/.hf_modules XDG_CACHE_HOME=/lfs/skampere3/0/alexspan/.cache
export VLLM_CACHE_ROOT=$HOME/.cache/vllm TRITON_CACHE_DIR=$HOME/.cache/triton HF_HUB_OFFLINE=1
export NR_REPO=/lfs/skampere3/0/alexspan/norm-research HF_SHARED=/lfs/skampere3/0/shared_hf_cache
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$C
PY=/lfs/skampere3/0/alexspan/envs/gemma4/bin/python; PYD=/lfs/skampere3/0/alexspan/envs/ai_usage/bin/python
P=$NR_REPO/methods/taste_decomposition/rung2/pools_ext
BUD="128 512 2048 8192"; OSS_CAPS=${OSS_CAPS-128 512 2048 8192}; SFX=${OPEN_TAG_SFX:-}
PS_ALL="hashtagwars_verdict bbc homepage patent_outcome so mathse_bounty peer_curation reedsy tweets si chandra_humor chandra_cw rr_blurb peer_verdict
        peer_revealed compet_editorial code_v3 law_se so_bounty mathse_accepted aops_curation nc_responded press_verdict wigleaf kindle jokes mathse wp_stories"
PS=$(echo ${OPEN_PS:-$PS_ALL})
FIRST5_PS="jokes mathse wp_stories"
# judge units, "<prompt set>|<tasks>": a base-only block before the tasks that reuse it; the slowest units of 2026-11-24/25 first
UNITS=("peer_revealed|peer_revealed" "peer_verdict|peer_verdict" "nc_responded|nc_responded nc_outcome nc_agree nc_cosign" "wp_stories|cw_community wp_award"
       "jokes|jokes_community jokes_removal_v2" "kindle|kindle_scout" "wigleaf|cw_wigleaf_curation" "so|so_accepted_baseonly so_accepted so_votes"
       "so_bounty|so_bounty_baseonly so_bounty" "mathse|mathse_vote_score" "press_verdict|press_verdict" "aops_curation|aops_curation"
       "mathse_accepted|mathse_accepted_verdict" "mathse_bounty|mathse_bounty" "code_v3|code_v3" "law_se|law_se" "compet_editorial|compet_editorial"
       "reedsy|reedsy_contest" "patent_outcome|patent_outcome" "peer_curation|peer_bestpaper peer_curation" "rr_blurb|rr_community"
       "chandra_humor|chandra_humor_v2" "chandra_cw|chandra_cw_v2" "si|si_v2" "homepage|homepage_curation_storygrouped" "bbc|bbc_mostread"
       "tweets|journalism_tweets" "hashtagwars_verdict|hashtagwars_verdict")
# steps "<r|t>:<model>:<share>": r = reasoning ladder, t = team writer; share = percent of the whole card for the engine
fam_steps() { case $1 in
  gptoss) echo "r:gptoss_20b:20 r:gptoss_120b:50 t:gptoss_20b:20 t:gptoss_120b:50";;
  gemma4) echo "r:gemma4_e2b_it:16 r:gemma4_e4b_it:20 r:gemma4_12b_it:32 r:gemma4_26b_it:42 r:gemma4_31b_it:55 t:gemma4_e2b_it:16 t:gemma4_e4b_it:20 t:gemma4_12b_it:32 t:gemma4_26b_it:42 t:gemma4_31b_it:55";;
  olmo3)  echo "r:olmo7b_inst:20 r:olmo7b_think:30 r:olmo32b_inst:50 r:olmo32b_think:55 t:olmo7b_inst:20 t:olmo32b_inst:50";;
esac; }
fam_models() { case $1 in gptoss) echo "gptoss_20b gptoss_120b";; gemma4) echo "gemma4_e2b_it gemma4_e4b_it gemma4_12b_it gemma4_26b_it gemma4_31b_it";;
                          olmo3) echo "olmo7b_inst olmo7b_think olmo32b_inst olmo32b_think";; esac; }
short() { case $1 in gptoss) echo oss;; gemma4) echo g4;; olmo3) echo olmo;; esac; }
tag_of() { [ "$2" = r ] && echo "rb6$(short $1)$SFX" || echo "ag6$(short $1)$SFX"; }      # <family> <r|t>
writer() { case $1 in gptoss_*) echo "${1}_low";; *) echo "$1";; esac; }                    # team writer name (gpt-oss: effort low)
src_of() {    # <step> -> the sources it writes, comma separated
  local K=${1%%:*} R=${1#*:} M S="" b e n W; M=${R%%:*}
  if [ "$K" = t ]; then
    W=$(writer $M); S="agdraft__$W,agind1__$W"; for n in 2 4 8 16; do S="$S,agind${n}__$W,agorc${n}__$W"; done; for n in 2 4 8; do S="$S,agref${n}__$W"; done
  else
    case $M in
      gptoss_*) for e in low medium high; do S="$S,${M}__eff_$e"; done; for b in $OSS_CAPS; do S="$S,${M}__eff_high_rb$b"; done;;
      gemma4_*) S=",$M"; for b in $BUD; do S="$S,${M}__rb$b"; done;;
      *_think)  for b in $BUD; do S="$S,${M}__rb$b"; done;;
      *_inst)   S=",$M";;
    esac
    S=${S#,}
  fi
  echo "$S"
}
gen_cmd() {   # <step> -> the generator call (without GPU_MEM_UTIL and the log)
  local K=${1%%:*} R=${1#*:} M; M=${R%%:*}
  if [ "$K" = t ]; then
    case $M in gptoss_*) echo "generate_agents_20261124.py --model $M --effort low --max-model-len 36864 --n-pools $NP --tasks $PS --cap-n reedsy=8 kindle=8";;
               *) echo "generate_agents_20261124.py --model $M --n-pools $NP --tasks $PS --cap-n reedsy=8 kindle=8";; esac
  else
    case $M in
      gptoss_*) echo "generate_think_budget_20261124.py --model $M --efforts low medium high ${OSS_CAPS:+--budgets $OSS_CAPS} --rb-ceiling 16384 --n-pools $NP --tasks $PS";;
      gemma4_*) echo "generate_think_budget_20261124.py --model $M --with-off --budgets $BUD --n-pools $NP --tasks $PS";;
      *_think)  echo "generate_think_budget_20261124.py --model $M --budgets $BUD --n-pools $NP --tasks $PS";;
      *_inst)   echo "generate_think_budget_20261124.py --model $M --with-off --n-pools $NP --tasks $PS";;
    esac
  fi
}
# ------------------------------------------------------------------ steps of the chosen families
JOB=(); FAMOF=(); SHR=(); AFT=()
for f in "${FAMS[@]}"; do
  LR=-1; LT=-1
  for s in $(fam_steps $f); do
    i=${#JOB[@]}; JOB+=("$s"); FAMOF+=("$f"); SHR+=("${s##*:}")
    if [ "${s%%:*}" = r ]; then AFT+=($LR); LR=$i; else AFT+=($LT); LT=$i; fi     # one ladder and one team engine of a family at a time, in size order
  done
done
NJ=${#JOB[@]}
if [ "${OPEN_PLAN_ONLY:-0}" = 1 ]; then
  echo "plan: card $C, families ${FAMS[*]}, first $NP prompts of $(echo $PS | wc -w) prompt sets, cap $CAP%"
  for ((i=0; i<NJ; i++)); do
    echo "  step $i ${JOB[$i]} (after ${AFT[$i]}) tag $(tag_of ${FAMOF[$i]} ${JOB[$i]%%:*}) | GPU_MEM_UTIL=0.${SHR[$i]} $(gen_cmd ${JOB[$i]} | cut -c1-200)"
    echo "      sources: $(src_of ${JOB[$i]})"
  done
  n=0; for u in "${UNITS[@]}"; do case " $PS " in *" ${u%%|*} "*) n=$((n + $(echo ${u#*|} | wc -w)));; esac; done
  echo "  judge: $n task runs per tag (base-only blocks included), tags: $(for f in "${FAMS[@]}"; do echo -n "$(tag_of $f r) $(tag_of $f t) "; done)"
  exit 0
fi
cd $P || exit 1
RUN=$(date +%Y%m%dT%H%M%S); mkdir -p claims_open_rsn; CL=claims_open_rsn/$RUN; ST=open_rsn_state/$RUN; mkdir -p $CL $ST     # per run, so a rerun re-claims
for f in "${FAMS[@]}"; do                                   # one copy per family at a time (the fd stays open for the lane's lifetime)
  exec {LFD}>claims_open_rsn/lock_$f; flock -n $LFD || { echo "PREFLIGHT_FAILED another copy of this lane runs family $f ($(cat claims_open_rsn/current_$f 2>/dev/null))"; exit 1; }
  echo "run $RUN card $C pid $$ N=$NP" > claims_open_rsn/current_$f
done
led() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$C | job=lane_open_rsn_teams $1 | $2" >> $NR_REPO/gpu_ledger.txt; }
mem() { timeout 25 nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i $C 2>/dev/null | awk -F, -v w=$1 '{print (w == "total") ? int($1/1024) : int(($1-$2)/1024)}'; }
alive() { [ -n "$1" ] && kill -0 $1 2>/dev/null; }
echo "=== $(date) lane_open_rsn_teams card $C families ${FAMS[*]} N=$NP cap $CAP% run $RUN"

# ------------------------------------------------------------------ preflight (CPU; nothing is claimed before it passes)
TOTAL=$(mem total); [ -n "$TOTAL" ] && [ "$TOTAL" -gt 0 ] || { echo "PREFLIGHT_FAILED nvidia-smi gives no memory total for card $C"; exit 1; }
for X in $PS; do
  [ -f pools_$X.json ] && continue
  if [ "$X" = mathse ] && $PY build_pools2.py mathse > preflight_open_rsn_pools_mathse.log 2>&1; then echo "pools_mathse.json built here"; continue; fi
  if [ "$X" = mathse ] && [ "${OPEN_WITHOUT_MATHSE:-0}" = 1 ]; then echo "MATHSE_LEFT_OUT: pools_mathse.json cannot be built"; PS=$(echo " $PS " | sed 's/ mathse / /'); PS=$(echo $PS); continue; fi
  echo "PREFLIGHT_FAILED pools_$X.json missing"; exit 1
done
NF5=0; for X in $FIRST5_PS; do case " $PS " in *" $X "*) NF5=$((NF5+1));; esac; done
if [ $NF5 -gt 0 ]; then
  $PY t2_first5.py gen > preflight_open_rsn_first5_gen.log 2>&1 && [ "$(grep -c 'identical to the first-wave' preflight_open_rsn_first5_gen.log)" -ge 3 ] \
    || { echo "PREFLIGHT_FAILED first-wave generation prompts differ from the first-wave generators' (preflight_open_rsn_first5_gen.log)"; exit 1; }
fi
# checkpoints: verify each; download only a missing one (one download at a time across lane copies; 200 GB stay free)
NEED=""; for f in "${FAMS[@]}"; do NEED="$NEED $(fam_models $f)"; done
case " ${FAMS[*]} " in *" gptoss "*)
  W0=$(date +%s)
  while [ -f download_gptoss.log ] && ! grep -q DL_ALL_DONE download_gptoss.log && [ -n "$(find download_gptoss.log -mmin -30 2>/dev/null)" ] \
        && [ $(( $(date +%s) - W0 )) -lt $(( ${OPEN_DL_WAIT_H:-4} * 3600 )) ]; do echo "$(date) waiting for the running gpt-oss download (download_gptoss.log)"; sleep 300; done;;
esac
flock $HF_HOME/.open_rsn_download.lock $PY open_rsn_20261126.py download $NEED > preflight_open_rsn_download_$RUN.log 2>&1
MISSING=""; for k in $NEED; do
  if grep -q "^OPEN_MODEL_OK $k " preflight_open_rsn_download_$RUN.log; then echo "MODEL_OK $k $(grep "^OPEN_MODEL_OK $k " preflight_open_rsn_download_$RUN.log | cut -d' ' -f3)"
  else MISSING="$MISSING $k"; echo "MODEL_MISSING $k: $(grep " $k[: ]" preflight_open_rsn_download_$RUN.log | tail -1 | cut -c1-200)"; fi
done
PRESENT=""; for k in $NEED; do case " $MISSING " in *" $k "*) ;; *) PRESENT="$PRESENT $k";; esac; done
[ -n "$PRESENT" ] || { echo "PREFLIGHT_FAILED no checkpoint of ${FAMS[*]} is on disk"; exit 1; }
CUDA_VISIBLE_DEVICES="" $PY open_rsn_20261126.py dry --hf --models $PRESENT --tasks so wp_stories > preflight_open_rsn_dry_$RUN.log 2>&1 && grep -q "^DRY_OK" preflight_open_rsn_dry_$RUN.log \
  || { echo "PREFLIGHT_FAILED prompt rendering or marker tokens (preflight_open_rsn_dry_$RUN.log)"; exit 1; }
if [ $NF5 -gt 0 ]; then                                     # the first-wave tasks are new to the judge unless lane_first5 already scored them
  : > preflight_open_rsn_build.log
  for u in "${UNITS[@]}"; do
    case " $FIRST5_PS " in *" ${u%%|*} "*) ;; *) continue;; esac
    case " $PS " in *" ${u%%|*} "*) ;; *) continue;; esac
    for T in ${u#*|}; do
      [ -f bank_scores_${T}__rb5.npz ] && continue
      $PY score_bank_ext.py --task $T --sources qwen14b --tag openrsncheck --build-only >> preflight_open_rsn_build.log 2>&1 || { echo "PREFLIGHT_FAILED judge prompts of $T do not build (preflight_open_rsn_build.log)"; exit 1; }
      HF_HUB_CACHE=$HF_SHARED $PYD dense_score_ext.py --task $T --sources qwen14b --tag openrsncheck --dry >> preflight_open_rsn_build.log 2>&1 || { echo "PREFLIGHT_FAILED dense items of $T do not load (preflight_open_rsn_build.log)"; exit 1; }
    done
  done
fi
echo "PREFLIGHT_OK $(date) prompt sets: $(echo $PS | wc -w); checkpoints:$PRESENT; missing:${MISSING:- none}; card total ${TOTAL} GB"

# ------------------------------------------------------------------ steps: state STA[i] ("" / run / done), pid JPID[i], OK[i] (1 = GEN_OK)
STA=(); JPID=(); OK=(); WT0=(); for ((i=0; i<NJ; i++)); do STA[$i]=""; JPID[$i]=""; OK[$i]=0; WT0[$i]=""; done
gen_job() {   # <step index>: one generation step, up to three tries; return 0 = finished
  local J=${JOB[$1]} try M; M=${J#*:}; M=${M%%:*}
  for try in 1 2 3; do
    GPU_MEM_UTIL=0.${SHR[$1]} $PY $(gen_cmd $J) > open_rsn_${J%%:*}_${M}_$RUN.try$try.log 2>&1 && return 0; sleep 120
  done; return 1
}
report() {    # <step index> <rc>: every prompt set has every source (ladder) or a finished team run (teams)
  local J=${JOB[$1]} RC=$2 M X s MISS=""; M=${J#*:}; M=${M%%:*}
  for X in $PS; do
    if [ "${J%%:*}" = t ]; then [ -f agents_done_${X}_$(writer $M) ] || MISS="$MISS $X"
    else for s in $(src_of $J | tr , ' '); do [ -f candidates_${X}_$s.csv ] || MISS="$MISS ${X}/$s"; done; fi
  done
  if [ $RC = 0 ] && [ -z "$MISS" ]; then OK[$1]=1; echo "GEN_OK $J $(date)"; else echo "GEN_FAILED $J (rc $RC) missing:$(echo $MISS | cut -c1-300) $(date)"; fi
}
ready_tag() { # <family> <r|t>: when every step of that kind is done, the tag's sources = those of its GEN_OK steps
  local f=$1 k=$2 TAG i S="" LEFT=""; TAG=$(tag_of $f $k)
  [ -f $ST/ready_$TAG ] && return 0
  for ((i=0; i<NJ; i++)); do
    [ "${FAMOF[$i]}" = $f ] && [ "${JOB[$i]%%:*}" = $k ] || continue
    [ "${STA[$i]}" = done ] || return 1
    if [ "${OK[$i]}" = 1 ]; then S="$S,$(src_of ${JOB[$i]})"; else LEFT="$LEFT ${JOB[$i]}"; fi
  done
  S=${S#,}; echo "$S" > $ST/src_$TAG; touch $ST/ready_$TAG
  if [ -z "$S" ]; then echo "TAG_EMPTY $TAG: no generation step finished $(date)"; touch $ST/empty_$TAG
  else echo "READY $TAG $(echo $S | tr , '\n' | wc -l) sources; left out:${LEFT:- none} $(date)"; fi
}
pending_list() { local f k TAG u; for f in "${FAMS[@]}"; do for k in r t; do TAG=$(tag_of $f $k)
  [ -f $ST/ready_$TAG ] && [ ! -f $ST/empty_$TAG ] || continue
  for u in "${UNITS[@]}"; do case " $PS " in *" ${u%%|*} "*) ;; *) continue;; esac; local T1=${u#*|}; T1=${T1%% *}
    [ -d "$CL/${TAG}__$T1" ] || echo "$TAG|${u#*|}"; done; done; done; }
judge_one() { # <tag> <tasks>: judge bank, then dense, for one unit (the claim is made by the caller)
  local TAG=$1 U=$2 T BAD="" SRC; SRC=$(cat $ST/src_$TAG)
  echo "$(date) judge $TAG [$U]"
  bash run_bank_retry.sh $C .45 $TAG $SRC $U >> score_open_rsn_${TAG}.log 2>&1
  for T in $U; do
    [ -f bank_scores_${T}__$TAG.npz ] || BAD="$BAD $T(bank)"
    case $T in *_baseonly) continue;; esac
    if [ ! -f dense_scores_${T}__$TAG.csv ]; then
      echo "=== $(date) dense $T $TAG" >> score_open_rsn_${TAG}.log
      HF_HUB_CACHE=$HF_SHARED AOPS_DENSE=runs/aops_same_approach_dense_llama8b/full_subset_1_0/best_model $PYD dense_score_ext.py --task $T --sources $SRC --tag $TAG >> score_open_rsn_${TAG}.log 2>&1
    fi
    [ -f dense_scores_${T}__$TAG.csv ] || BAD="$BAD $T(dense)"
  done
  [ -z "$BAD" ] && echo "UNIT_OK $TAG [$U] $(date)" || echo "UNIT_FAILED $TAG [$U]:$BAD $(date)"
}
held() { local s=0 i w; for ((i=0; i<NJ; i++)); do [ "${STA[$i]}" = run ] && s=$((s + ${SHR[$i]})); done; for w in $WPIDS; do alive $w && s=$((s+45)); done; echo $s; }
memfits() { local F; F=$(mem free); [ -n "$F" ] && [ "$F" -ge $(( $1 * TOTAL / 100 + 10 )) ]; }      # <share>: the card has it + 10 GB free now
# Day gate (rule of 2026-11-26: any number of cards at night, at most 3
# cards from 9am onwards): from 09:00 to 22:00 sk3 time a new step or judge worker starts only if alexspan's processes hold at most 2 OTHER cards, so with this
# one at most 3. Steps already running finish. OPEN_NO_DAYGATE=1 turns it off. Launch with OPEN_STEP_WAIT_H >= 14 so day waits never skip a step.
BUS=$(timeout 25 nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader -i $C 2>/dev/null | tr -d ' ')
other_cards() { timeout 25 nvidia-smi --query-compute-apps=pid,gpu_bus_id --format=csv,noheader 2>/dev/null | tr -d ' ' \
  | while IFS=, read -r pid bus; do [ "$bus" != "$BUS" ] && [ "$(ps -o user= -p "$pid" 2>/dev/null | tr -d ' ')" = alexspan ] && echo "$bus"; done | sort -u | wc -l; }
daygate() { local h; [ "${OPEN_NO_DAYGATE:-0}" = 1 ] && return 0; h=$((10#$(date +%H))); { [ $h -lt 9 ] || [ $h -ge 22 ]; } && return 0; [ "$(other_cards)" -le 2 ]; }
fits() { [ $(( $(held) + $1 )) -le $CAP ] && memfits $1 && daygate; }
busy() { local i w; for ((i=0; i<NJ; i++)); do [ "${STA[$i]}" = run ] && return 0; done; for w in $WPIDS; do alive $w && return 0; done; return 1; }

trap 'led "open_rsn ${FAMS[*]} (lane shell stopped; steps it started may still run, check nvidia-smi)" RELEASE; exit 1' INT TERM
led "open_rsn: reasoning ladders + teams of ${FAMS[*]} on $(echo $PS | wc -w) prompt sets (first $NP prompts), then judge+dense (tags $(for f in "${FAMS[@]}"; do echo -n "$(tag_of $f r) $(tag_of $f t) "; done)); cap $CAP% (stacks beside a co-tenant)" CLAIM
WPIDS=""; NW=0; STEPWAIT=$(( ${OPEN_STEP_WAIT_H:-12} * 3600 ))
while :; do
  for ((i=0; i<NJ; i++)); do                                # finished steps
    if [ "${STA[$i]}" = run ] && ! alive ${JPID[$i]}; then wait ${JPID[$i]}; report $i $?; STA[$i]=done; fi
  done
  for f in "${FAMS[@]}"; do ready_tag $f r; ready_tag $f t; done
  LAUNCHED=""; WAITING=""
  for ((i=0; i<NJ; i++)); do                                # generation first, in order; a step waits for the one before it in its chain
    [ -z "${STA[$i]}" ] || continue
    [ "${AFT[$i]}" -ge 0 ] && [ "${STA[${AFT[$i]}]}" != done ] && continue
    M=${JOB[$i]#*:}; M=${M%%:*}
    case " $MISSING " in *" $M "*) STA[$i]=done; echo "GEN_SKIPPED ${JOB[$i]}: checkpoint not on disk $(date)"; continue;; esac
    if fits ${SHR[$i]}; then
      gen_job $i & JPID[$i]=$!; STA[$i]=run; LAUNCHED=1; WT0[$i]=""
      echo "$(date) start ${JOB[$i]} (share ${SHR[$i]}%, lane then holds $(held)%, card free $(mem free) GB)"; break
    fi
    [ -n "$WAITING" ] || WAITING=$i
    if ! busy; then                                         # nothing of this lane runs and the step still does not fit: a co-tenant holds the card
      [ -n "${WT0[$i]}" ] || WT0[$i]=$(date +%s)
      if [ $(( $(date +%s) - ${WT0[$i]} )) -gt $STEPWAIT ]; then STA[$i]=done; echo "GEN_SKIPPED ${JOB[$i]}: never ${SHR[$i]}% + 10 GB free on an idle lane in ${OPEN_STEP_WAIT_H:-12} h $(date)"; fi
    else WT0[$i]=""; fi
  done
  if [ -n "$LAUNCHED" ]; then sleep 200; continue; fi
  NEXT=$(pending_list | head -1)
  if [ -n "$NEXT" ] && fits 45; then                       # a judge worker, unless it would keep a waiting generation step from its share
    if [ -z "$WAITING" ] || [ $(( $(held) + 45 + ${SHR[$WAITING]} )) -le $CAP ] || ! memfits ${SHR[$WAITING]}; then
      TAG=${NEXT%%|*}; U=${NEXT#*|}; T1=${U%% *}
      if mkdir "$CL/${TAG}__$T1" 2>/dev/null; then
        NW=$((NW+1)); judge_one "$TAG" "$U" & WPIDS="$WPIDS $!"; echo "$(date) judge worker W$NW: $TAG [$U] (lane then holds $(held)%)"; sleep 240; continue
      fi
    fi
  fi
  ALLDONE=1; for ((i=0; i<NJ; i++)); do [ "${STA[$i]}" = done ] || ALLDONE=""; done
  if [ -n "$ALLDONE" ] && [ -z "$(pending_list)" ] && ! busy; then break; fi
  sleep 30
done
for w in $WPIDS; do wait $w; done
led "open_rsn ${FAMS[*]}" RELEASE
echo "=== $(date) files per tag (bank / dense):"
for f in "${FAMS[@]}"; do for k in r t; do TAG=$(tag_of $f $k); [ -f $ST/empty_$TAG ] && { echo "  $TAG: no sources"; continue; }
  for u in "${UNITS[@]}"; do case " $PS " in *" ${u%%|*} "*) ;; *) continue;; esac
    for T in ${u#*|}; do echo "  $TAG $T $([ -f bank_scores_${T}__$TAG.npz ] && echo bank || echo NO-bank) $([ -f dense_scores_${T}__$TAG.csv ] || [[ $T == *_baseonly ]] && echo dense || echo NO-dense)"; done
  done; done; done
echo "OPEN_RSN_LANE_DONE $(date)"
