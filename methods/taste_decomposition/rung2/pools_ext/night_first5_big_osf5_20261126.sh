#!/bin/bash
# sk3, tonight from 21:55: the size ladder on the five first-wave tasks (tag osf5), which lane_first5_20261125.sh left unfinished.
#   - lane_first5 printed "GEN_SKIPPED llama70b / qwen72b: the card never had 166 GB free in 6 h" (10:10 2026-11-26), and its osf5 units
#     were never judged: they were pre-claimed at 03:53 when worker W1 was stopped, and only the ag5/rb5 units went to rescore_units_20261126.sh.
#   - Steps: (1) at 21:55 stop the day-pause helper (SIGKILL, so its EXIT trap does not resume the rescore queue) and pause (SIGSTOP) the
#     wrappers of lane_closed_teams_v5_20261126.sh and rescore_units_20261126.sh; (2) wait until their running units have ended (a paused
#     wrapper starts nothing new; reference_memory_aware_queue_steals_fixed_lane_card); (3) Llama 3.3 70B and Qwen 2.5 72B on the three
#     first-wave prompt sets on a card with 152 GB free on two checks 30 s apart (.84 of the card, as lane_sizes_all_20261125.sh);
#     (4) resume both wrappers; (5) judge bank + dense for the five tasks under osf5 with the lane's 12 sources (SRC_S of lane_first5 line 35).
#   - Never cards 1 or 2; card 4 is the open lane's; card 6 only once lane_sizes_all_20261125.sh has ended. Day gate as the other queues.
# usage: night_first5_big_osf5_20261126.sh          env START_HM (default 2155), CARDS (default "7 5 0 3"), NEED_GB (default 92)
# Markers: NIGHT_PAUSED <pids> | BIG_GEN_OK <family> | BIG_GEN_FAILED <family>: <sets> | NIGHT_RESUMED <pids> | UNIT_OK osf5 <task> |
#          UNIT_FAILED osf5 <task> | NIGHT_OSF5_DONE
START_HM=${START_HM:-2155}; BASE_CARDS=${CARDS:-7 5 0 3}; NEED=${NEED_GB:-92}
for c in $BASE_CARDS; do case $c in 1|2|4|6) echo "cards 1 and 2 are kept free; 4 and 6 belong to fixed lanes"; exit 2;; esac; done
export HOME=/lfs/skampere3/0/alexspan HF_HOME=/lfs/skampere3/0/shared_hf_cache HF_MODULES_CACHE=/lfs/skampere3/0/alexspan/.hf_modules XDG_CACHE_HOME=/lfs/skampere3/0/alexspan/.cache
export VLLM_CACHE_ROOT=$HOME/.cache/vllm TRITON_CACHE_DIR=$HOME/.cache/triton HF_HUB_OFFLINE=1
export NR_REPO=/lfs/skampere3/0/alexspan/norm-research HF_SHARED=/lfs/skampere3/0/shared_hf_cache CUDA_DEVICE_ORDER=PCI_BUS_ID
PY=/lfs/skampere3/0/alexspan/envs/gemma4/bin/python; PYD=/lfs/skampere3/0/alexspan/envs/ai_usage/bin/python
P=$NR_REPO/methods/taste_decomposition/rung2/pools_ext; cd $P || exit 1
TAG=osf5; PS="jokes mathse wp_stories"; UNITS="cw_community jokes_community mathse_vote_score jokes_removal_v2 wp_award"
SRC="qwen14b"; for f in llama1b llama3b qwen3b gemma4b qwen7b llama8bi gemma12b gemma27b qwen32b llama70b qwen72b; do SRC="$SRC,$f"; done
led() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$1 | job=night_first5_big_osf5 $2 | $3" >> $NR_REPO/gpu_ledger.txt; }
free_gb() { timeout 25 nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i $1 2>/dev/null | awk -F, '{print int(($1-$2)/1024)}'; }
bus_of() { timeout 25 nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader -i $1 2>/dev/null | tr -d ' '; }
other_cards() { local B; B=$(bus_of $1); timeout 25 nvidia-smi --query-compute-apps=pid,gpu_bus_id --format=csv,noheader 2>/dev/null | tr -d ' ' \
  | while IFS=, read -r pid bus; do [ "$bus" != "$B" ] && [ "$(ps -o user= -p "$pid" 2>/dev/null | tr -d ' ')" = alexspan ] && echo "$bus"; done | sort -u | wc -l; }
daygate() { local h; h=$((10#$(date +%H))); { [ $h -lt 9 ] || [ $h -ge 22 ]; } && return 0; [ "$(other_cards $1)" -le 2 ]; }
cards() { if pgrep -f "^bash lane_sizes_all_20261125.sh" > /dev/null; then echo $BASE_CARDS; else echo $BASE_CARDS 6; fi; }
pick_card() { local need=$1 secs=$2 c F t0=$(date +%s); while [ $(( $(date +%s) - t0 )) -lt $secs ]; do
  for c in $(cards); do F=$(free_gb $c); [ -n "$F" ] && [ "$F" -ge $need ] && daygate $c && { sleep 30; F=$(free_gb $c); [ -n "$F" ] && [ "$F" -ge $need ] && { echo $c; return 0; }; }; done; sleep 60; done; return 1; }
rows() { $PY -c "import csv, sys; csv.field_size_limit(10 ** 9); print(sum(1 for _ in csv.DictReader(open(sys.argv[1]))))" "$1" 2>/dev/null || echo 0; }
short_of() { local F=$1 X S=""; for X in $PS; do [ "$(rows candidates_${X}_$F.csv)" -ge 280 ] || S="$S $X"; done; echo $S; }
echo "=== $(date) night osf5: waiting until $START_HM"
while :; do hm=$((10#$(date +%H%M))); [ $hm -ge $START_HM ] && break; [ $hm -lt 900 ] && [ "$(date +%d)" != "26" ] && break; sleep 120; done
H=$(pgrep -f "^bash rescore_daypause_20261126.sh"); [ -n "$H" ] && kill -9 $H && echo "$(date) stopped the day-pause helper $H (the rescore queue stays paused until step 4)"
PAUSE=$(pgrep -f "^bash (lane_closed_teams_v5_20261126|rescore_units_20261126).sh" | tr '\n' ' ')
resume() { local p; for p in $PAUSE; do kill -CONT $p 2>/dev/null; done; }
trap resume EXIT
for p in $PAUSE; do kill -STOP $p; done; echo "NIGHT_PAUSED ${PAUSE:-none} $(date)"
live() { local p n=0; for p in $PAUSE; do n=$((n + $(ps -o stat= --ppid $p 2>/dev/null | grep -vc Z))); done; echo $n; }
t0=$(date +%s); while [ "$(live)" -gt 0 ] && [ $(( $(date +%s) - t0 )) -lt 10800 ]; do sleep 60; done
echo "$(date) paused queues' running units have ended (live children: $(live))"
for F in llama70b qwen72b; do
  for try in 1 2; do
    S=$(short_of $F); [ -z "$S" ] && break
    C=$(pick_card 152 10800) || { echo "$(date) no card with 152 GB free for $F within 3 h"; break; }
    led $C "$F try $try:$S" CLAIM; echo "$(date) $F try $try on card $C ($(free_gb $C) GB free):$S"
    GPU_MEM_UTIL=.84 bash ./run_gen_sizes.sh $F $C 50 $S > gen_first5_big_${F}_try$try.log 2>&1
    led $C "$F try $try" RELEASE
  done
  S=$(short_of $F); [ -z "$S" ] && echo "BIG_GEN_OK $F $(date)" || echo "BIG_GEN_FAILED $F:$S $(date)"
done
resume; trap - EXIT; echo "NIGHT_RESUMED ${PAUSE:-none} $(date)"
for T in $UNITS; do
  ok=0
  for try in 1 2 3; do
    [ -f bank_scores_${T}__$TAG.npz ] && [ -f dense_scores_${T}__$TAG.csv ] && { ok=1; break; }
    C=$(pick_card $NEED 86400) || break
    led $C "$TAG $T try $try" CLAIM; echo "$(date) $TAG $T try $try on card $C ($(free_gb $C) GB free)"
    [ -f bank_scores_${T}__$TAG.npz ] || bash run_bank_retry.sh $C .45 $TAG $SRC $T >> score_night_osf5.log 2>&1
    [ -f dense_scores_${T}__$TAG.csv ] || CUDA_VISIBLE_DEVICES=$C HF_HUB_CACHE=$HF_SHARED $PYD dense_score_ext.py --task $T --sources $SRC --tag $TAG >> score_night_osf5.log 2>&1
    led $C "$TAG $T try $try" RELEASE
    [ -f bank_scores_${T}__$TAG.npz ] && [ -f dense_scores_${T}__$TAG.csv ] && { ok=1; break; }
    sleep 60
  done
  [ $ok = 1 ] && echo "UNIT_OK $TAG $T $(date)" || echo "UNIT_FAILED $TAG $T $(date)"
done
echo "NIGHT_OSF5_DONE $(date)"
