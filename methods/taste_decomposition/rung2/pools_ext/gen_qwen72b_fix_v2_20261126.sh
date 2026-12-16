#!/bin/bash
# sk3: Qwen 2.5 72B on the four prompt sets the size lane missed, then judge bank + dense model for their tasks.
# Why: lane_sizes_all_20261125.sh printed "GEN_FAILED qwen72b: chandra_humor(0) chandra_cw(0) rr_blurb(0) peer_verdict(0)" at 05:02
# 2026-11-26. On every try the engine found 89 GB free on card 6 ("less than desired GPU memory utilization (0.84, 149.82 GiB)"): my own
# closed-teams queue (lane_closed_teams_v5_20261126.sh) had claimed card 6 for a judge while the lane's engine was down between prompt sets.
# The lane went on to score its 21 tasks under tag osall; score_bank_ext.py scores whatever candidate files exist, so a task whose osall
# item list was fixed before these texts exist (bank_parts_<task>__osall/ids.json) gets Qwen 72B scored here under its own tag osq72
# (sources qwen72b only); a task the lane has not started yet picks the texts up under osall by itself.
# The 72B engine needs .84 of a whole card (150 GB). Before launching this, the v5 queue's wrapper was paused (SIGSTOP) so the card its
# running unit holds frees up; this script resumes it (SIGCONT) as soon as the generation ends, and on any exit.
# usage: gen_qwen72b_fix_20261126.sh <pid to resume> ...      env CARDS (default "7 4 5 6 0 3"), WAIT_H (default 4)
# v2 (05:20): v1 picked card 7 at 05:17:50 in the few seconds between two tasks of the paused queue's running unit (run_bank_retry.sh loads one
# judge engine per task), so the judge loaded first and every set failed at once. v2 first waits until each paused pid has no live child
# (its running unit has ended; a paused wrapper starts nothing new), then needs 152 GB free on two checks 30 s apart. Cards 4 and 6 are the
# fixed cards of the open lane and the size lane and are never used (a 72B engine there would starve their next judge load).
# Markers: GEN72_OK | GEN72_FAILED <sets> | GEN72_SKIPPED | UNIT_OK osq72 <task> | UNIT_FAILED osq72 <task> | OSALL_PICKS_UP <task> | QWEN72B_FIX_DONE
CARDS=${CARDS:-7 5 0 3}; WAIT_H=${WAIT_H:-4}; RESUME="$*"
for c in $CARDS; do case $c in 1|2|4|6) echo "cards 1 and 2 are kept free; 4 and 6 belong to fixed lanes"; exit 2;; esac; done
export HOME=/lfs/skampere3/0/alexspan HF_HOME=/lfs/skampere3/0/shared_hf_cache HF_MODULES_CACHE=/lfs/skampere3/0/alexspan/.hf_modules XDG_CACHE_HOME=/lfs/skampere3/0/alexspan/.cache
export VLLM_CACHE_ROOT=$HOME/.cache/vllm TRITON_CACHE_DIR=$HOME/.cache/triton HF_HUB_OFFLINE=1
export NR_REPO=/lfs/skampere3/0/alexspan/norm-research HF_SHARED=/lfs/skampere3/0/shared_hf_cache CUDA_DEVICE_ORDER=PCI_BUS_ID
PY=/lfs/skampere3/0/alexspan/envs/gemma4/bin/python; PYD=/lfs/skampere3/0/alexspan/envs/ai_usage/bin/python
P=$NR_REPO/methods/taste_decomposition/rung2/pools_ext; cd $P || exit 1
resumed=0; resume() { [ $resumed = 1 ] && return; resumed=1; for p in $RESUME; do kill -CONT $p 2>/dev/null && echo "resumed pid $p $(date)"; done; }
trap resume EXIT
SETS=(chandra_humor chandra_cw rr_blurb peer_verdict); TASKS=(chandra_humor_v2 chandra_cw_v2 rr_community peer_verdict)
led() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$1 | job=gen_qwen72b_fix $2 | $3" >> $NR_REPO/gpu_ledger.txt; }
free_gb() { timeout 25 nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i $1 2>/dev/null | awk -F, '{print int(($1-$2)/1024)}'; }
bus_of() { timeout 25 nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader -i $1 2>/dev/null | tr -d ' '; }
other_cards() { local B; B=$(bus_of $1); timeout 25 nvidia-smi --query-compute-apps=pid,gpu_bus_id --format=csv,noheader 2>/dev/null | tr -d ' ' \
  | while IFS=, read -r pid bus; do [ "$bus" != "$B" ] && [ "$(ps -o user= -p "$pid" 2>/dev/null | tr -d ' ')" = alexspan ] && echo "$bus"; done | sort -u | wc -l; }
daygate() { local h; h=$((10#$(date +%H))); { [ $h -lt 9 ] || [ $h -ge 22 ]; } && return 0; [ "$(other_cards $1)" -le 2 ]; }
pick_card() { local need=$1 secs=$2 c F t0=$(date +%s); while [ $(( $(date +%s) - t0 )) -lt $secs ]; do
  for c in $CARDS; do F=$(free_gb $c); [ -n "$F" ] && [ "$F" -ge $need ] && daygate $c && { sleep 30; F=$(free_gb $c); [ -n "$F" ] && [ "$F" -ge $need ] && { echo $c; return 0; }; }; done; sleep 60; done; return 1; }
live_children() { local p n=0; for p in $RESUME; do n=$((n + $(ps -o stat= --ppid $p 2>/dev/null | grep -vc Z))); done; echo $n; }
wait_paused_units() { local t0=$(date +%s); while [ "$(live_children)" -gt 0 ] && [ $(( $(date +%s) - t0 )) -lt $((WAIT_H * 3600)) ]; do sleep 30; done; echo "$(date) paused queue's running unit has ended (live children: $(live_children))"; }
rows() { $PY -c "import csv, sys; csv.field_size_limit(10 ** 9); print(sum(1 for _ in csv.DictReader(open(sys.argv[1]))))" "$1" 2>/dev/null || echo 0; }
echo "=== $(date) qwen72b fix v2: sets ${SETS[*]}; resume after generation: ${RESUME:-none}"
SHORT=""
for try in 1 2; do
  SHORT=""; for X in "${SETS[@]}"; do [ "$(rows candidates_${X}_qwen72b.csv)" -ge 280 ] || SHORT="$SHORT $X"; done
  [ -z "$SHORT" ] && break
  wait_paused_units
  C=$(pick_card 152 $((WAIT_H * 3600))) || { echo "GEN72_SKIPPED no card with 152 GB free within $WAIT_H h $(date)"; resume; echo "QWEN72B_FIX_DONE $(date)"; exit 0; }
  led $C "qwen72b try $try:$SHORT" CLAIM; echo "$(date) try $try on card $C ($(free_gb $C) GB free):$SHORT"
  GPU_MEM_UTIL=.84 bash ./run_gen_sizes.sh qwen72b $C 50 $SHORT > gen_qwen72b_fix_try$try.log 2>&1
  led $C "qwen72b try $try" RELEASE
done
resume
SHORT=""; for X in "${SETS[@]}"; do [ "$(rows candidates_${X}_qwen72b.csv)" -ge 280 ] || SHORT="$SHORT $X($(rows candidates_${X}_qwen72b.csv))"; done
[ -z "$SHORT" ] && echo "GEN72_OK $(date)" || echo "GEN72_FAILED$SHORT $(date)"
for i in "${!SETS[@]}"; do
  X=${SETS[$i]}; T=${TASKS[$i]}
  [ "$(rows candidates_${X}_qwen72b.csv)" -ge 280 ] || continue
  if [ ! -f bank_parts_${T}__osall/ids.json ]; then echo "OSALL_PICKS_UP $T (the size lane has not started it) $(date)"; continue; fi
  if grep -q "_qwen72b_" bank_parts_${T}__osall/ids.json 2>/dev/null; then echo "OSALL_PICKS_UP $T (osall item list already has qwen72b) $(date)"; continue; fi
  ok=0
  for try in 1 2 3; do
    [ -f bank_scores_${T}__osq72.npz ] && [ -f dense_scores_${T}__osq72.csv ] && { ok=1; break; }
    C=$(pick_card 92 $((24 * 3600))) || break
    led $C "osq72 $T try $try" CLAIM; echo "$(date) osq72 $T try $try on card $C ($(free_gb $C) GB free)"
    [ -f bank_scores_${T}__osq72.npz ] || bash run_bank_retry.sh $C .45 osq72 qwen72b $T >> score_osq72.log 2>&1
    [ -f dense_scores_${T}__osq72.csv ] || CUDA_VISIBLE_DEVICES=$C HF_HUB_CACHE=$HF_SHARED $PYD dense_score_ext.py --task $T --sources qwen72b --tag osq72 >> score_osq72.log 2>&1
    led $C "osq72 $T try $try" RELEASE
    [ -f bank_scores_${T}__osq72.npz ] && [ -f dense_scores_${T}__osq72.csv ] && { ok=1; break; }
    sleep 60
  done
  [ $ok = 1 ] && echo "UNIT_OK osq72 $T $(date)" || echo "UNIT_FAILED osq72 $T $(date)"
done
echo "QWEN72B_FIX_DONE $(date)"
