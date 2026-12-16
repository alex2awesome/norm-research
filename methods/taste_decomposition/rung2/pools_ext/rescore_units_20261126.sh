#!/bin/bash
# sk3: judge bank + dense model for a list of (tag, task) units of the first-wave lane (lane_first5_20261125.sh), one unit at a time, each on
# whichever allowed card has room, as lane_closed_teams_v5_20261126.sh does. Written 2026-11-26 04:00: the first-wave lane ran two judge
# workers on card 5, where a 44 GB job started after the lane, so one worker failed at engine start-up on every unit it took; worker W1 was
# stopped and every remaining unit pre-claimed in claims_first5/20261126T021756, so the lane starts no new worker.
# usage: rescore_units_20261126.sh <tag:task> ...      tags ag5 (Qwen 2.5 14B teams) | rb5 (Qwen 3 reasoning) | osf5 (size ladder)
# env CARDS (default "5 4 7 6 0 3"), NEED_GB (default 92). Day gate as v5 (09:00-22:00: at most 2 OTHER cards held by alexspan).
# Markers: UNIT_OK <tag> <task> | UNIT_FAILED <tag> <task> | RESCORE_DONE
CARDS=${CARDS:-5 4 7 6 0 3}; NEED=${NEED_GB:-92}
for c in $CARDS; do case $c in 1|2) echo "cards 1 and 2 are kept free"; exit 2;; esac; done
export HOME=/lfs/skampere3/0/alexspan HF_HOME=/lfs/skampere3/0/shared_hf_cache HF_MODULES_CACHE=/lfs/skampere3/0/alexspan/.hf_modules XDG_CACHE_HOME=/lfs/skampere3/0/alexspan/.cache
export VLLM_CACHE_ROOT=$HOME/.cache/vllm TRITON_CACHE_DIR=$HOME/.cache/triton HF_HUB_OFFLINE=1
export NR_REPO=/lfs/skampere3/0/alexspan/norm-research HF_SHARED=/lfs/skampere3/0/shared_hf_cache CUDA_DEVICE_ORDER=PCI_BUS_ID
PYD=/lfs/skampere3/0/alexspan/envs/ai_usage/bin/python; P=$NR_REPO/methods/taste_decomposition/rung2/pools_ext; cd $P || exit 1
# the sources of lane_first5_20261125.sh (lines 29-35)
AG=qwen14b; BUD="128 512 2048 8192"
SRC_R=""; for m in qwen3_14b qwen3_8b qwen3_4b; do SRC_R="$SRC_R,$m"; for b in $BUD; do SRC_R="$SRC_R,${m}__rb$b"; done; done; SRC_R=${SRC_R#,}
SRC_A="agdraft__$AG,agind1__$AG"; for n in 2 4 8 16; do SRC_A="$SRC_A,agind${n}__$AG,agorc${n}__$AG"; done; for n in 2 4 8; do SRC_A="$SRC_A,agref${n}__$AG"; done
src_of() { case $1 in ag5) echo $SRC_A;; rb5) echo $SRC_R;; *) echo "";; esac; }
led() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$1 | job=rescore_units $2 | $3" >> $NR_REPO/gpu_ledger.txt; }
free_gb() { timeout 25 nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i $1 2>/dev/null | awk -F, '{print int(($1-$2)/1024)}'; }
bus_of() { timeout 25 nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader -i $1 2>/dev/null | tr -d ' '; }
other_cards() { local B; B=$(bus_of $1); timeout 25 nvidia-smi --query-compute-apps=pid,gpu_bus_id --format=csv,noheader 2>/dev/null | tr -d ' ' \
  | while IFS=, read -r pid bus; do [ "$bus" != "$B" ] && [ "$(ps -o user= -p "$pid" 2>/dev/null | tr -d ' ')" = alexspan ] && echo "$bus"; done | sort -u | wc -l; }
daygate() { local h; h=$((10#$(date +%H))); { [ $h -lt 9 ] || [ $h -ge 22 ]; } && return 0; [ "$(other_cards $1)" -le 2 ]; }
pick_card() { local c F n=0; while true; do for c in $CARDS; do F=$(free_gb $c); [ -n "$F" ] && [ "$F" -ge $NEED ] && daygate $c && { echo $c; return; }; done
  n=$((n+1)); [ $((n % 15)) = 1 ] && echo "$(date) waiting for a card with ${NEED} GB free (cards $CARDS)" >&2; sleep 120; done; }
echo "=== $(date) rescore: $*"
for item in "$@"; do
  TAG=${item%%:*}; T=${item#*:}; SRC=$(src_of $TAG)
  [ -n "$SRC" ] || { echo "UNIT_FAILED $TAG $T: no source list for tag $TAG $(date)"; continue; }
  ok=0
  for try in 1 2 3; do
    [ -f bank_scores_${T}__$TAG.npz ] && [ -f dense_scores_${T}__$TAG.csv ] && { ok=1; break; }
    C=$(pick_card); led $C "$TAG $T try $try" CLAIM; echo "$(date) $TAG $T try $try on card $C ($(free_gb $C) GB free)"
    [ -f bank_scores_${T}__$TAG.npz ] || bash run_bank_retry.sh $C .45 $TAG $SRC $T >> score_first5_${TAG}_rescore.log 2>&1
    [ -f dense_scores_${T}__$TAG.csv ] || CUDA_VISIBLE_DEVICES=$C HF_HUB_CACHE=$HF_SHARED $PYD dense_score_ext.py --task $T --sources $SRC --tag $TAG >> score_first5_${TAG}_rescore.log 2>&1
    led $C "$TAG $T try $try" RELEASE
    [ -f bank_scores_${T}__$TAG.npz ] && [ -f dense_scores_${T}__$TAG.csv ] && { ok=1; break; }
    sleep 60
  done
  [ $ok = 1 ] && echo "UNIT_OK $TAG $T $(date)" || echo "UNIT_FAILED $TAG $T $(date)"
done
echo "RESCORE_DONE $(date)"
