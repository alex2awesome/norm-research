#!/bin/bash
# LANE-PINNED GPU runner for the rr_community closure campaign.
#
# DEVIATION FROM jokes_community's copy of this file, recorded rather than silent: this
# is a NEW campaign (adapter built 2026-09-22) with NO queue/lane assignment yet -- there
# is no "notes/2026-0X-XX__full_sweep_queue.md LANE A = GPU 5" entry for rr_community the
# way jokes_community had. The GPU index is a REQUIRED positional argument here (no
# hardcoded default), and the LEDGER below targets **sk2**, not sk3, because
# launch_score_sk2.sh (this cell's authoritative round-1+ scorer, per cells.py /
# fetch_dense.py) runs there, alongside the Gemma-4-31B snapshot this cell's own A bank
# was judged with. Pin CUDA_VISIBLE_DEVICES=4 unless the caller has verified a different
# card is idle (task instruction; sk2's own ledger/`nvidia-smi` are the source of truth
# at launch time, not this comment).
#
# gpu_stack_runner.sh picks whichever card has the most free memory, which would wander
# onto a co-tenant's card, so this variant pins the device, waits for it to have the
# required headroom, claims it in the shared ledger naming any co-tenant it stacks
# behind, runs, and releases.
#
# BOX-AGNOSTIC ON PURPOSE (unlike jokes_community's copy, which hardcodes sk3): this
# file is shared by both launch_score_sk2.sh (sk2, authoritative for this cell) and
# launch_score.sh (sk3 fallback). The caller's ssh session sets HOME before invoking
# this script (see both launch_score*.sh); HOME is honoured if already set and defaults
# to sk2 (this cell's authoritative box) only if the caller did not set it.
#
# It never signals, kills, or otherwise touches a process it did not start.
#
# Usage: ./gpu_lane_runner.sh <tag> <logfile> <gpu_index> <need_MiB> <python> <script> [args...]
set -u
TAG="$1"; LOG="$2"; GPU="$3"; NEED="$4"; shift 4
export HOME="${HOME:-/lfs/skampere2/0/alexspan}"
LEDGER="$HOME/norm-research/gpu_ledger.txt"
LOCK=/tmp/alexspan_gpu_claim.lock
MAX_WAIT_MIN=${MAX_WAIT_MIN:-720}

free_on() {
  nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | tr -d ' '
}

t0=$(date +%s)
while :; do
  FREE=$(free_on "$GPU")
  if [ "${FREE:-0}" -ge "$NEED" ]; then
    exec 9>"$LOCK"; flock -w 60 9 || { sleep 30; continue; }
    FREE=$(free_on "$GPU")                # re-read under the lock
    if [ "${FREE:-0}" -lt "$NEED" ]; then flock -u 9; sleep 60; continue; fi
    CO=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader -i "$GPU" | tr '\n' ';')
    printf "%s | cell=rr_community layer3 closure (no lane assignment) | GPU=%s | agent=claude-rr-closure | job=%s | CLAIM (lane-pinned; free %s MiB >= need %s; co-tenants left untouched: %s)\n" \
      "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$GPU" "$TAG" "$FREE" "$NEED" "${CO:-none}" >> "$LEDGER"
    flock -u 9
    echo "[gpu_lane_runner:$TAG] GPU $GPU, ${FREE} MiB free, launching $(date -u +%H:%M:%SZ)" | tee -a "$LOG"
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU" "$@" >> "$LOG" 2>&1
    rc=$?
    printf "%s | GPU=%s | agent=claude-rr-closure | job=%s | RELEASE rc=%s\n" \
      "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$GPU" "$TAG" "$rc" >> "$LEDGER"
    exit $rc
  fi
  if [ $(( ($(date +%s)-t0)/60 )) -ge "$MAX_WAIT_MIN" ]; then
    echo "[gpu_lane_runner:$TAG] GPU $GPU never had ${NEED} MiB free within ${MAX_WAIT_MIN} min" | tee -a "$LOG"
    exit 2
  fi
  sleep 120
done
