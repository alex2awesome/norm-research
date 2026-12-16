#!/usr/bin/env bash
# Item-level gap annotation queue (2026-09-24). Codex backend, <= 2 concurrent calls, resumable
# (finished calls are skipped). Order: contrastive on every task first (10 calls each), then the
# per-item pass on the two priority tasks first; broaden after reading.
#   usage: item_gap_queue.sh [cells...]
set -u
export HOME=/lfs/skampere3/0/alexspan
NR=$HOME/norm-research
export NR_REPO=$NR PATH=$HOME/.npm-global/bin:$PATH
RB=$NR/methods/taste_decomposition/residual_battery
O=$NR/outputs/item_gaps
PY=$HOME/envs/ai_usage/bin/python
cd $NR || exit 1
CELLS=${*:-"cw_community jokes_community peer_revealed peer_verdict nc_responded hashtagwars_verdict"}
log () { echo "[$(date '+%F %T')] $*"; }
for c in $CELLS; do
  [ -f $O/$c/summary.json ] || { log "$c: no selection yet, skipping"; continue; }
  mkdir -p $O/$c/annot
  log "contrastive $c"; $PY $RB/item_gap_annotate.py --cell $c --pass contrastive --backend codex --workers 2 --per-set 20 --n-batches 5 >> $O/$c/annot/contrastive_codex.log 2>&1
  rc=$?; log "rc=$rc"; [ $rc -eq 75 ] && { log "quota hit; stopping the queue"; exit 75; }
done
for c in cw_community peer_revealed; do
  [ -f $O/$c/summary.json ] || continue
  log "peritem $c"; $PY $RB/item_gap_annotate.py --cell $c --pass peritem --backend codex --workers 2 >> $O/$c/annot/peritem_codex.log 2>&1
  rc=$?; log "rc=$rc"; [ $rc -eq 75 ] && { log "quota hit; stopping the queue"; exit 75; }
done
log "QUEUE DONE"
