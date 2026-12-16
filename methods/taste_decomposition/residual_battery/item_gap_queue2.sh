#!/usr/bin/env bash
# Item-level gap annotation queue, stage 2 (2026-09-24 evening). Per-item pass on the four tasks
# that only had the contrastive pass so far, then the synthesis over their per-item notes.
# New file on purpose: never overwrite a script a running process may still be reading.
#   usage: item_gap_queue2.sh [cells...]
set -u
export HOME=/lfs/skampere3/0/alexspan
NR=$HOME/norm-research
export NR_REPO=$NR PATH=$HOME/.npm-global/bin:$PATH
RB=$NR/methods/taste_decomposition/residual_battery
O=$NR/outputs/item_gaps
PY=$HOME/envs/ai_usage/bin/python
cd $NR || exit 1
CELLS=${*:-"jokes_community peer_verdict nc_responded hashtagwars_verdict"}
log () { echo "[$(date '+%F %T')] $*"; }
for c in $CELLS; do
  [ -f $O/$c/summary.json ] || { log "$c: no selection yet, skipping"; continue; }
  mkdir -p $O/$c/annot
  log "peritem $c"; $PY $RB/item_gap_annotate.py --cell $c --pass peritem --backend codex --workers 2 >> $O/$c/annot/peritem_codex.log 2>&1
  rc=$?; log "rc=$rc"; [ $rc -eq 75 ] && { log "quota hit; stopping the queue"; exit 75; }
  log "synth $c"; $PY $RB/item_gap_synthesize.py --cell $c --backend codex >> $O/synthesis_codex.log 2>&1
  rc=$?; log "rc=$rc"; [ $rc -eq 75 ] && { log "quota hit; stopping the queue"; exit 75; }
done
log "QUEUE2 DONE"
