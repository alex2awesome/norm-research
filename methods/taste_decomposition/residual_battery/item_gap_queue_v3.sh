#!/usr/bin/env bash
# Item-level gap, stage 4 (2026-09-25): the DESCRIPTIVE pass at maximum breadth (author: "broaden the # of
# tasks to the maximum amount, broaden the # of codex calls"). Rooted at outputs/item_gaps_v2 (balanced,
# topic-matched groups). Order:
#   1. selection + contrastive for the three ledger-only tasks (aops, code, homepage) that just got adapters
#   2. per-item explanations (every high-gap item, up to 200, and every negative-gap item) on all 16 tasks
#   3. synthesis per task (chunks of 50 notes + merge)
# Codex <= 2 concurrent; resumable (finished calls are skipped); exit 75 on a quota/login limit.
#   usage: item_gap_queue_v3.sh
set -u
export HOME=/lfs/skampere3/0/alexspan
NR=$HOME/norm-research
export NR_REPO=$NR PATH=$HOME/.npm-global/bin:$PATH ITEM_GAPS_OUT=item_gaps_v2
RB=$NR/methods/taste_decomposition/residual_battery
O=$NR/outputs/$ITEM_GAPS_OUT
PY=$HOME/envs/ai_usage/bin/python
cd $NR || exit 1
log () { echo "[$(date '+%F %T')] $*"; }
NEW="aops_curation code_v3 homepage_curation_storygrouped"
ALL="cw_community peer_verdict jokes_community peer_revealed nc_responded hashtagwars_verdict bbc_mostread press_verdict peer_curation mathse_vote_score nc_outcome mathse_accepted_verdict nc_agree $NEW"

for c in $NEW; do
  if [ -f $O/$c/summary.json ]; then log "select $c: exists"; else log "select $c"; $PY $RB/item_gap_select.py --cell $c --full auto --n-high 200 --n-neg 50 > $O/select_$c.log 2>&1; log "rc=$?"; fi
  [ -f $O/$c/summary.json ] || continue
  n=$($PY -c "import json; g=json.load(open('$O/$c/summary.json'))['groups']; print(min(g['high']['n'], g['articulable']['n']))")
  ps=$(( n / 2 )); [ $ps -gt 100 ] && ps=100
  mkdir -p $O/$c/annot
  log "contrastive $c (per-set $ps x 2; group n=$n)"
  $PY $RB/item_gap_annotate.py --cell $c --pass contrastive --backend codex --workers 2 --per-set $ps --n-batches 2 >> $O/$c/annot/contrastive_codex.log 2>&1
  rc=$?; log "rc=$rc"; [ $rc -eq 75 ] && { log "quota hit; stopping"; exit 75; }
done

for c in $ALL; do
  [ -f $O/$c/summary.json ] || { log "$c: no selection, skipping"; continue; }
  mkdir -p $O/$c/annot
  log "peritem $c"; $PY $RB/item_gap_annotate.py --cell $c --pass peritem --backend codex --workers 2 >> $O/$c/annot/peritem_codex.log 2>&1
  rc=$?; log "rc=$rc"; [ $rc -eq 75 ] && { log "quota hit; stopping"; exit 75; }
  log "synth $c"; $PY $RB/item_gap_synthesize.py --cell $c --backend codex >> $O/synthesis_codex.log 2>&1; log "rc=$?"
done
log "QUEUE_V3 DONE"
