#!/usr/bin/env bash
# Item-level gap, v2 = the TACITNESS-PREDICTION experiment at 200 items per group and 13 tasks
# (author 2026-09-24: "aggregate observations over 200 items, and go to more tasks"). Same machinery
# as v1, rooted at outputs/item_gaps_v2 so the running close-the-gap test (v1 files) is untouched:
#   selection   n_high 200 (high-gap + matched articulable ~200, placebo A/B 200 each)
#   contrastive per-set 100 x 2 batches -> every statement is derived from 100 vs 100 items and
#               validated on the OTHER 100 vs 100 (held-out); placebo split the same
#   validation  judge of record scores every statement on all group items (GPU), then the bank readout
# Small pools fall back to per-set = half the group. Codex <= 2 concurrent; resumable.
#   usage: GPU=2 item_gap_queue_v2.sh [cells...]
set -u
export HOME=/lfs/skampere3/0/alexspan
NR=$HOME/norm-research
export NR_REPO=$NR PATH=$HOME/.npm-global/bin:$PATH ITEM_GAPS_OUT=item_gaps_v2
export HF_HUB_OFFLINE=1 HF_HOME=/lfs/skampere3/0/shared_hf_cache
export VLLM_CACHE_ROOT=$HOME/.cache/vllm TRITON_CACHE_DIR=$HOME/.cache/triton XDG_CACHE_HOME=$HOME/.cache
export VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=8
RB=$NR/methods/taste_decomposition/residual_battery
O=$NR/outputs/$ITEM_GAPS_OUT
PY=$HOME/envs/ai_usage/bin/python
GPY=$HOME/envs/gemma4/bin/python
GPU=${GPU:-2}
cd $NR || exit 1
mkdir -p $O
CELLS=${*:-"cw_community peer_verdict jokes_community peer_revealed nc_responded hashtagwars_verdict bbc_mostread press_verdict peer_curation mathse_vote_score nc_outcome mathse_accepted_verdict nc_agree"}
log () { echo "[$(date '+%F %T')] $*"; }

# 1. selection (CPU)
for c in $CELLS; do
  if [ -f $O/$c/summary.json ]; then log "select $c: exists"; continue; fi
  log "select $c"; $PY $RB/item_gap_select.py --cell $c --full auto --n-high 200 --n-neg 50 > $O/select_$c.log 2>&1; log "rc=$?"
done

# 2. contrastive passes, 100 vs 100 x 2 (or half the group x 2 when the pool is small)
for c in $CELLS; do
  [ -f $O/$c/summary.json ] || { log "$c: no selection, skipping"; continue; }
  n=$($PY -c "import json; g=json.load(open('$O/$c/summary.json'))['groups']; print(min(g['high']['n'], g['articulable']['n']))")
  ps=$(( n / 2 )); [ $ps -gt 100 ] && ps=100
  mkdir -p $O/$c/annot
  log "contrastive $c (per-set $ps x 2; group n=$n)"
  $PY $RB/item_gap_annotate.py --cell $c --pass contrastive --backend codex --workers 2 --per-set $ps --n-batches 2 >> $O/$c/annot/contrastive_codex.log 2>&1
  rc=$?; log "rc=$rc"; [ $rc -eq 75 ] && { log "quota hit; stopping"; exit 75; }
done

# 3. validation on the judge of record (one engine, every task with a contrastive pass) + bank readout
VC=""; for c in $CELLS; do [ -f $O/$c/annot/contrastive_codex.jsonl ] && VC="$VC --cell $c"; done
if [ -n "$VC" ]; then
  log "validate$VC (GPU $GPU)"
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU $GPY $RB/item_gap_validate.py $VC --backend codex >> $O/validate.log 2>&1; log "rc=$?"
  $PY $RB/item_gap_validate_bank.py $VC --backend codex >> $O/validate.log 2>&1; log "bank rc=$?"
fi
log "QUEUE_V2 DONE"
