#!/usr/bin/env bash
# Item-level gap experiment, stage 3 (2026-09-24 evening): broaden to the seven remaining tasks that
# have an F2 adapter and a judge prompt (aops/code/homepage have no adapter; captions are retired).
# Order: selection on CPU now; then wait for stage 2 to release Codex (<= 2 concurrent calls);
# contrastive passes; validation on the judge (one engine, all tasks); per-item passes + synthesis.
# New file on purpose: never overwrite a script a running process may still be reading.
#   usage: GPU=2 item_gap_queue3.sh [cells...]
set -u
export HOME=/lfs/skampere3/0/alexspan
NR=$HOME/norm-research
export NR_REPO=$NR PATH=$HOME/.npm-global/bin:$PATH
export HF_HUB_OFFLINE=1 HF_HOME=/lfs/skampere3/0/shared_hf_cache
export VLLM_CACHE_ROOT=$HOME/.cache/vllm TRITON_CACHE_DIR=$HOME/.cache/triton XDG_CACHE_HOME=$HOME/.cache
export VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=8
RB=$NR/methods/taste_decomposition/residual_battery
O=$NR/outputs/item_gaps
PY=$HOME/envs/ai_usage/bin/python
GPY=$HOME/envs/gemma4/bin/python
GPU=${GPU:-2}
cd $NR || exit 1
CELLS=${*:-"bbc_mostread press_verdict peer_curation mathse_vote_score nc_outcome mathse_accepted_verdict nc_agree"}
log () { echo "[$(date '+%F %T')] $*"; }

# 1. selection (CPU, ~1-2 min per task)
for c in $CELLS; do
  if [ -f $O/$c/summary.json ]; then log "select $c: exists, skipping"; continue; fi
  log "select $c"; $PY $RB/item_gap_select.py --cell $c --full auto > $O/select_$c.log 2>&1; log "rc=$?"
done

# 2. wait for stage 2 to finish with Codex
while ! grep -q "QUEUE2 DONE\|quota hit" $O/queue2.log 2>/dev/null; do sleep 120; done
if grep -q "quota hit" $O/queue2.log; then log "stage 2 hit the quota; not starting Codex passes"; exit 75; fi

# 3. contrastive passes
for c in $CELLS; do
  [ -f $O/$c/summary.json ] || { log "$c: no selection, skipping"; continue; }
  mkdir -p $O/$c/annot
  log "contrastive $c"; $PY $RB/item_gap_annotate.py --cell $c --pass contrastive --backend codex --workers 2 --per-set 20 --n-batches 5 >> $O/$c/annot/contrastive_codex.log 2>&1
  rc=$?; log "rc=$rc"; [ $rc -eq 75 ] && { log "quota hit; stopping"; exit 75; }
done

# 4. validation on the judge of record (one engine for every task with a contrastive pass)
VC=""; for c in $CELLS; do [ -f $O/$c/annot/contrastive_codex.jsonl ] && VC="$VC --cell $c"; done
if [ -n "$VC" ]; then
  log "validate$VC (GPU $GPU)"
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU $GPY $RB/item_gap_validate.py $VC --backend codex >> $O/validate_stage3.log 2>&1; log "rc=$?"
  $PY $RB/item_gap_validate_bank.py $VC --backend codex >> $O/validate_stage3.log 2>&1; log "bank rc=$?"
fi

# 5. per-item passes + synthesis
for c in $CELLS; do
  [ -f $O/$c/summary.json ] || continue
  log "peritem $c"; $PY $RB/item_gap_annotate.py --cell $c --pass peritem --backend codex --workers 2 >> $O/$c/annot/peritem_codex.log 2>&1
  rc=$?; log "rc=$rc"; [ $rc -eq 75 ] && { log "quota hit; stopping"; exit 75; }
  log "synth $c"; $PY $RB/item_gap_synthesize.py --cell $c --backend codex >> $O/synthesis_codex.log 2>&1; log "rc=$?"
done
log "QUEUE3 DONE"
