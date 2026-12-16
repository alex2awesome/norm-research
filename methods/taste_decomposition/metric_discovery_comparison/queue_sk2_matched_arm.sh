#!/usr/bin/env bash
# Matched-arm queue on sk2, run once the Qwen3-32B weights are staged in /dev/shm and the
# server is up on port 8391.  Everything here is the primary arm (no MD_TAG).
#   1. HypotheSAEs through the authors' package, stage 2, on every task with a stage-1 file
#   2. ExperiGen reimplementation on every exported task
#   3. HypoGeniC and HypotheSAEs (first-pass adapters) on any NEW task exported since the
#      first pass (the five bound-bearing tasks exported on sk3 and rsynced into out/inputs)
# Resumable: every adapter skips a task whose criteria.jsonl already exists.
set -uo pipefail
export HOME=/lfs/skampere2/0/alexspan
D="$HOME/md_scoring"; cd "$D"
export MD_OUT="$D/out" MD_BASE_URL=http://127.0.0.1:8391/v1 MD_MODEL=qwen3-32b OPENAI_BASE_URL=http://127.0.0.1:8391/v1 OPENAI_KEY_SAE=EMPTY TOKENIZERS_PARALLELISM=false MD_EMBED_DEVICE=cpu
PY="$HOME/envs/metricdisc/bin/python"
log() { echo "[$(date +%F' '%T)] $*"; }
until curl -s --max-time 10 http://127.0.0.1:8391/v1/models | grep -q qwen3-32b; do log "waiting for the 32B server"; sleep 60; done
log "server up; stage 1 for any task lacking it"
$PY -u adapt_hypothesaes_pkg.py --stage 1
log "HypotheSAEs package stage 2 (interpretation + fidelity) on all tasks"
$PY -u adapt_hypothesaes_pkg.py --stage 2
for f in out/inputs/*.jsonl; do t=$(basename "$f" .jsonl)
  [ -s "out/hypogenic/$t/criteria.jsonl" ] || { log "hypogenic $t"; timeout 5400 $PY -u adapt_hypogenic.py "$t"; }
  [ -s "out/hypothesaes/$t/criteria.jsonl" ] || { log "hypothesaes (first-pass adapter) $t"; timeout 5400 $PY -u adapt_hypothesaes.py "$t" --n-neurons 20; }
  [ -s "out/experigen/$t/criteria.jsonl" ] || { log "experigen $t"; timeout 7200 $PY -u adapt_experigen.py "$t"; }
done
log "MATCHED_ARM_QUEUE_DONE"
