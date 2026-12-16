#!/usr/bin/env bash
# v2 of the matched-arm queue (2026-09-22 18:40). ExperiGen at the plan's T=4 / K=30 / N=300
# takes ~2h10m per task on the 32B server, so v1's `timeout 7200` would have killed every
# run just before it wrote its bank. v1 was stopped by PID; the aops_curation ExperiGen
# child was left running (only its timeout wrapper was killed) and finishes on its own.
# No per-task timeouts here. First-pass adapters for every task first (so their banks can
# be scored early), then ExperiGen for every task. Resumable: skips existing criteria.jsonl.
# Copy of record lives on sk2 at ~/md_scoring/queue_sk2_matched_arm_v2.sh (launched there).
set -uo pipefail
export HOME=/lfs/skampere2/0/alexspan
D="$HOME/md_scoring"; cd "$D"
export MD_OUT="$D/out" MD_BASE_URL=http://127.0.0.1:8391/v1 MD_MODEL=qwen3-32b OPENAI_BASE_URL=http://127.0.0.1:8391/v1 OPENAI_KEY_SAE=EMPTY TOKENIZERS_PARALLELISM=false MD_EMBED_DEVICE=cpu
PY="$HOME/envs/metricdisc/bin/python"
log() { echo "[$(date +%F' '%T)] $*"; }
until curl -s --max-time 10 http://127.0.0.1:8391/v1/models | grep -q qwen3-32b; do log "waiting for the 32B server"; sleep 60; done
for f in out/inputs/*.jsonl; do t=$(basename "$f" .jsonl)
  [ -s "out/hypogenic/$t/criteria.jsonl" ] || { log "hypogenic $t"; $PY -u adapt_hypogenic.py "$t"; }
  [ -s "out/hypothesaes/$t/criteria.jsonl" ] || { log "hypothesaes (first-pass adapter) $t"; $PY -u adapt_hypothesaes.py "$t" --n-neurons 20; }
done
for f in out/inputs/*.jsonl; do t=$(basename "$f" .jsonl)
  if [ "$t" = aops_curation ] && pgrep -f "adapt_experigen.py aops_curation" >/dev/null; then log "experigen aops_curation still running from v1; skip"; continue; fi
  [ -s "out/experigen/$t/criteria.jsonl" ] || { log "experigen $t"; $PY -u adapt_experigen.py "$t"; }
done
log "MATCHED_ARM_QUEUE_DONE"
