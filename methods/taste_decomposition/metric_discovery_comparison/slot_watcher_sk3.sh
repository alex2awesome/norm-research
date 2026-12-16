#!/usr/bin/env bash
# Waits for a single sk3 card with enough free memory for Qwen3-32B (bf16, ~62 GB + KV),
# claims it the moment it appears, and runs the queued matched-arm work against it.
# Lesson from 2026-09-22 09:40: on a contended box, never release a slot before the
# replacement is loaded, and take a slot the instant it is free -- this loop does that.
#
#   nohup bash slot_watcher_sk3.sh > out/slot_watcher.log 2>&1 &
set -uo pipefail
export HOME=/lfs/skampere3/0/alexspan
DIR="$HOME/norm-research/methods/taste_decomposition/metric_discovery_comparison"
PORT=8391; BASE="http://127.0.0.1:$PORT/v1"
NEED_MIB=72000            # 62 GB weights + ~10 GB KV at max-model-len 8192
TOTAL_MIB=183359
LOG="$DIR/out/slot_watcher.log"
log() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
mkdir -p "$DIR/out"

server_up() { curl -s --max-time 15 "$BASE/models" 2>/dev/null | grep -q qwen3-32b; }

claim_and_serve() {
  local gpu=$1 free=$2
  local util
  util=$(python3 -c "print(round(min(0.48, ($free-5000)/$TOTAL_MIB), 3))")
  log "claiming GPU $gpu (free ${free} MiB) at util $util"
  nohup env HOME=$HOME HF_HUB_CACHE=/lfs/skampere3/0/shared_hf_cache HF_HOME=/lfs/skampere3/0/shared_hf_cache HF_HUB_OFFLINE=1 \
    CUDA_VISIBLE_DEVICES=$gpu CUDA_DEVICE_ORDER=PCI_BUS_ID VLLM_WORKER_MULTIPROC_METHOD=spawn \
    "$HOME/envs/vllm_latest/bin/python" -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen3-32B --served-model-name qwen3-32b --gpu-memory-utilization "$util" \
    --max-model-len 8192 --max-num-seqs 24 --reasoning-parser qwen3 --port $PORT \
    >> "$HOME/qwen3_32b_server.log" 2>&1 &
  echo $! > "$DIR/out/qwen3_server.pid"
  for i in $(seq 1 40); do sleep 15; server_up && { log "server up on GPU $gpu"; return 0; }; done
  log "server did not come up on GPU $gpu; killing our attempt"
  kill "$(cat "$DIR/out/qwen3_server.pid")" 2>/dev/null
  return 1
}

run_queue() {
  log "running the matched-arm queue"
  # 1) HypotheSAEs through the authors' package, stage 2 (interpretation + fidelity)
  if [ -x "$HOME/envs/metricdisc/bin/python" ]; then
    env OPENAI_BASE_URL="$BASE" OPENAI_KEY_SAE=EMPTY MD_OUT="$DIR/out" MD_MODEL=qwen3-32b TOKENIZERS_PARALLELISM=false \
      "$HOME/envs/metricdisc/bin/python" -u "$DIR/adapt_hypothesaes_pkg.py" --stage 2 >> "$DIR/out/logs_hypothesaes_pkg_stage2.log" 2>&1
    log "stage 2 finished: $(ls "$DIR"/out/hypothesaes_pkg/*/criteria.jsonl 2>/dev/null | wc -l) banks"
  else
    log "metricdisc venv missing on sk3; stage 2 skipped"
  fi
  # 2) further adapters are appended here as they are written (experigen, ours_unsteered)
  for extra in "$DIR"/queue_*.sh; do
    [ -f "$extra" ] || continue
    log "running $extra"; bash "$extra" >> "$DIR/out/logs_$(basename "$extra" .sh).log" 2>&1; mv "$extra" "$extra.done"
  done
  log "queue drained"
}

log "=== slot watcher starting ==="
while true; do
  if server_up; then run_queue; log "server stays up for further work; watcher exiting"; exit 0; fi
  best_gpu=""; best_free=0
  while IFS=, read -r idx used total; do
    used=${used// /}; total=${total// /}; idx=${idx// /}
    free=$((total - used))
    [ "$free" -gt "$best_free" ] && { best_free=$free; best_gpu=$idx; }
  done < <(timeout 30 nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null)
  if [ -n "$best_gpu" ] && [ "$best_free" -ge "$NEED_MIB" ]; then
    claim_and_serve "$best_gpu" "$best_free" && continue
  fi
  sleep 300
done
