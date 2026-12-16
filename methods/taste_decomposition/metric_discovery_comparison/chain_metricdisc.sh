#!/usr/bin/env bash
# Overnight chain for the metric-discovery head-to-head (plan §4.1 matched arm).
# Runs on sk3.  One task at a time, both systems per task, resumable, never gives up on the
# whole run because one task failed.  Keeps the shared Qwen3-32B server alive.
#
#   bash chain_metricdisc.sh            # run the queue once through, then exit
#   bash chain_metricdisc.sh --loop     # keep sweeping (picks up newly exported tasks)
#
# Single-instance: a pid file stops a second copy (the hourly check must not double-launch).

set -uo pipefail
export HOME=/lfs/skampere3/0/alexspan
DIR="$HOME/norm-research/methods/taste_decomposition/metric_discovery_comparison"
PY="$HOME/envs/vllm_latest/bin/python"
LOG="$DIR/out/chain.log"
PIDFILE="$DIR/out/chain.pid"
STATUS="$DIR/out/chain_status.txt"
PORT=8391
BASE="http://127.0.0.1:$PORT/v1"
SERVER_LOG="$HOME/qwen3_32b_server.log"
RUN_TIMEOUT=5400          # per task-system
export HF_HUB_CACHE=/lfs/skampere3/0/shared_hf_cache
export HF_HOME=/lfs/skampere3/0/shared_hf_cache
export HF_HUB_OFFLINE=1
export MD_BASE_URL="$BASE"
export MD_MODEL=qwen3-32b
export TOKENIZERS_PARALLELISM=false

# cheapest texts first, so a short night still yields wide coverage
TASKS=(jokes_community si_v2 mathse_vote_score mathse_accepted_verdict mathse_bounty
       so_votes so_accepted so_bounty rr_community peer_revealed peer_curation peer_verdict
       nc_outcome nc_responded nc_agree)
SYSTEMS=(hypothesaes hypogenic)

mkdir -p "$DIR/out"
log() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }

if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  log "another chain is alive (pid $(cat "$PIDFILE")); exiting"
  exit 0
fi
echo $$ > "$PIDFILE"
trap 'rm -f "$PIDFILE"' EXIT

server_up() { curl -s --max-time 20 "$BASE/models" 2>/dev/null | grep -q qwen3-32b; }

start_server() {
  log "starting the Qwen3-32B server on GPU 7"
  nohup env HOME=$HOME HF_HUB_CACHE=/lfs/skampere3/0/shared_hf_cache \
    HF_HOME=/lfs/skampere3/0/shared_hf_cache HF_HUB_OFFLINE=1 \
    CUDA_VISIBLE_DEVICES=7 CUDA_DEVICE_ORDER=PCI_BUS_ID VLLM_WORKER_MULTIPROC_METHOD=spawn \
    "$HOME/envs/vllm_latest/bin/python" -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen3-32B --served-model-name qwen3-32b \
    --gpu-memory-utilization 0.48 --max-model-len 16384 --max-num-seqs 24 \
    --reasoning-parser qwen3 --port $PORT >> "$SERVER_LOG" 2>&1 &
  for i in $(seq 1 60); do sleep 20; server_up && { log "server is up"; return 0; }; done
  log "SERVER FAILED TO COME UP after 20 min; see $SERVER_LOG"
  return 1
}

ensure_server() { server_up || start_server; }

done_already() {  # $1 system, $2 task
  local f="$DIR/out/$1/$2/criteria.jsonl"
  [ -s "$f" ] && [ "$(wc -l < "$f")" -ge 3 ]
}

sweep() {
  local todo=0
  for task in "${TASKS[@]}"; do
    [ -s "$DIR/out/inputs/$task.jsonl" ] || { log "$task: no input file, skipping"; continue; }
    for sys in "${SYSTEMS[@]}"; do
      if done_already "$sys" "$task"; then continue; fi
      todo=$((todo+1))
      ensure_server || { log "no server; stopping this sweep"; return 1; }
      log "START $sys $task"
      echo "running $sys $task since $(date +%T)" > "$STATUS"
      local extra=()
      [ "$sys" = hypothesaes ] && extra=(--n-neurons 20)
      timeout $RUN_TIMEOUT "$PY" "$DIR/adapt_$sys.py" "$task" "${extra[@]}" \
        >> "$DIR/out/logs_$sys.$task.log" 2>&1
      local rc=$?
      local n=0; [ -s "$DIR/out/$sys/$task/criteria.jsonl" ] && n=$(wc -l < "$DIR/out/$sys/$task/criteria.jsonl")
      log "END   $sys $task rc=$rc criteria=$n"
    done
  done
  log "sweep complete; $todo runs attempted"
  echo "idle since $(date +%T)" > "$STATUS"
  return 0
}

mkdir -p "$DIR/out"
log "=== chain starting (loop=${1:-no}) ==="
if [ "${1:-}" = "--loop" ]; then
  while true; do sweep; log "sleeping 15 min before the next sweep"; sleep 900; done
else
  sweep
fi
