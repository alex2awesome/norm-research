#!/usr/bin/env bash
# Queued for the sk3 slot-watcher: ExperiGen reimplementation over every exported task.
export HOME=/lfs/skampere3/0/alexspan
DIR="$HOME/norm-research/methods/taste_decomposition/metric_discovery_comparison"
for f in "$DIR"/out/inputs/*.jsonl; do
  t=$(basename "$f" .jsonl)
  [ -s "$DIR/out/experigen/$t/criteria.jsonl" ] && continue
  echo "[$(date +%T)] experigen $t"
  timeout 7200 env MD_BASE_URL=http://127.0.0.1:8391/v1 MD_MODEL=qwen3-32b "$HOME/envs/vllm_latest/bin/python" "$DIR/adapt_experigen.py" "$t"
done
