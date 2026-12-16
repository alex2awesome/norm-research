#!/bin/bash
# sk3, no GPU: download openai/gpt-oss-20b, then openai/gpt-oss-120b, one at a time, into the user's own HF cache (2026-11-26:
# gpt-oss 20B, and 120B if there is space to download it). The repos' original/ and metal/ folders (other weight
# formats) are skipped. Public repos: no token. Retries resume partial files. Markers: DL_OK <repo> | DL_FAILED <repo> | DL_ALL_DONE
export HOME=/lfs/skampere3/0/alexspan HF_HOME=/lfs/skampere3/0/shared_hf_cache HF_MODULES_CACHE=/lfs/skampere3/0/alexspan/.hf_modules HF_HUB_OFFLINE=0
PY=/lfs/skampere3/0/alexspan/envs/gemma4/bin/python
FREE=$(df --output=avail -BG /lfs/skampere3/0 | tail -1 | tr -dc 0-9); echo "free on /lfs: ${FREE} GB"
[ "$FREE" -gt 300 ] || { echo "DL_FAILED: less than 300 GB free on /lfs"; exit 1; }
for R in openai/gpt-oss-20b openai/gpt-oss-120b; do
  ok=0
  for try in 1 2 3 4 5; do
    echo "=== $(date) $R try $try"
    $PY -c "
import sys
from huggingface_hub import snapshot_download
p = snapshot_download(sys.argv[1], ignore_patterns=['original/*', 'metal/*'])
print('path', p)
" $R && { ok=1; break; }
    sleep 60
  done
  [ $ok = 1 ] && echo "DL_OK $R $(date) $(du -sh $HF_HOME/hub/models--${R/\//--} | cut -f1)" || echo "DL_FAILED $R $(date)"
done
echo "DL_ALL_DONE $(date)"
