#!/bin/bash
# sk3, no GPU: v2 of download_gptoss_20261126.sh. v1 stalled at 02:19 (three partial blobs of gpt-oss-20b unchanged for 27 minutes, the
# process alive), so v1 was stopped. v2: plain HTTP (HF_HUB_DISABLE_XET=1), a 60 s read timeout, and a stall watchdog: a try whose blobs folder
# has not grown for 8 minutes is stopped and the next try resumes the partial files. Up to 10 tries per repo.
# Markers: DL_OK <repo> | DL_FAILED <repo> | DL_ALL_DONE   (log: download_gptoss.log, appended, so lane_open_rsn_teams_20261126.sh sees it)
export HOME=/lfs/skampere3/0/alexspan HF_HOME=/lfs/skampere3/0/shared_hf_cache HF_MODULES_CACHE=/lfs/skampere3/0/alexspan/.hf_modules HF_HUB_OFFLINE=0 HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=60 HF_HUB_ENABLE_HF_TRANSFER=0
PY=/lfs/skampere3/0/alexspan/envs/gemma4/bin/python
FREE=$(df --output=avail -BG /lfs/skampere3/0 | tail -1 | tr -dc 0-9); echo "free on /lfs: ${FREE} GB"
[ "$FREE" -gt 300 ] || { echo "DL_FAILED: less than 300 GB free on /lfs"; exit 1; }
for R in openai/gpt-oss-20b openai/gpt-oss-120b; do
  D=$HF_HOME/hub/models--${R/\//--}; ok=0
  for try in $(seq 1 10); do
    echo "=== $(date) $R try $try (v2)"
    $PY -c "
import sys
from huggingface_hub import snapshot_download
p = snapshot_download(sys.argv[1], ignore_patterns=['original/*', 'metal/*'])
print('path', p)
" $R > dl_try.out 2>&1 &
    PID=$!; LAST=-1; STILL=0
    while kill -0 $PID 2>/dev/null; do
      sleep 60; S=$(du -sb $D 2>/dev/null | cut -f1); [ "$S" = "$LAST" ] && STILL=$((STILL+1)) || STILL=0; LAST=$S
      [ $STILL -ge 8 ] && { echo "$(date) stalled 8 min at $S bytes: stopping try $try"; kill $PID; sleep 5; kill -9 $PID 2>/dev/null; break; }
    done
    wait $PID; RC=$?; tail -n 2 dl_try.out | tr '\r' '\n' | tail -2 | cut -c1-200
    [ $RC = 0 ] && grep -q '^path ' dl_try.out && { ok=1; break; }
    sleep 30
  done
  [ $ok = 1 ] && echo "DL_OK $R $(date) $(du -sh $D | cut -f1)" || echo "DL_FAILED $R $(date)"
done
echo "DL_ALL_DONE $(date)"
