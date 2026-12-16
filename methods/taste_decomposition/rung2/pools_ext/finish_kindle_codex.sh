#!/bin/bash
# laptop, unattended: when the Kindle Scout Codex candidates are written, score them on sk3 (card 3 queue), read them out, refresh the tables
cd "$(dirname "$0")"; RD=/lfs/skampere3/0/alexspan/norm-research/methods/taste_decomposition/rung2/pools_ext
until grep -q LANE_C_DONE codex_lane_c.log 2>/dev/null; do sleep 60; done
rsync -a codex_out_kindle.jsonl sk3:$RD/
ssh -o ConnectTimeout=20 sk3 "cd $RD && echo './run_bank_retry.sh 3 0.80 codex codex kindle_scout > bank3g_codex4.log 2>&1; ./run_dense_fix.sh 3 codex codex kindle_scout > dense3g_codex4.log 2>&1' >> queue_g3.txt" < /dev/null
TAG=codex SRC=codex ./watch_wave2_tag.sh kindle_scout
python3 readout_ext.py kindle_scout; for s in open codex qwen14b phi4; do python3 summarize_ext.py $s > /dev/null 2>&1; done
ssh -o ConnectTimeout=20 sk3 "touch $RD/queue_g3.stop" < /dev/null
echo KINDLE_CODEX_FINISHED
