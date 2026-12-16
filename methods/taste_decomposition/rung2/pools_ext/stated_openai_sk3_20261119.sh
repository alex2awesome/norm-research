#!/bin/bash
# sk3: GPT-5.6 Luna for the stated-criteria experiment through the Codex client (Stanford account), then candidates and the marker the scoring lane waits for.
export HOME=/lfs/skampere3/0/alexspan; export PATH=/lfs/skampere3/0/alexspan/envs/gemma4/bin:$HOME/.npm-global/bin:$PATH
cd /lfs/skampere3/0/alexspan/norm-research/methods/taste_decomposition/rung2/pools_ext || exit 1
CLOSED_WORKERS=2 bash stated_closed_lane_20261119.sh codex gptluna=gpt-5.6-luna; rc=$?
python3 stated_to_candidates.py gptluna
touch stated_closed_ready_gptluna
echo "STATED_OPENAI_DONE rc $rc $(date)"
