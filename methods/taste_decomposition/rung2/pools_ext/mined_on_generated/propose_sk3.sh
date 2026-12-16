#!/bin/bash
# sk3: proposer calls of one mining round through the Codex client (GPT-5.6 Luna, Stanford account), one prompt per call.  usage: propose_sk3.sh <round>
export HOME=/lfs/skampere3/0/alexspan; export PATH=/lfs/skampere3/0/alexspan/envs/gemma4/bin:$HOME/.npm-global/bin:$PATH
cd /lfs/skampere3/0/alexspan/norm-research/methods/taste_decomposition/rung2/pools_ext || exit 1
R=mined_on_generated/round$1
python3 closed_batch.py --backend codex --model gpt-5.6-luna --effort medium --jobs $R/jobs_propose.jsonl --out $R/proposals.jsonl --instruction mined_on_generated/instruction_propose.txt --batch 1 --workers ${PROPOSE_WORKERS:-1} --timeout 1500 >> $R/propose.log 2>&1
echo "PROPOSE_DONE round $1 rc $? $(wc -l < $R/proposals.jsonl 2>/dev/null) of $(wc -l < $R/jobs_propose.jsonl) $(date)"
