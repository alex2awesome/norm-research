#!/bin/bash
# laptop, 2026-11-18 evening. 150 each from Math.SE and Stories on the account1 account, then the Stanford account for the rest.
# Part 1 (account1 only): Fable 5.2, chat prompt plus the same examples, the first 25 prompts x 6 samples of mathse_bounty and of reedsy
#   (fs_jobs_<poolset>_first25.jsonl: complete prompts, so each keeps six candidates as for every other model; the readout needs >= 4 per prompt).
#   Same output files as the full lane (fsout_<poolset>__fable52.jsonl), so the mop-up skips what is done.
# Part 2: the full lane again on the Stanford account, then account2 (fs_lane_retry.sh: every 30 minutes until it finishes).
cd "$(dirname "$0")" || exit 1
A2A="account1=$HOME/.claude-account1-token.txt"
run() { # poolset instruction batch
  python3 closed_batch.py --backend claude --model claude-fable-5-2 --tokens "$A2A" --jobs fs_jobs_$1_first25.jsonl --out fsout_$1__fable52.jsonl \
    --instruction $2 --batch $3 --workers 2 --timeout 1500 >> fs_gen_fable52_a2a_$1.log 2>&1
  echo "$(date '+%T') fable52 account1 $1: rc $? , $(wc -l < fsout_$1__fable52.jsonl | tr -d ' ') texts in the file (target 150)"
}
run mathse_bounty codex_instruction_generate_latex.txt 3 & P1=$!
run reedsy codex_instruction_generate.txt 2 & P2=$!
wait $P1; wait $P2
echo "LANE_DONE fable52 account1 part $(date '+%F %T'): mathse_bounty $(wc -l < fsout_mathse_bounty__fable52.jsonl | tr -d ' '), reedsy $(wc -l < fsout_reedsy__fable52.jsonl | tr -d ' ') texts"
CLOSED_TOKENS="stanford=$HOME/.claude-stanford-token.txt,account2=$HOME/.claude-account2-token.txt" \
  bash fs_lane_retry.sh 24 1800 claude fable52=claude-fable-5-2 >> fs_lane_fable_20261118.log 2>&1
