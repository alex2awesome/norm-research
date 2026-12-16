#!/bin/bash
# laptop: Codex generation trial for the second-wave pool sets, two lanes (50 pools x 6 conditions each)
cd "$(dirname "$0")"
run() { python3 codex_batch.py --jobs codex_jobs_$1.jsonl --out codex_out_$1.jsonl --instruction $2 --batch $3 --workers 2 --timeout 1200 > codex_gen_$1.log 2>&1; }
( run so codex_instruction_generate_latex.txt 3; run so_bounty codex_instruction_generate_latex.txt 3; run mathse_accepted codex_instruction_generate_latex.txt 2; echo LANE_A_DONE ) > codex_lane_a.log 2>&1 &
( run bbc codex_instruction_generate.txt 6; run tweets codex_instruction_generate.txt 6; run homepage codex_instruction_generate.txt 6; run rr_blurb codex_instruction_generate.txt 6; run wigleaf codex_instruction_generate.txt 3; echo LANE_B_DONE ) > codex_lane_b.log 2>&1 &
wait
