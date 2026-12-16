#!/bin/bash
# sk3, second card of the generator size ladder (2026-11-18). usage: lane_sizes_b_20261118.sh <card> [judge util, default .45]   (never card 1 or 2)
#  1. fill in the pool sets whose engine failed at start-up on the first card ("No available memory for the cache blocks": memory on the
#     shared card moved while the engine was loading) for llama1b, gemma4b, gemma12b; up to three tries each; generation resumes.
#  2. judge and dense-score those three sizes under the tag "osize2".
#  3. wait (up to 14 h) for closed_ready_20261118.txt, which holds the comma-separated closed-model families whose candidate files have
#     been copied here, then score them under the tag "csize".
#  4. when gpt-5.6-sol's three new pool sets are complete (codex_out_{patent_outcome,mathse_bounty,reedsy}.jsonl, 300 lines each), score
#     them under the existing tag "codex".
# One engine at a time on the card; every engine exits. Markers: FILL_OK|FILL_INCOMPLETE <family>, LANE_B_OSIZE2_DONE, LANE_B_CSIZE_DONE, LANE_B_DONE, LANE_B_FAILED <step>
C=$1; JU=${2:-.45}
case "$C" in ""|1|2) echo "usage: lane_sizes_b_20261118.sh <card> [judge util]   (cards 1 and 2 are kept free)"; exit 2;; esac
NR=/lfs/skampere3/0/alexspan/norm-research; P=$NR/methods/taste_decomposition/rung2/pools_ext; cd $P || exit 1
POOLSETS="hashtagwars_verdict bbc homepage patent_outcome so mathse_bounty peer_curation reedsy"
TASKS="patent_outcome homepage_curation_storygrouped bbc_mostread reedsy_contest so_votes hashtagwars_verdict so_accepted mathse_bounty peer_bestpaper"
PY=/lfs/skampere3/0/alexspan/envs/gemma4/bin/python
rows() { $PY -c "import csv, sys; csv.field_size_limit(10 ** 9); print(sum(1 for _ in csv.DictReader(open(sys.argv[1]))))" "$1" 2>/dev/null || echo 0; }
echo "=== $(date) lane_sizes_b card $C (judge util $JU)"
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$C | job=lane_sizes_b generator size ladder (fill-in + scoring) | CLAIM" >> $NR/gpu_ledger.txt
FILL=""
for spec in "llama1b .12" "gemma4b .16" "gemma12b .25"; do
  set -- $spec; F=$1; U=$2
  for try in 1 2 3; do
    GPU_MEM_UTIL=$U bash ./run_gen_sizes.sh $F $C 50 $POOLSETS > gen_sizes_fill_${F}_try$try.log 2>&1
    grep -q "^FAILED $F" gen_sizes_fill_${F}_try$try.log || break
    sleep 60
  done
  SHORT=""; for PS in $POOLSETS; do [ "$(rows candidates_${PS}_$F.csv)" -ge 295 ] || SHORT="$SHORT $PS($(rows candidates_${PS}_$F.csv))"; done
  if [ -z "$SHORT" ]; then echo "FILL_OK $F $(date)"; FILL="$FILL,$F"; else echo "FILL_INCOMPLETE $F:$SHORT"; FILL="$FILL,$F"; fi
done
FILL=${FILL#,}
echo "=== $(date) scoring $FILL under osize2"
bash run_score_v2.sh $C $JU osize2 $FILL $TASKS > score_osize2.log 2>&1
BAD=""; for T in $TASKS; do grep -q "BANK_OK $T" score_osize2.log && grep -q "DENSE_OK $T" score_osize2.log || BAD="$BAD $T"; done
[ -z "$BAD" ] && echo "LANE_B_OSIZE2_DONE $(date)" || echo "LANE_B_FAILED osize2 scoring:$BAD (see score_osize2.log)"
echo "=== $(date) waiting for closed_ready_20261118.txt"
for i in $(seq 1 840); do [ -s closed_ready_20261118.txt ] && break; sleep 60; done
if [ -s closed_ready_20261118.txt ]; then
  CF=$(tr -d ' \n' < closed_ready_20261118.txt); echo "=== $(date) scoring closed models $CF under csize"
  bash run_score_v2.sh $C $JU csize $CF $TASKS > score_csize.log 2>&1
  BAD=""; for T in $TASKS; do grep -q "BANK_OK $T" score_csize.log && grep -q "DENSE_OK $T" score_csize.log || BAD="$BAD $T"; done
  [ -z "$BAD" ] && echo "LANE_B_CSIZE_DONE $CF $(date)" || echo "LANE_B_FAILED csize scoring:$BAD (see score_csize.log)"
else
  echo "LANE_B_FAILED no closed_ready_20261118.txt after 14 h"
fi
OK=1; for PS in patent_outcome mathse_bounty reedsy; do [ "$(wc -l < codex_out_$PS.jsonl 2>/dev/null || echo 0)" -ge 290 ] || OK=0; done
if [ $OK = 1 ]; then
  echo "=== $(date) scoring gpt-5.6-sol's three new pool sets under codex"
  bash run_score_v2.sh $C $JU codex codex patent_outcome mathse_bounty reedsy_contest > score_codex_sizes.log 2>&1
  grep -c -E "BANK_OK|DENSE_OK" score_codex_sizes.log | xargs echo "codex scoring OK lines (of 6):"
else
  echo "LANE_B_NOTE gpt-5.6-sol's new pool sets are not complete; not scored: $(wc -l codex_out_patent_outcome.jsonl codex_out_mathse_bounty.jsonl codex_out_reedsy.jsonl 2>/dev/null | head -3 | tr '\n' ' ')"
fi
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$C | job=lane_sizes_b | RELEASE rc=0" >> $NR/gpu_ledger.txt
echo "LANE_B_DONE $(date)"
