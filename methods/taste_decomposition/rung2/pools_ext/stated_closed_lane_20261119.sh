#!/bin/bash
# Stated-criteria experiment (2026-11-19): closed-weight generation, one model per lane, one closed_batch.py run per pool set and condition.
# usage: stated_closed_lane_20261119.sh <backend claude|codex> <family>=<model>
#   claude: CLOSED_TOKENS must name the account(s) (non-Fable Claude models: account1 only);  codex: the client's login (CODEX_HOME)
# Resumable (finished ids are skipped). A usage limit stops the lane with LANE_QUOTA (exit 75).
cd "$(dirname "$0")" || exit 1
BACKEND=$1; FAM=${2%%=*}; MODEL=${2#*=}; J=stated_criteria/jobs; O=stated_criteria/out; mkdir -p $O
[ "$BACKEND" = claude ] && [ -z "$CLOSED_TOKENS" ] && { echo "set CLOSED_TOKENS"; exit 2; }
for spec in "bbc codex_instruction_generate.txt 6" "homepage codex_instruction_generate.txt 6" "patent_outcome codex_instruction_generate.txt 6" "hashtagwars_verdict codex_instruction_generate.txt 10" \
            "peer_curation codex_instruction_generate.txt 5" "so codex_instruction_generate_latex.txt 3" "mathse_bounty codex_instruction_generate_latex.txt 3" "reedsy codex_instruction_generate.txt 2"; do
  set -- $spec; PS=$1; INSTR=$2; B=$3
  for f in $J/stated_jobs_${PS}__*.jsonl; do
    C=$(basename $f .jsonl); C=${C#stated_jobs_${PS}__}; OUT=$O/stated_out_${PS}__${C}__$FAM.jsonl
    echo "=== $(date '+%F %T') $FAM $PS $C" >> stated_closed_$FAM.log
    if [ "$BACKEND" = claude ]; then
      python3 closed_batch.py --backend claude --model $MODEL --tokens "$CLOSED_TOKENS" --jobs $f --out $OUT --instruction $INSTR --batch $B --workers ${CLOSED_WORKERS:-2} --timeout 1500 >> stated_closed_$FAM.log 2>&1
    else
      python3 closed_batch.py --backend codex --model $MODEL --jobs $f --out $OUT --instruction $INSTR --batch $B --workers ${CLOSED_WORKERS:-2} --timeout 1500 >> stated_closed_$FAM.log 2>&1
    fi
    rc=$?
    [ $rc -eq 75 ] && { echo "LANE_QUOTA $FAM stopped at $PS $C $(date '+%F %T')"; exit 75; }
    echo "$(date '+%T') $FAM $PS $C: $(wc -l < $OUT 2>/dev/null | tr -d ' ') of $(wc -l < $f | tr -d ' ') jobs (rc $rc)"
  done
done
echo "STATED_CLOSED_DONE $FAM $(date '+%F %T')"
