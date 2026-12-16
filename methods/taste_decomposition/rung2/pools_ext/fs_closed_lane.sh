#!/bin/bash
# laptop or box: one lane of closed-weight generation under "chat prompt plus the same examples" (2026-11-18; closed_lane.sh with the fs job files).
# Jobs fs_jobs_<poolset>.jsonl (build_fs_jobs.py), outputs fsout_<poolset>__<family>.jsonl, log fs_gen_<family>.log; then fs_to_candidates.py.
# usage: fs_closed_lane.sh <backend> <family>=<model> [<family>=<model> ...]
#   backend claude: accounts in a fixed order, account1 first, then account2 (CLOSED_TOKENS overrides)
#   backend codex : the client's own login (CODEX_HOME selects the account)
# Per model, the eight pool sets of the ladder in turn (50 pools x 6 conditions each; #HashtagWars 1,200). Resumable: finished ids are skipped.
# A usage limit on every account stops the lane with LANE_QUOTA (exit 75); run the same command again later.
cd "$(dirname "$0")" || exit 1
BACKEND=$1; shift
TOK=${CLOSED_TOKENS:-account1=$HOME/.claude-account1-token.txt,account2=$HOME/.claude-account2-token.txt}
for fm in "$@"; do
  FAM=${fm%%=*}; MODEL=${fm#*=}
  for spec in "bbc codex_instruction_generate.txt 6" "homepage codex_instruction_generate.txt 6" "patent_outcome codex_instruction_generate.txt 6" \
              "hashtagwars_verdict codex_instruction_generate.txt 6" "peer_curation codex_instruction_generate.txt 6" \
              "so codex_instruction_generate_latex.txt 3" "mathse_bounty codex_instruction_generate_latex.txt 3" "reedsy codex_instruction_generate.txt 2"; do
    set -- $spec; PS=$1; INSTR=$2; B=$3
    echo "=== $(date '+%F %T') $FAM $PS" >> fs_gen_$FAM.log
    if [ "$BACKEND" = claude ]; then
      python3 closed_batch.py --backend claude --model $MODEL --tokens "$TOK" --jobs fs_jobs_$PS.jsonl --out fsout_${PS}__$FAM.jsonl --instruction $INSTR --batch $B --workers ${CLOSED_WORKERS:-2} --timeout 1500 >> fs_gen_$FAM.log 2>&1
    else
      python3 closed_batch.py --backend codex --model $MODEL --jobs fs_jobs_$PS.jsonl --out fsout_${PS}__$FAM.jsonl --instruction $INSTR --batch $B --workers ${CLOSED_WORKERS:-2} --timeout 1500 >> fs_gen_$FAM.log 2>&1
    fi
    rc=$?
    [ $rc -eq 75 ] && { echo "LANE_QUOTA $FAM stopped at $PS $(date '+%F %T')"; exit 75; }
    echo "$(date '+%T') $FAM $PS: $(wc -l < fsout_${PS}__$FAM.jsonl 2>/dev/null | tr -d ' ') of $(wc -l < fs_jobs_$PS.jsonl | tr -d ' ') jobs (rc $rc)"
  done
  echo "MODEL_DONE $FAM $(date '+%F %T')"
done
echo "LANE_DONE $*"
