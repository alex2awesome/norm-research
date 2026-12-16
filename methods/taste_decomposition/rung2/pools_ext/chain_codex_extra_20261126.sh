#!/bin/bash
# laptop: once each Codex team driver now running has exited, run the same model again on the prompt sets it does not have yet:
# the three first-wave prompt sets (first3: mathse, jokes, wp_stories; five tasks) and #HashtagWars (hashtag), so every Codex writer reaches all
# 28 prompt sets / 35 tasks (2026-11-26: no more launches for Opus; more for every other model).
# 2026-11-26 03:05, relaunched (the first launch was stopped while still waiting): first3 only. #HashtagWars is left out for the team writers:
# its first 16 prompts are one hashtag, so an agent would write 16 jokes for the same hashtag in one context; Sonnet's run on it (tag ag3)
# was dropped from the team figures for that reason (notes/2026-11-20__null_results_log_paper3.md). The open models write it (separate calls).
# The four models run in parallel; each waits only for its own driver. Log: <run folder>/driver_extra.stdout
cd "$(dirname "$0")"
PIDS=()
for spec in gpt6luna:gpt-6-luna:gpt6luna_teams_20261125 gpt61terra:gpt-6.1-terra:gpt61terra_teams_20261125 gpt62sol:gpt-6.2-sol:gpt62sol_teams_20261126 gpt62astra:gpt-6.2-astra:gpt62astra_teams_20261126; do
  K=${spec%%:*}; R=${spec#*:}; MOD=${R%%:*}; DIR=${R#*:}
  (
    while pgrep -f "^[^ ]*[Pp]ython[^ ]* codex_teams_driver_20261125.py --key $K " > /dev/null; do sleep 120; done
    echo "$(date '+%F %T') $K: earlier driver gone; starting first3" >> $DIR/driver_extra.stdout
    python3 codex_teams_driver_20261125.py --key $K --model $MOD --effort low --parallel 2 --groups first3 >> $DIR/driver_extra.stdout 2>&1
    echo "$(date '+%F %T') $K: EXTRA_DONE rc=$?" >> $DIR/driver_extra.stdout
  ) &
  PIDS+=($!)
done
for p in "${PIDS[@]}"; do wait $p; done
echo "CHAIN_DONE $(date '+%F %T')"
