#!/bin/bash
# laptop: Codex reasoning-effort ladders (codex_reasoning_effort_20261126.py), queued behind the Codex team drivers because the weekly Codex
# window is the limit (pilot 2026-11-26: the four team drivers use about 10% of the window an hour; it resets Wed Dec 2, 16:13 PST).
# Order: GPT-6.2 Sol, then GPT-6 Luna, then GPT-6.2 Astra (8 prompts per set), one at a time, so each model finishes whole before the next
# starts. Every model: all 28 prompt sets (the 14 groups + first3 + hashtag), two conditions (plain, veryhuman; expanded,
# with smaller samples where needed), efforts low medium high xhigh max (xhigh gives ~560 reasoning tokens per reply in the pilot; max 1.8k to 5.2k, the
# Qwen 3 range). A usage-limit reply pauses 20 minutes; up to 600 pauses per chunk, so a run waits out the weekly reset instead of giving up.
cd "$(dirname "$0")"
G="mathse so patpeer short_nohash humor wigleaf mathacc code2 law press peer2 reedsy short3 kindle first3 hashtag"
while pgrep -f "^[^ ]*[Pp]ython[^ ]* codex_teams_driver_20261125.py " > /dev/null || pgrep -f "^bash chain_codex_extra_20261126.sh" > /dev/null; do sleep 300; done
echo "$(date '+%F %T') team drivers done; starting the reasoning ladders"
for spec in gpt-6.2-sol:gpt62solrsn:16 gpt-6-luna:gpt6lunarsn:16 gpt-6.2-astra:gpt62astrarsn:8; do
  MOD=${spec%%:*}; R=${spec#*:}; K=${R%%:*}; NP=${R#*:}; RUN=${K%rsn}_reasoning_20261126; mkdir -p $RUN
  echo "$(date '+%F %T') $MOD start ($NP prompts per set)"
  python3 codex_reasoning_effort_20261126.py --model $MOD --key $K --groups $G --n-prompts $NP --conditions plain veryhuman \
    --efforts low medium high xhigh max --parallel 2 --max-limit-waits 600 >> $RUN/driver.stdout 2>&1
  echo "$(date '+%F %T') $MOD done rc=$?"
done
echo "REASONING_CHAIN_DONE $(date '+%F %T')"
