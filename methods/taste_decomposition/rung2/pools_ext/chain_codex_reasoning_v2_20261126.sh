#!/bin/bash
# laptop, 2026-11-26 16:10: Codex reasoning-effort ladders, replacing chain_codex_reasoning_20261126.sh (stopped while still waiting; it had launched
# nothing). 2026-11-26: full speed, with a small downsample for Astra, after the weekly Codex meter read 46% used at 15:56 and
# the full plan (Sol and Luna at 16 prompts, Astra at 8) projected to about 110% of a week.
#   GPT-6.2 Sol    8 prompts per set, plain + veryhuman, efforts low..max, all 28 prompt sets: 560 calls (about 22% of the week)
#   GPT-6.2 Astra  4 prompts per set (the first 4 of Sol's 8), plain only, same efforts and sets: 140 calls (about 6%)
#   GPT-6 Luna     dropped
# Both start now, beside the team drivers (no 5-hour window on this plan: rate_limits.secondary is null). Each driver runs set-major with effort
# innermost, so a stop drops the last prompt sets, never an effort.
# Budget stop: every 5 minutes the weekly meter (rate_limits.primary.used_percent, window 10080 min, in the newest ~/.codex session file) is read;
# at >= STOP_PCT the two reasoning drivers are stopped (the team drivers are never touched; they need about 19% more), then --collect writes the
# candidate files from the replies so far. Log: chain_codex_reasoning_v2.log
cd "$(dirname "$0")"
STOP_PCT=${STOP_PCT:-90}
LOG=chain_codex_reasoning_v2.log
G="mathse so patpeer short_nohash humor wigleaf mathacc code2 law press peer2 reedsy short3 kindle first3 hashtag"
E="low medium high xhigh max"
say() { echo "$(date '+%F %T') $*" >> $LOG; }
meter() {   # newest weekly used_percent across today's and yesterday's session files
  python3 - <<'EOF'
import glob, json, os, datetime as dt
d = dt.date.today(); fs = []
for k in (0, 1):
    x = d - dt.timedelta(days=k); fs += glob.glob(os.path.expanduser("~/.codex/sessions/%s/*.jsonl" % x.strftime("%Y/%m/%d")))
best = None
for f in sorted(fs, key=os.path.getmtime, reverse=True)[:15]:
    for l in open(f, errors="replace"):
        if '"rate_limits"' not in l: continue
        try: p = json.loads(l).get("payload") or {}
        except ValueError: continue
        r = (p.get("rate_limits") or {}).get("primary") or {}
        if r.get("window_minutes") == 10080 and r.get("used_percent") is not None:
            v = float(r["used_percent"]); best = v if best is None else max(best, v)
print("" if best is None else best)
EOF
}
say "START stop at ${STOP_PCT}% used; meter now $(meter)%"
python3 codex_reasoning_effort_20261126.py --model gpt-6.2-sol --key gpt62solrsn --groups $G --n-prompts 8 --conditions plain veryhuman \
  --efforts $E --parallel 3 --max-limit-waits 600 >> gpt62sol_reasoning_20261126/driver.stdout 2>&1 &
P_SOL=$!
mkdir -p gpt62astra_reasoning_20261126
python3 codex_reasoning_effort_20261126.py --model gpt-6.2-astra --key gpt62astrarsn --groups $G --n-prompts 4 --conditions plain \
  --efforts $E --parallel 2 --max-limit-waits 600 >> gpt62astra_reasoning_20261126/driver.stdout 2>&1 &
P_AST=$!
say "launched sol pid $P_SOL (8 prompts, plain+veryhuman), astra pid $P_AST (4 prompts, plain)"
STOPPED=0; n=0
while kill -0 $P_SOL 2>/dev/null || kill -0 $P_AST 2>/dev/null; do
  sleep 300; n=$((n+1)); m=$(meter)
  [ $((n % 6)) -eq 0 ] && say "meter ${m}% used; sol $(kill -0 $P_SOL 2>/dev/null && echo running || echo done), astra $(kill -0 $P_AST 2>/dev/null && echo running || echo done)"
  if [ -n "$m" ] && python3 -c "import sys; sys.exit(0 if float('$m') >= $STOP_PCT else 1)"; then
    say "BUDGET_STOP meter ${m}% >= ${STOP_PCT}%: stopping the reasoning drivers"
    kill $P_SOL $P_AST 2>/dev/null; STOPPED=1; break
  fi
done
wait $P_SOL 2>/dev/null; say "sol driver ended"
wait $P_AST 2>/dev/null; say "astra driver ended"
if [ $STOPPED -eq 1 ]; then
  sleep 60
  python3 codex_reasoning_effort_20261126.py --model gpt-6.2-sol --key gpt62solrsn --groups $G --n-prompts 8 --conditions plain veryhuman --efforts $E --collect >> gpt62sol_reasoning_20261126/driver.stdout 2>&1
  python3 codex_reasoning_effort_20261126.py --model gpt-6.2-astra --key gpt62astrarsn --groups $G --n-prompts 4 --conditions plain --efforts $E --collect >> gpt62astra_reasoning_20261126/driver.stdout 2>&1
  say "collected after the budget stop"
fi
say "REASONING_V2_DONE meter $(meter)%"
