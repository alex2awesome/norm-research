#!/bin/bash
# sk3, CPU (2026-12-10): after a restage that only adds files to repo/, redo the combine + selftest of every task from the judge and dense
# outputs of the last run_pkg_test_20261210.sh (pkg_test_work/). Same isolation as that script.
# usage: bash run_pkg_retest_cpu_20261210.sh <package dir>
PKGDIR=$1; [ -f "$PKGDIR/tasks.json" ] && [ -d "$PKGDIR/repo" ] || { echo "not a staged package: $PKGDIR"; exit 2; }
unset NR_REPO AOPS_DENSE T2_APPROX_TRUNC PRESS_A_CACHE GEMMA4_PATH
export HOME=/lfs/skampere3/0/alexspan HF_HUB_OFFLINE=1 JUDGE_FORBID=/lfs/skampere3/0/alexspan/norm-research PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8
PYD=/lfs/skampere3/0/alexspan/envs/ai_usage/bin/python; cd "$PKGDIR" || exit 1; W=$(dirname "$PKGDIR")/pkg_test_work; ok=0; bad=0
for t in $($PYD judge.py list); do
  if $PYD judge.py combine --task $t --in tasks/$t/examples.jsonl --a $W/a/$t.npz --dense $W/dense/$t.json --out $W/$t.scores.jsonl > $W/combine_$t.log 2>&1 && $PYD judge.py selftest --task $t --scores $W/$t.scores.jsonl > $W/selftest_$t.log 2>&1; then ok=$((ok+1)); else bad=$((bad+1)); echo "FAILED $t: $(grep -E 'Error|SELFTEST_FAILED' $W/combine_$t.log $W/selftest_$t.log | tail -1 | cut -c1-260)"; fi
done
echo "selftest passed: $ok tasks, failed: $bad; files read under the project tree: $(cat $W/combine_*.log $W/selftest_*.log | grep -c JUDGE_FORBID)"
$PYD judge.py describe --task so_bounty 2>&1 | head -14 | cut -c1-150
echo PKG_RETEST_DONE
