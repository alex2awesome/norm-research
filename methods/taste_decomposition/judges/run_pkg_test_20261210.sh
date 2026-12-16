#!/bin/bash
# sk3, one card (2026-12-10): run the STAGED PACKAGE on its own. Nothing here points at the project tree: the package directory lies
# outside it, NR_REPO is unset, and JUDGE_FORBID makes judge.py report every file it opens under the project tree.
#   1. every task's example rows: judge (top-k), dense, combine, selftest against the shipped expected scores
#   2. the driver run_judge.sh on one task, with GEMMA4_PATH unset (the judge is then found through the hub cache)
# usage: setsid nohup bash run_pkg_test_20261210.sh <card> <package dir> >> <log> 2>&1 &      (never cards 1 or 2)
C=$1; PKGDIR=$2; case "$C" in ""|1|2|*[!0-9]*) echo "usage: run_pkg_test_20261210.sh <card> <package dir>   (never cards 1 or 2)"; exit 2;; esac
[ -f "$PKGDIR/tasks.json" ] && [ -d "$PKGDIR/repo" ] || { echo "not a staged package: $PKGDIR"; exit 2; }
unset NR_REPO AOPS_DENSE T2_APPROX_TRUNC PRESS_A_CACHE
export HOME=/lfs/skampere3/0/alexspan HF_HOME=/lfs/skampere3/0/shared_hf_cache HF_HUB_CACHE=/lfs/skampere3/0/shared_hf_cache HF_HUB_OFFLINE=1
export HF_MODULES_CACHE=$HOME/.hf_modules XDG_CACHE_HOME=$HOME/.cache VLLM_CACHE_ROOT=$HOME/.cache/vllm TRITON_CACHE_DIR=$HOME/.cache/triton
export GEMMA4_PATH=/lfs/skampere3/0/shared_hf_cache/models--google--gemma-4-31b-it CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$C
export JUDGE_FORBID=/lfs/skampere3/0/alexspan/norm-research PYTHONDONTWRITEBYTECODE=1
PYD=/lfs/skampere3/0/alexspan/envs/ai_usage/bin/python; PYG=/lfs/skampere3/0/alexspan/envs/gemma4/bin/python
LEDGER=/lfs/skampere3/0/alexspan/norm-research/gpu_ledger.txt
led() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$C | job=judges package test | $1" >> $LEDGER; }
free_gb() { timeout 25 nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i $C 2>/dev/null | awk -F, '{print int(($1-$2)/1024)}'; }
wait_free() { local n=0 f; while true; do f=$(free_gb); [ -n "$f" ] && [ "$f" -ge $1 ] && return 0; n=$((n+1)); [ $n -ge 240 ] && return 1; sleep 30; done; }
cd "$PKGDIR" || exit 1; W=$(dirname "$PKGDIR")/pkg_test_work; rm -rf "$W"; mkdir -p "$W"
TASKS=$($PYD -c "import json; print(','.join(r['task'] for r in json.load(open('tasks.json')) if r['has_examples']))")
echo "$(date) package $PKGDIR, tasks with examples: $TASKS"
led CLAIM
wait_free 95 || { echo "no room on card $C"; led RELEASE; exit 1; }
$PYG judge.py a --task $TASKS --set examples --mode top --out $W/a --util ${UTIL:-.45} > $W/a.log 2>&1; tail -1 $W/a.log | cut -c1-200
$PYD judge.py dense --task $TASKS --set examples --out $W/dense > $W/dense.log 2>&1; tail -1 $W/dense.log | cut -c1-200
for t in ${TASKS//,/ }; do
  $PYD judge.py combine --task $t --in tasks/$t/examples.jsonl --a $W/a/$t.npz --dense $W/dense/$t.json --out $W/$t.scores.jsonl > $W/combine_$t.log 2>&1 || { echo "COMBINE_FAILED $t: $(grep -E 'Error' $W/combine_$t.log | tail -1 | cut -c1-200)"; continue; }
  $PYD judge.py selftest --task $t --scores $W/$t.scores.jsonl 2>&1 | tail -1 | cut -c1-240
done
wait_free 95
env -u GEMMA4_PATH PY_JUDGE=$PYG PY_DENSE=$PYD bash run_judge.sh cw_wigleaf_curation tasks/cw_wigleaf_curation/examples.jsonl $W/driver top 2>&1 | tail -1 | cut -c1-200
$PYD judge.py selftest --task cw_wigleaf_curation --scores $W/driver/scores.jsonl 2>&1 | tail -1 | sed 's/^/DRIVER /' | cut -c1-240
led RELEASE
$PYD judge.py describe --task so_bounty 2>&1 | head -12 | cut -c1-160
echo "files read under the project tree: $(cat $W/*.log $W/driver/*.log 2>/dev/null | grep -c JUDGE_FORBID)"; cat $W/*.log $W/driver/*.log 2>/dev/null | grep JUDGE_FORBID | head -5 | cut -c1-600
echo PKG_TEST_DONE
