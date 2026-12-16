#!/bin/bash
# sk3, one card (2026-12-10), after run_validate_gpu_20261210.sh. Two things that run left open:
#   - press_verdict was fitted on the wrong base scores at first (sk3 had no results/press_verdict_A_gemma_base.npz); its frame now
#     comes from the laptop and its heads are refitted, so its judge check is redone here
#   - the top-k judge pass over the example rows stopped because press_verdict had no heads at that minute; it is rerun for all tasks
# then, CPU: check (press), fit-fusion (all tasks, the select-then-report rule), expected example scores (all tasks), summary.
# usage: setsid nohup bash run_fixup_gpu_20261210.sh <card> >> logs/fixup_c<card>.log 2>&1 &      (never cards 1 or 2)
C=$1; case "$C" in ""|1|2|*[!0-9]*) echo "usage: run_fixup_gpu_20261210.sh <card>   (never cards 1 or 2)"; exit 2;; esac
export HOME=/lfs/skampere3/0/alexspan HF_HOME=/lfs/skampere3/0/shared_hf_cache HF_HUB_CACHE=/lfs/skampere3/0/shared_hf_cache HF_HUB_OFFLINE=1
export HF_MODULES_CACHE=$HOME/.hf_modules XDG_CACHE_HOME=$HOME/.cache VLLM_CACHE_ROOT=$HOME/.cache/vllm TRITON_CACHE_DIR=$HOME/.cache/triton
export NR_REPO=/lfs/skampere3/0/alexspan/norm-research GEMMA4_PATH=/lfs/skampere3/0/shared_hf_cache/models--google--gemma-4-31b-it
export AOPS_DENSE=runs/aops_same_approach_dense_llama8b/full_subset_1_0/best_model CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$C
PYD=/lfs/skampere3/0/alexspan/envs/ai_usage/bin/python; PYG=/lfs/skampere3/0/alexspan/envs/gemma4/bin/python
J=$NR_REPO/methods/taste_decomposition/judges; cd $J || exit 1
led() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$C | job=judges run_fixup $1 | $2" >> $NR_REPO/gpu_ledger.txt; }
free_gb() { timeout 25 nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i $C 2>/dev/null | awk -F, '{print int(($1-$2)/1024)}'; }
wait_free() { local n=0 f; while true; do f=$(free_gb); [ -n "$f" ] && [ "$f" -ge $1 ] && return 0; n=$((n+1)); [ $n -ge 240 ] && return 1; sleep 30; done; }
n=0; until grep -q VALIDATE_DONE logs/validate_c$C.log 2>/dev/null; do n=$((n+1)); [ $n -ge 480 ] && { echo "validation chain not done after 4 hours"; exit 1; }; sleep 30; done
TASKS=$(for f in heads/*.metrics.json; do basename $f .metrics.json; done | paste -sd, -)
S=_stale_20261210_press_llama70b_base; mkdir -p $S/a_check_full $S/ex_a_top
[ -f a_check_full/press_verdict.npz ] && mv a_check_full/press_verdict.* $S/a_check_full/
ls ex_out/a_top/*.npz >/dev/null 2>&1 && mv ex_out/a_top/*.npz $S/ex_a_top/
$PYD judge.py make-examples --task press_verdict --n 2 | tail -1
led "press judge check + examples top-k" CLAIM
export PYTHONPYCACHEPREFIX=$J/pycache_empty
wait_free 95; $PYG judge.py a --task press_verdict --set refs --n 40 --mode top --out a_check --util ${UTIL:-.45} > logs/fix_a_press_top.log 2>&1; tail -1 logs/fix_a_press_top.log | cut -c1-120
wait_free 95; $PYG judge.py a --task press_verdict --set refs --n 8 --mode full --out a_check_full --util ${UTIL:-.45} > logs/fix_a_press_full.log 2>&1; tail -1 logs/fix_a_press_full.log | cut -c1-120
wait_free 95; JUDGE_TRACE=$J/logs/trace_a.txt $PYG judge.py a --task $TASKS --set examples --mode top --out ex_out/a_top --util ${UTIL:-.45} > logs/fix_ex_a_top.log 2>&1; tail -1 logs/fix_ex_a_top.log | cut -c1-120
wait_free 95; JUDGE_TRACE=$J/logs/trace_a.txt $PYG judge.py a --task press_verdict --set examples --mode full --out ex_out/a_full --util ${UTIL:-.45} > logs/fix_ex_a_press_full.log 2>&1; tail -1 logs/fix_ex_a_press_full.log | cut -c1-120
[ -f ex_out/dense/press_verdict.json ] || JUDGE_TRACE=$J/logs/trace_d.txt $PYD judge.py dense --task press_verdict --set examples --out ex_out/dense > logs/fix_ex_dense_press.log 2>&1
led "press judge check + examples top-k" RELEASE
$PYD judge.py check --task press_verdict --a a_check/press_verdict.npz --dense refs_dense/press_verdict.json 2>&1 | grep '^CHECK' | cut -c1-500
$PYD judge.py check --task press_verdict --a a_check_full/press_verdict.npz 2>&1 | grep '^CHECK' | sed 's/^CHECK/CHECK_FULL/' | cut -c1-300
for t in ${TASKS//,/ }; do
  $PYD judge.py fit-fusion --task $t 2>&1 | tail -1 | cut -c1-300
  JUDGE_TRACE=$J/logs/trace_c.txt $PYD judge.py combine --task $t --in examples/$t.jsonl --a ex_out/a_top/$t.npz --dense ex_out/dense/$t.json --out examples/$t.expected.jsonl 2>&1 | tail -1 | cut -c1-260
  JUDGE_TRACE=$J/logs/trace_c.txt $PYD judge.py combine --task $t --in examples/$t.jsonl --a ex_out/a_full/$t.npz --dense ex_out/dense/$t.json --out ex_out/$t.full.jsonl 2>&1 | tail -1 | cut -c1-200
done
python3 summary.py
echo FIXUP_DONE
