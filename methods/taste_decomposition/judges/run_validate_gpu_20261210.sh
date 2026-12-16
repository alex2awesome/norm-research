#!/bin/bash
# sk3, one card (2026-12-10): after the dense run on the reference rows (run_refs_gpu.sh) and the head fits are done:
#   1. judge of record on reference rows: top-k criteria on N_TOP rows, the full bank on N_FULL rows; `check` against the stored scores
#   2. fit-fusion for every task
#   3. example rows of every task scored end to end (judge top-k, dense, combine) -> examples/<task>.expected.jsonl; files read are traced
# usage: setsid nohup bash run_validate_gpu_20261210.sh <card> >> logs/validate_c<card>.log 2>&1 &      (never cards 1 or 2)
C=$1; case "$C" in ""|1|2|*[!0-9]*) echo "usage: run_validate_gpu_20261210.sh <card>   (never cards 1 or 2)"; exit 2;; esac
export HOME=/lfs/skampere3/0/alexspan HF_HOME=/lfs/skampere3/0/shared_hf_cache HF_HUB_CACHE=/lfs/skampere3/0/shared_hf_cache HF_HUB_OFFLINE=1
export HF_MODULES_CACHE=$HOME/.hf_modules XDG_CACHE_HOME=$HOME/.cache VLLM_CACHE_ROOT=$HOME/.cache/vllm TRITON_CACHE_DIR=$HOME/.cache/triton
export NR_REPO=/lfs/skampere3/0/alexspan/norm-research GEMMA4_PATH=/lfs/skampere3/0/shared_hf_cache/models--google--gemma-4-31b-it
export AOPS_DENSE=runs/aops_same_approach_dense_llama8b/full_subset_1_0/best_model CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$C
PYD=/lfs/skampere3/0/alexspan/envs/ai_usage/bin/python; PYG=/lfs/skampere3/0/alexspan/envs/gemma4/bin/python
J=$NR_REPO/methods/taste_decomposition/judges; cd $J || exit 1; mkdir -p logs a_check a_check_full ex_out pycache_empty
led() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$C | job=judges run_validate $1 | $2" >> $NR_REPO/gpu_ledger.txt; }
free_gb() { timeout 25 nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i $C 2>/dev/null | awk -F, '{print int(($1-$2)/1024)}'; }
wait_free() { local n=0 f; while true; do f=$(free_gb); [ -n "$f" ] && [ "$f" -ge $1 ] && return 0; n=$((n+1)); [ $n -ge 240 ] && return 1; sleep 30; done; }
n=0; until grep -q REFS_GPU_DONE logs/refs_gpu_c$C.log 2>/dev/null && grep -q FIT_ALL_DONE logs/fit_all.log 2>/dev/null; do n=$((n+1)); [ $n -ge 480 ] && { echo "dense run or fits not done after 4 hours"; exit 1; }; sleep 30; done
TASKS=$(for f in heads/*.metrics.json; do t=$(basename $f .metrics.json); [ -f refs_dense/$t.json ] && echo $t; done | paste -sd, -)
echo "$(date) tasks: $TASKS"
led "judge check + examples" CLAIM
wait_free 95 || { echo "no room on card $C"; led "judge check + examples" RELEASE; exit 1; }
$PYG judge.py a --task $TASKS --set refs --n ${N_TOP:-40} --mode top --out a_check --util ${UTIL:-.45} > logs/a_check_top.log 2>&1; tail -1 logs/a_check_top.log | cut -c1-200
wait_free 95; $PYG judge.py a --task $TASKS --set refs --n ${N_FULL:-8} --mode full --out a_check_full --util ${UTIL:-.45} > logs/a_check_full.log 2>&1; tail -1 logs/a_check_full.log | cut -c1-200
for t in ${TASKS//,/ }; do
  [ -f a_check/$t.npz ] && $PYD judge.py check --task $t --a a_check/$t.npz --dense refs_dense/$t.json 2>&1 | grep '^CHECK' | cut -c1-700
  [ -f a_check_full/$t.npz ] && $PYD judge.py check --task $t --a a_check_full/$t.npz 2>&1 | grep '^CHECK' | sed 's/^CHECK/CHECK_FULL/' | cut -c1-400
  $PYD judge.py fit-fusion --task $t 2>&1 | tail -1 | cut -c1-400
  $PYD judge.py make-examples --task $t --n 2 2>&1 | tail -1
done
# examples end to end; every project file read is listed in logs/trace_*.txt (sources are read, not cached bytecode)
export PYTHONPYCACHEPREFIX=$J/pycache_empty
wait_free 95; JUDGE_TRACE=$J/logs/trace_a.txt $PYG judge.py a --task $TASKS --set examples --mode top --out ex_out/a_top --util ${UTIL:-.45} > logs/ex_a_top.log 2>&1; tail -1 logs/ex_a_top.log | cut -c1-200
wait_free 95; JUDGE_TRACE=$J/logs/trace_a.txt $PYG judge.py a --task $TASKS --set examples --mode full --out ex_out/a_full --util ${UTIL:-.45} > logs/ex_a_full.log 2>&1; tail -1 logs/ex_a_full.log | cut -c1-200
JUDGE_TRACE=$J/logs/trace_d.txt $PYD judge.py dense --task $TASKS --set examples --out ex_out/dense > logs/ex_dense.log 2>&1; tail -1 logs/ex_dense.log | cut -c1-200
led "judge check + examples" RELEASE
for t in ${TASKS//,/ }; do
  JUDGE_TRACE=$J/logs/trace_c.txt $PYD judge.py combine --task $t --in examples/$t.jsonl --a ex_out/a_top/$t.npz --dense ex_out/dense/$t.json --out examples/$t.expected.jsonl 2>&1 | tail -1 | cut -c1-300
  JUDGE_TRACE=$J/logs/trace_c.txt $PYD judge.py combine --task $t --in examples/$t.jsonl --a ex_out/a_full/$t.npz --dense ex_out/dense/$t.json --out ex_out/$t.full.jsonl 2>&1 | tail -1 | cut -c1-300
done
echo VALIDATE_DONE
