#!/bin/bash
# sk3, one card (2026-12-10), after run_fixup_gpu_20261210.sh: reedsy_contest's example rows are replaced by two synthetic ones
# (make_synthetic_examples_reedsy.py) and scored end to end; then every task's fusion summary is printed again.
# usage: setsid nohup bash run_fixup2_gpu_20261210.sh <card> >> logs/fixup2_c<card>.log 2>&1 &      (never cards 1 or 2)
C=$1; case "$C" in ""|1|2|*[!0-9]*) echo "usage: run_fixup2_gpu_20261210.sh <card>   (never cards 1 or 2)"; exit 2;; esac
export HOME=/lfs/skampere3/0/alexspan HF_HOME=/lfs/skampere3/0/shared_hf_cache HF_HUB_CACHE=/lfs/skampere3/0/shared_hf_cache HF_HUB_OFFLINE=1
export HF_MODULES_CACHE=$HOME/.hf_modules XDG_CACHE_HOME=$HOME/.cache VLLM_CACHE_ROOT=$HOME/.cache/vllm TRITON_CACHE_DIR=$HOME/.cache/triton
export NR_REPO=/lfs/skampere3/0/alexspan/norm-research GEMMA4_PATH=/lfs/skampere3/0/shared_hf_cache/models--google--gemma-4-31b-it
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$C
PYD=/lfs/skampere3/0/alexspan/envs/ai_usage/bin/python; PYG=/lfs/skampere3/0/alexspan/envs/gemma4/bin/python
J=$NR_REPO/methods/taste_decomposition/judges; cd $J || exit 1; T=reedsy_contest
led() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$C | job=judges run_fixup2 reedsy examples | $1" >> $NR_REPO/gpu_ledger.txt; }
free_gb() { timeout 25 nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i $C 2>/dev/null | awk -F, '{print int(($1-$2)/1024)}'; }
wait_free() { local n=0 f; while true; do f=$(free_gb); [ -n "$f" ] && [ "$f" -ge $1 ] && return 0; n=$((n+1)); [ $n -ge 240 ] && return 1; sleep 30; done; }
n=0; until grep -q FIXUP_DONE logs/fixup_c$C.log 2>/dev/null; do n=$((n+1)); [ $n -ge 480 ] && { echo "fixup not done after 4 hours"; exit 1; }; sleep 30; done
S=_stale_20261210_reedsy_human_examples; mkdir -p $S; for f in examples/$T.jsonl examples/$T.expected.jsonl ex_out/a_top/$T.npz ex_out/a_full/$T.npz ex_out/dense/$T.json ex_out/$T.full.jsonl; do [ -f $f ] && mv $f $S/$(echo $f | tr / _); done
$PYD make_synthetic_examples_reedsy.py 2>&1 | tail -1
led CLAIM; export PYTHONPYCACHEPREFIX=$J/pycache_empty
wait_free 95; $PYG judge.py a --task $T --set examples --mode top --out ex_out/a_top --util ${UTIL:-.45} > logs/fix2_a_top.log 2>&1; tail -1 logs/fix2_a_top.log | cut -c1-100
wait_free 95; $PYG judge.py a --task $T --set examples --mode full --out ex_out/a_full --util ${UTIL:-.45} > logs/fix2_a_full.log 2>&1; tail -1 logs/fix2_a_full.log | cut -c1-100
$PYD judge.py dense --task $T --set examples --out ex_out/dense > logs/fix2_dense.log 2>&1; tail -1 logs/fix2_dense.log | cut -c1-100
led RELEASE
$PYD judge.py combine --task $T --in examples/$T.jsonl --a ex_out/a_top/$T.npz --dense ex_out/dense/$T.json --out examples/$T.expected.jsonl 2>&1 | tail -1 | cut -c1-260
$PYD judge.py combine --task $T --in examples/$T.jsonl --a ex_out/a_full/$T.npz --dense ex_out/dense/$T.json --out ex_out/$T.full.jsonl 2>&1 | tail -1 | cut -c1-260
echo FIXUP2_DONE
