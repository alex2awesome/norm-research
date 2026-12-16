#!/bin/bash
# ROB-1b judge-sweep lane: runs a colon-separated list of judges sequentially on one
# GPU. Per judge: smoke (40/cell) -> NA-rate gate -> full pass. Separate python
# process per stage (clean EngineCore teardown).
#   usage: GPU=4 LANE=a JUDGES="models--microsoft--phi-4|phi4|; ..." rob1b_lane.sh
# JUDGES = semicolon list of dir|tag|extra_env triples.
set -u
export HOME=/lfs/skampere3/0/alexspan
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=${GPU:?}
export VLLM_WORKER_MULTIPROC_METHOD=spawn
NR=/lfs/skampere3/0/alexspan/norm-research
PY=/lfs/skampere3/0/alexspan/envs/gemma4/bin/python
ts () { date -u +%Y-%m-%dT%H:%M:%SZ; }
echo "$(ts) | cell=ROB-1b judge sweep lane $LANE | GPU=$GPU | agent=claude-main | job=rob1b_$LANE | CLAIM" >> $NR/gpu_ledger.txt

IFS=';' read -ra SPECS <<< "${JUDGES:?}"
for spec in "${SPECS[@]}"; do
  IFS='|' read -r jdir jtag jextra <<< "$spec"
  [ -z "$jdir" ] && continue
  if [ -f "$NR/outputs/rob1_${jtag}_banks_so_bounty/anchor_battery.json" ]; then
    echo "[$jtag] already complete, skip"; continue
  fi
  smoke_log=$NR/outputs/rob1b_${jtag}_smoke.log
  full_log=$NR/outputs/rob1b_${jtag}_full.log
  echo "[$jtag] SMOKE START $(ts)"
  env JUDGE_DIR="$jdir" JUDGE_TAG="$jtag" $jextra \
    $PY $NR/datasets/stackoverflow-votes/rob1b_judge_multi.py \
    --tasks mathse_bounty,so_bounty --smoke 40 --util ${UTIL:-0.85} --max-model-len ${MAXLEN:-8192} > "$smoke_log" 2>&1
  rc=$?
  if [ $rc -ne 0 ] || ! grep -q "SMOKE_DONE" "$smoke_log"; then
    echo "[$jtag] SMOKE FAILED rc=$rc $(ts)"; continue
  fi
  # gate: reject if either cell's overall NA >= .90 (dead readout)
  bad=$(grep -oE "NA=0\.9[0-9]+|NA=1\.0" "$smoke_log" | head -1)
  if [ -n "$bad" ]; then
    echo "[$jtag] GATE FAILED ($bad) $(ts)"; continue
  fi
  echo "[$jtag] FULL START $(ts)"
  env JUDGE_DIR="$jdir" JUDGE_TAG="$jtag" $jextra \
    $PY $NR/datasets/stackoverflow-votes/rob1b_judge_multi.py \
    --tasks mathse_bounty,so_bounty --util ${UTIL:-0.85} --max-model-len ${MAXLEN:-8192} > "$full_log" 2>&1
  rc=$?
  grep -q "BOUNTY_BANKS_SCORE_DONE" "$full_log" \
    && echo "[$jtag] FULL DONE $(ts)" || echo "[$jtag] FULL FAILED rc=$rc $(ts)"
done
echo "$(ts) | GPU=$GPU | job=rob1b_$LANE | RELEASE" >> $NR/gpu_ledger.txt
echo "ROB1B_LANE_${LANE}_DONE $(ts)"
