#!/bin/bash
# sk3, 2026-11-20. Training-cause experiment (G4), step 3: LoRA preference tuning of Tulu 3 8B (supervised) on train/pairs_<label>.jsonl
# (train_dpo_20261120.py, env ai_usage). Waits for train/pairs.ready (written on the laptop and copied here).
#   smoke: crit, seed 1, 20 steps (checks the set-up end to end)
#   then 9 runs: crit, full, random x seeds 1, 2, 3; at most TWO at once, each on its own card with no other compute process.
# Memory x time: about 60 GB per run (8B in bf16, LoRA rank 16, batch 4 x 3,072 tokens, gradient checkpointing), about 1 to 1.5 hours per
# run (about 250 optimizer steps); 9 runs = about 10 to 14 card-hours, about 5 to 7 hours of wall time on two cards.
# Never cards 1 or 2. Markers: DPO_SMOKE_OK|FAILED, DPO_OK|DPO_FAILED <label> <seed>, LANE_DPO_DONE
export HOME=/lfs/skampere3/0/alexspan HF_HOME=/lfs/skampere3/0/shared_hf_cache HF_MODULES_CACHE=/lfs/skampere3/0/alexspan/.hf_modules XDG_CACHE_HOME=/lfs/skampere3/0/alexspan/.cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID TOKENIZERS_PARALLELISM=false
P=/lfs/skampere3/0/alexspan/norm-research/methods/taste_decomposition/rung2/pools_ext; cd $P || exit 1
PYD=/lfs/skampere3/0/alexspan/envs/ai_usage/bin/python
empty() {
  U=$(timeout 25 nvidia-smi --query-gpu=uuid --format=csv,noheader -i $1 2>/dev/null); [ -n "$U" ] || return 1
  timeout 25 nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | grep -q "$U" && return 1
  F=$(timeout 25 nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits -i $1 | awk -F, '{print $2-$1}'); [ "${F:-0}" -ge $2 ]; }
card() { for i in $(seq 720); do for c in 4 6 3 0 5 7; do f=/tmp/alexspan_claim_$c; if [ -f $f ] && [ $(( $(date +%s) - $(stat -c %Y $f) )) -lt 150 ]; then continue; fi
           if empty $c $1; then touch $f; echo $c; return 0; fi; done; sleep 60; done; return 1; }
for i in $(seq 600); do [ -f train/pairs.ready ] && break; sleep 60; done
[ -f train/pairs.ready ] || { echo "DPO_SKIP no pairs"; echo LANE_DPO_DONE; exit 1; }
run() {  # $1 label, $2 seed, $3 extra args, $4 log name
  for t in 1 2; do C=$(card 70000) || return 1; echo "$(date +%H:%M:%S) $1 seed $2 $3 card $C try $t"
    CUDA_VISIBLE_DEVICES=$C timeout 5h $PYD train_dpo_20261120.py --label $1 --seed $2 $3 >> train/$4.log 2>&1
    grep -q "^DPO_DONE" train/$4.log && return 0; sleep 120; done; return 1; }
if [ ! -f train/adapters/crit_s1_smoke20.json ]; then
  run crit 1 "--max-steps 20" dpo_smoke && echo "DPO_SMOKE_OK $(date +%H:%M)" || { echo "DPO_SMOKE_FAILED (see train/dpo_smoke.log)"; echo LANE_DPO_DONE; exit 1; }
fi
worker() { for job in "$@"; do L=${job%:*}; S=${job#*:}
  [ -f train/adapters/${L}_s$S.json ] && { echo "DPO_OK $L $S (done before)"; continue; }
  run $L $S "" dpo_${L}_s$S && echo "DPO_OK $L $S $(date +%H:%M)" || echo "DPO_FAILED $L $S $(date +%H:%M)"; done; }
worker crit:1 full:1 random:1 crit:3 full:3 & W1=$!
sleep 200
worker crit:2 full:2 random:2 random:3 & W2=$!
wait $W1; wait $W2
echo "LANE_DPO_DONE $(date)"
