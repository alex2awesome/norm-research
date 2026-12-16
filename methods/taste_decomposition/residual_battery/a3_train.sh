#!/bin/bash
# Experiment A3: retrain the dense-standard model on so_bounty with offerer+question-disjoint
# splits (a3_offerer_split.py --build), score, and read out.  One GPU, >= 60 GB free.
#   GPU=6 bash a3_train.sh
set -u
export HOME=/lfs/skampere3/0/alexspan
export HF_HOME=/lfs/skampere3/0/alexspan/.cache/huggingface HF_HUB_OFFLINE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-6}
export DENSE_SPLIT_FRACTION_ATOL=0.5   # pilot/disjoint splits are not 80/10/10; the split files are used verbatim
PY=/lfs/skampere3/0/alexspan/envs/ai_usage/bin/python
NR=/lfs/skampere3/0/alexspan/norm-research
TR=$NR/methods/dense/train_reward_model.py
SCORE=$NR/methods/dense/score_eval_dense_v4.py
D=$NR/outputs/residual_battery/a3_so_bounty
cd $NR/methods/taste_decomposition/residual_battery || exit 1
NR_REPO=$NR $PY a3_offerer_split.py --build || exit 1
out=$D/rm_out_seed42
if [ ! -f "$out/RUN_DONE" ]; then
  mkdir -p "$out"; echo "[A3] === so_bounty offerer-disjoint seed42 START $(date) GPU=$CUDA_VISIBLE_DEVICES ==="
  $PY "$TR" --data_path "$D/data.csv" --split_dir "$D/split" \
    --model_name meta-llama/Llama-3.1-8B --lora_r 16 --lora_alpha 32 \
    --learning_rate 5e-5 --batch_size 16 --eval_batch_size 32 \
    --gradient_accumulation_steps 1 --max_length 1024 --epochs 2 \
    --gradient-checkpointing --selection_split eval \
    --seed 42 --output_dir "$out" > "$out.train.log" 2>&1
  rc=$?; echo "[A3] === EXIT $rc $(date) ==="; [ $rc -eq 0 ] && touch "$out/RUN_DONE"
fi
$PY "$SCORE" --dir "$D" --name a3_so_bounty > "$D/score.log" 2>&1; echo "[A3] scored rc=$?"
NR_REPO=$NR $PY a3_offerer_split.py --readout
echo "A3_DONE $(date)"
