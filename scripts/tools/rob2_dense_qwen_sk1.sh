#!/bin/bash
# ROB-2 — paper-3 dense-family robustness (T-side), sk1 GPU6 (verified free 2026-08-27).
# Qwen2.5-7B (BASE, matching the canonical Llama-3.1-8B base arm) LoRA reward models on
# mathse_bounty + so_accepted_qtrunc, 3 seeds each, FROZEN scaleupC recipe (lora 16/32,
# lr 5e-5, batch 16, max_len 1024, 2 epochs, select-on-eval). Data/splits are SYMLINKED
# from the canonical dense_standard bundles (identical rows/splits by construction);
# outputs live in sibling dense_qwen7b_* dirs so the Llama arms are untouched.
set -u
export HOME=/lfs/skampere1/0/alexspan
export HF_HUB_CACHE=/lfs/skampere1/0/shared_hf_cache
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=${GPU:-6}
export TOKENIZERS_PARALLELISM=false
NR=/lfs/skampere1/0/alexspan/norm-research
PY=/lfs/skampere1/0/alexspan/envs/unified_v1/bin/python
MODEL=Qwen/Qwen2.5-7B
ts () { date -u +%Y-%m-%dT%H:%M:%SZ; }

used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader -i ${GPU:-6} | tr -dc '0-9')
[ "$used" -gt 2000 ] && { echo "GPU ${GPU:-6} not free (${used} MiB) — abort"; exit 2; }
echo "$(ts) | cell=ROB-2 qwen7b dense swap | GPU=${GPU:-6} | agent=claude-main | job=rob2_dense_qwen_sk1 | CLAIM" >> "$NR/gpu_ledger.txt"

# fetch Qwen2.5-7B base if absent (only online step; training runs offline)
if [ ! -d "$HF_HUB_CACHE/models--Qwen--Qwen2.5-7B" ]; then
  echo "downloading Qwen/Qwen2.5-7B base ... $(ts)"
  $PY -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-7B')" || { echo DOWNLOAD_FAILED; exit 3; }
fi
export HF_HUB_OFFLINE=1

stage_bundle () {  # sibling bundle with symlinked data/splits
  local src=$1 dst=$2
  mkdir -p "$dst"
  [ -e "$dst/data.csv" ] || ln -s "$src/data.csv" "$dst/data.csv"
  [ -e "$dst/split" ] || ln -s "$src/split" "$dst/split"
}

run_cell () {
  local name=$1 d=$2
  for s in 42 1 2; do
    out=$d/rm_out_seed$s
    [ -f "$out/RUN_DONE" ] && { echo "[$name] seed$s already done"; continue; }
    mkdir -p "$out"
    echo "[$name] seed$s START $(ts)"
    $PY "$NR/methods/dense/train_reward_model.py" \
      --data_path "$d/data.csv" --split_dir "$d/split" \
      --model_name "$MODEL" --lora_r 16 --lora_alpha 32 \
      --learning_rate 5e-5 --batch_size 16 --eval_batch_size 32 \
      --gradient_accumulation_steps 1 --max_length 1024 --epochs 2 \
      --gradient-checkpointing --selection_split eval \
      --seed $s --output_dir "$out" > "$out.train.log" 2>&1
    rc=$?
    [ $rc -ne 0 ] && { echo "[$name] seed$s FAILED rc=$rc $(ts)"; return 1; }
    touch "$out/RUN_DONE"
    echo "[$name] seed$s DONE $(ts)"
  done
  $PY "$NR/methods/dense/score_eval_dense_v4.py" --dir "$d" --name "$name" > "$d/score.log" 2>&1 \
    && echo "[$name] scored $(ts)" || echo "[$name] SCORING FAILED $(ts)"
}

M_SRC=$NR/datasets/math-se/mathse_bounty/dense_standard_mathse_bounty
M_DST=$NR/datasets/math-se/mathse_bounty/dense_qwen7b_mathse_bounty
S_SRC=$NR/datasets/stackoverflow-votes/so_accepted/dense_standard_so_accepted_qtrunc
S_DST=$NR/datasets/stackoverflow-votes/so_accepted/dense_qwen7b_so_accepted_qtrunc
stage_bundle "$M_SRC" "$M_DST"
stage_bundle "$S_SRC" "$S_DST"

run_cell mathse_bounty_qwen7b "$M_DST"
run_cell so_accepted_qtrunc_qwen7b "$S_DST"
echo "$(ts) | GPU=${GPU:-6} | job=rob2_dense_qwen_sk1 | RELEASE" >> "$NR/gpu_ledger.txt"
echo "ROB2_DENSE_QWEN_SK1_DONE $(ts)"
