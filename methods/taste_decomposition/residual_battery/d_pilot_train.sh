#!/bin/bash
# Experiment D PILOT, training step: the paper's frozen dense-standard recipe (Llama-3.1-8B LoRA
# r16/a32, lr 5e-5, batch 16, max_len 1024, 2 epochs, gradient checkpointing, select on eval)
# on three arms with IDENTICAL rows: raw (PROMPT + STORY), desc60 (PROMPT + 60-word description),
# desc250 (PROMPT + 250-word description).  Single seed (42) for the pilot.  Needs one GPU with
# >= 60 GB free.  Usage:  GPU=6 bash d_pilot_train.sh
set -u
export HOME=/lfs/skampere3/0/alexspan
export HF_HOME=/lfs/skampere3/0/alexspan/.cache/huggingface HF_HUB_OFFLINE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-6}
export DENSE_SPLIT_FRACTION_ATOL=0.5   # pilot/disjoint splits are not 80/10/10; the split files are used verbatim
PY=/lfs/skampere3/0/alexspan/envs/ai_usage/bin/python
NR=/lfs/skampere3/0/alexspan/norm-research
TR=$NR/methods/dense/train_reward_model.py
SCORE=$NR/methods/dense/score_eval_dense_v4.py
D=$NR/outputs/residual_battery/dpilot_cw
cd $NR/methods/taste_decomposition/residual_battery || exit 1

$PY - <<'PY'
import json, os, pandas as pd
from pathlib import Path
D = Path("/lfs/skampere3/0/alexspan/norm-research/outputs/residual_battery/dpilot_cw")
rows = pd.read_csv(D / "rows.csv"); rows["prompt"] = rows.prompt.fillna("")
arms = {"raw": None}
for n in (60, 250):
    f = D / f"desc_{n}.jsonl"
    if f.exists():
        arms[f"desc{n}"] = {json.loads(l)["id"]: json.loads(l)["desc"] for l in open(f)}
for arm, desc in arms.items():
    d = D / "arms" / arm; (d / "split").mkdir(parents=True, exist_ok=True)
    if arm == "raw":
        text = rows.text.astype(str)
    else:
        miss = rows.id[~rows.id.isin(desc)].tolist()
        assert not miss, f"{arm}: {len(miss)} rows without a description"
        text = ("PROMPT: " + rows.prompt.astype(str) + "\n\nDESCRIPTION: " + rows.id.map(desc).astype(str))
    df = pd.DataFrame({"text": text, "judgement": rows.judgement.astype(int), "group": rows.prompt_id.astype(str), "row_id": rows.id})
    df.to_csv(d / "data.csv", index=False)
    for s in ("train", "eval", "test"):
        df[rows.split.values == s].to_csv(d / "split" / f"{s}.csv", index=False)
    print(arm, {s: int((rows.split == s).sum()) for s in ("train", "eval", "test")}, "chars/text median", int(text.str.len().median()))
PY

run () {
  arm=$1; dir=$D/arms/$arm; out=$dir/rm_out_seed42
  if [ -f "$out/RUN_DONE" ]; then echo "[D] $arm already trained"; return; fi
  mkdir -p "$out"
  echo "[D] === $arm START $(date) GPU=$CUDA_VISIBLE_DEVICES ==="
  $PY "$TR" --data_path "$dir/data.csv" --split_dir "$dir/split" \
    --model_name meta-llama/Llama-3.1-8B --lora_r 16 --lora_alpha 32 \
    --learning_rate 5e-5 --batch_size 16 --eval_batch_size 32 \
    --gradient_accumulation_steps 1 --max_length 1024 --epochs 2 \
    --gradient-checkpointing --selection_split eval \
    --seed 42 --output_dir "$out" > "$out.train.log" 2>&1
  rc=$?; echo "[D] === $arm EXIT $rc $(date) ==="
  if [ $rc -eq 0 ]; then touch "$out/RUN_DONE"; else echo "[D] $arm FAILED rc=$rc"; fi
  $PY "$SCORE" --dir "$dir" --name "dpilot_$arm" > "$dir/score.log" 2>&1; echo "[D] scored $arm rc=$?"
}

for arm in raw desc60 desc250; do [ -d "$D/arms/$arm" ] && run $arm; done

$PY - <<'PY'
import json, glob
from pathlib import Path
D = Path("/lfs/skampere3/0/alexspan/norm-research/outputs/residual_battery/dpilot_cw")
out = {"cell": "cw_community", "recipe": "dense-standard, seed 42, 6,000 train rows (matched across arms)", "record_T_on_E": 0.792, "arms": {}}
for arm in ("raw", "desc60", "desc250"):
    f = D / "arms" / arm / "eval_pass_results.json"
    if f.exists():
        out["arms"][arm] = json.loads(f.read_text())
for n in (60, 250):
    f = D / f"desc_{n}.report.json"
    if f.exists():
        out[f"desc_{n}_report"] = json.loads(f.read_text())
(D / "summary.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out))
PY
echo "DTRAIN_DONE $(date)"
