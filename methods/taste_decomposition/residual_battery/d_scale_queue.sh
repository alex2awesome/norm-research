#!/usr/bin/env bash
# Experiment D SCALE-UP queues (2026-09-24). Two GPU lanes on sk3; run each with nohup.
#   d_scale_queue.sh gen  GPU   -> neutral rewrites (13k) -> desc60 for all dense-train rows (~71k) -> raw n24000/all
#   d_scale_queue.sh genonly GPU -> just the two generation steps (used 2026-09-24 after the gen lane's
#                                  generation failed on the wrong env and fell through to its raw arms)
#   d_scale_queue.sh train GPU  -> seed replicates at 6k -> desc60neutral@6k -> desc60 n24000 -> desc60 all
# Rules honored: <= 2 GPUs, stack on a partially used card, never touch co-tenants; kill by PID only.
set -u
LANE=$1; GPU=$2
export HOME=/lfs/skampere3/0/alexspan
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU
# the pilot launcher's environment: caches on /lfs, spawn workers, and a cwd on /lfs -- vLLM's spawned
# EngineCore does os.chdir(parent cwd), and a cwd on the AFS home is permission-denied here (2026-09-24 failure)
export NR_REPO=$HOME/norm-research HF_HUB_OFFLINE=1 HF_HOME=/lfs/skampere3/0/shared_hf_cache
export VLLM_CACHE_ROOT=$HOME/.cache/vllm TRITON_CACHE_DIR=$HOME/.cache/triton XDG_CACHE_HOME=$HOME/.cache
export VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=8
cd $HOME/norm-research || exit 1
PY=/lfs/skampere3/0/alexspan/envs/ai_usage/bin/python
GEN_PY=/lfs/skampere3/0/alexspan/envs/gemma4/bin/python   # Gemma-4 needs transformers >= 5 (the pilot's DGEN env); ai_usage is too old
NR=/lfs/skampere3/0/alexspan/norm-research
RB=$NR/methods/taste_decomposition/residual_battery
D=$NR/outputs/residual_battery/dscale_cw
P=$NR/outputs/residual_battery/dpilot_cw
mkdir -p "$D/logs"
log () { echo "[$(date '+%F %T')] [$LANE:gpu$GPU] $*"; }

n_lines () { [ -f "$1" ] && wc -l < "$1" || echo 0; }
wait_for () {  # wait_for FILE N_REQUIRED  (poll every 5 min)
  while [ "$(n_lines "$1")" -lt "$2" ]; do log "waiting for $1 ($(n_lines "$1")/$2)"; sleep 300; done
}

N_PILOT=$(n_lines "$P/desc_60.jsonl")          # 13,008 (one JSON record per line)
N_ALL=$($PY -c "import json;print(json.load(open('$D/manifest.json'))['n_train_all'])")   # 76,867; not wc -l (stories contain newlines)
N_NEW=$(( N_ALL - 6000 ))                     # rows needing a new description

case $LANE in
  gen)
    log "neutral rewrites of the pilot's $N_PILOT descriptions"
    $GEN_PY "$RB/d_scale_gen.py" --mode neutral --rows "$P/rows.csv" --src "$P/desc_60.jsonl" \
        --out "$D/desc_60_neutral.jsonl" --budget 60 --gpu-mem 0.45 > "$D/logs/gen_neutral.log" 2>&1; log "neutral rc=$?"
    log "desc60 for the $N_NEW dense-train rows not in the pilot"
    $GEN_PY "$RB/d_scale_gen.py" --mode describe --rows "$D/train_all.csv" --skip "$P/desc_60.jsonl" \
        --out "$D/desc_60_train.jsonl" --budget 60 --gpu-mem 0.45 > "$D/logs/gen_train.log" 2>&1; log "describe rc=$?"
    for job in "raw 24000 42" "raw all 42"; do set -- $job; log "train $1 n$2 s$3"; bash "$RB/d_scale_train.sh" "$1" "$2" "$3" "$GPU" >> "$D/logs/train_${1}_n${2}_s${3}.log" 2>&1; log "rc=$?"; done
    ;;
  genonly)
    log "neutral rewrites of the pilot's $N_PILOT descriptions"
    $GEN_PY "$RB/d_scale_gen.py" --mode neutral --rows "$P/rows.csv" --src "$P/desc_60.jsonl" \
        --out "$D/desc_60_neutral.jsonl" --budget 60 --gpu-mem 0.45 > "$D/logs/gen_neutral.log" 2>&1; log "neutral rc=$?"
    log "desc60 for the $N_NEW dense-train rows not in the pilot"
    $GEN_PY "$RB/d_scale_gen.py" --mode describe --rows "$D/train_all.csv" --skip "$P/desc_60.jsonl" \
        --out "$D/desc_60_train.jsonl" --budget 60 --gpu-mem 0.45 > "$D/logs/gen_train.log" 2>&1; log "describe rc=$?"
    ;;
  train)
    for job in "raw 6000 1" "desc60 6000 1" "raw 6000 2" "desc60 6000 2"; do set -- $job; log "train $1 n$2 s$3"; bash "$RB/d_scale_train.sh" "$1" "$2" "$3" "$GPU" >> "$D/logs/train_${1}_n${2}_s${3}.log" 2>&1; log "rc=$?"; done
    wait_for "$D/desc_60_neutral.jsonl" "$N_PILOT"
    log "train desc60neutral n6000 s42"; bash "$RB/d_scale_train.sh" desc60neutral 6000 42 "$GPU" >> "$D/logs/train_desc60neutral_n6000_s42.log" 2>&1; log "rc=$?"
    wait_for "$D/desc_60_train.jsonl" "$N_NEW"
    for job in "desc60 24000 42" "desc60 all 42"; do set -- $job; log "train $1 n$2 s$3"; bash "$RB/d_scale_train.sh" "$1" "$2" "$3" "$GPU" >> "$D/logs/train_${1}_n${2}_s${3}.log" 2>&1; log "rc=$?"; done
    ;;
  *) echo "usage: d_scale_queue.sh gen|train GPU"; exit 1;;
esac
log "LANE DONE"
