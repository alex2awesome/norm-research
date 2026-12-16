#!/bin/bash
# usage: BOX_ROOT=... NR=... PY=... [DENSE_SEEDS="42"] dense_task_box.sh <card> <task name> <dense_standard dir, relative to NR> [max_length, default 1024]
# One task's dense model on any box: train the seeds of DENSE_SEEDS (default: seed 42 only, the single-seed model that most tasks of the
# paper use; further seeds can be added later by rerunning with DENSE_SEEDS="42 1 2", finished seeds are skipped), then the eval pass of
# methods/dense/score_eval_dense_v4.py, which writes rm_out_*/preds_{eval,test}.csv and eval_pass_results.json (the registered held-out AUC).
# Prints <TASK>_DENSE_OK ... or <TASK>_DENSE_FAILED / <TASK>_DENSE_EVAL_FAILED, the markers the chain scripts wait for.
CARD=$1; NAME=$2; DDIR=$3; ML=${4:-1024}; UP=$(echo "$NAME" | tr a-z A-Z)
B=${BOX_ROOT:?}; : ${NR:?}; : ${PY:?}; D=$NR/$DDIR; P=$NR/methods/taste_decomposition/rung2/pools_ext
export MAXLEN=$ML DENSE_SCORE_MAXLEN=$ML
[ "$NAME" = wp_award ] && export DENSE_SPLIT_FRACTION_ATOL=0.15
for SEED in ${DENSE_SEEDS:-42}; do
  bash $P/run_dense_train_box.sh $CARD $DDIR $SEED
  [ -f "$D/rm_out_seed${SEED}_retrain20261115/RUN_DONE" ] || { echo "${UP}_DENSE_FAILED seed $SEED (see $D/rm_out_seed${SEED}_retrain20261115.train.log) $(date)"; exit 1; }
done
export HOME=$B/alexspan HF_HOME=$B/alexspan/hf_cache XDG_CACHE_HOME=$B/alexspan/.cache HF_HUB_OFFLINE=1 HF_HUB_CACHE=$B/shared_hf_cache
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$CARD TOKENIZERS_PARALLELISM=false
$PY $NR/methods/dense/score_eval_dense_v4.py --dir $D --name $NAME > $D/score_eval.log 2>&1
rc=$?
[ $rc -eq 0 ] && echo "${UP}_DENSE_OK $(tr -d '\n ' < $D/eval_pass_results.json) $(date)" || echo "${UP}_DENSE_EVAL_FAILED rc=$rc (see $D/score_eval.log) $(date)"
