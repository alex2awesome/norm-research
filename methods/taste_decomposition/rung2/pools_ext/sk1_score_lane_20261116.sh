#!/bin/bash
# sk1, 2026-11-16: dense scoring of the three item sets whose scoring froze on sk3 (law_se candidates, sovotes_to_accepted, bench_opc_mse),
# from text files exported on the laptop (dense_score_ext.py --export-texts), plus law_se's eval pass (seed 42). usage: sk1_score_lane_20261116.sh <card>
export BOX_ROOT=/lfs/skampere1/0; NR=$BOX_ROOT/alexspan/nr_pools_20261116; PY=$BOX_ROOT/alexspan/envs/unified_v1/bin/python; S=skampere3:/lfs/skampere3/0/alexspan/norm-research
export HOME=$BOX_ROOT/alexspan HF_HOME=$BOX_ROOT/alexspan/hf_cache XDG_CACHE_HOME=$BOX_ROOT/alexspan/.cache HF_HUB_OFFLINE=1 HF_HUB_CACHE=$BOX_ROOT/shared_hf_cache
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$1 TOKENIZERS_PARALLELISM=false
P=$NR/methods/taste_decomposition/rung2/pools_ext; cd $P || exit 1
for m in datasets/law_se/dense_standard/rm_out_seed42_retrain20261115 datasets/stackoverflow-votes/va/dense_standard_so_votes_qtrunc/rm_out_seed42 datasets/math-se/mathse_bounty/dense_standard_mathse_bounty/rm_out_seed42_retrain20261115; do
  mkdir -p $NR/$m
  timeout 900 rsync -a --timeout=120 --exclude='final_model' --exclude='checkpoint-*' -e "ssh -o BatchMode=yes -o ConnectTimeout=20" $S/$m/ $NR/$m/ 2>/dev/null
  [ -f $NR/$m/best_model/adapter_config.json ] && echo "adapter present: $m ($(du -sh $NR/$m/best_model | cut -f1))" || echo "ADAPTER_MISSING $m"
done
for j in law_se__open so_votes__x_sovotes_to_accepted mathse_bounty__x_bench_opc_mse; do
  echo "=== $(date) score $j"
  $PY score_texts_box.py --job dense_jobs/dense_job_$j.json --root $NR --out dense_jobs/dense_probs_$j.json 2>&1 | grep -E "SCORE_TEXTS_DONE|Error|Traceback|assert|OOM|out of memory" | cut -c1-300
done
D=$NR/datasets/law_se/dense_standard
$PY $NR/methods/dense/score_eval_dense_v4.py --dir $D --name law_se > $D/score_eval.log 2>&1 && echo "LAWSE_DENSE_OK $(tr -d '\n ' < $D/eval_pass_results.json) $(date)" || echo "LAWSE_DENSE_EVAL_FAILED (see $D/score_eval.log) $(date)"
echo "SK1_SCORE_LANE_DONE $(date)"
