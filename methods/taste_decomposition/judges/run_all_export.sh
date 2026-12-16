#!/bin/bash
# sk3, CPU: export the held-out frame, criteria and reference rows of every judge task (or of the tasks given). One log per task.
# usage: bash run_all_export.sh [task ...]
export HOME=/lfs/skampere3/0/alexspan HF_HOME=/lfs/skampere3/0/shared_hf_cache HF_HUB_CACHE=/lfs/skampere3/0/shared_hf_cache HF_HUB_OFFLINE=1
export NR_REPO=/lfs/skampere3/0/alexspan/norm-research GEMMA4_PATH=/lfs/skampere3/0/shared_hf_cache/models--google--gemma-4-31b-it
export AOPS_DENSE=runs/aops_same_approach_dense_llama8b/full_subset_1_0/best_model T2_APPROX_TRUNC=1 OMP_NUM_THREADS=4
PY=${JUDGE_PY:-/lfs/skampere3/0/alexspan/envs/ai_usage/bin/python}
cd $NR_REPO/methods/taste_decomposition/judges || exit 1; mkdir -p logs
TASKS=${*:-$($PY judge.py list)}
for t in $TASKS; do
  if $PY judge.py export-frame --task $t > logs/export_$t.log 2>&1; then tail -1 logs/export_$t.log | cut -c1-400; else echo "EXPORT_FAILED $t: $(grep -E 'Error|error' logs/export_$t.log | tail -1 | cut -c1-300)"; fi
done
echo EXPORT_ALL_DONE
