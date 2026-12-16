#!/bin/bash
# Judge-leakage check, sk3 driver. CPU only; one task at a time, 16 single-threaded workers.
export CUDA_VISIBLE_DEVICES=""
export HOME=/lfs/skampere3/0/alexspan
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
REPO=/lfs/skampere3/0/alexspan/norm-research
OUT=$REPO/outputs/measurement_validity_20261213
PY=/lfs/skampere3/0/alexspan/miniconda3/bin/python
cd $OUT || exit 1
date
if [ ! -f judge_leakage_bundle_mathse_bounty.npz ]; then
  nice -n 10 $PY judge_leakage_build_bundles.py --mode shards --repo $REPO --out $OUT || { echo BUNDLE_FAILED; exit 1; }
fi
for t in cw mathse_bounty so_bounty jokes_community nc_responded; do
  echo "=== $t $(date)"
  nice -n 10 $PY judge_leakage_analysis.py --bundle judge_leakage_bundle_$t.npz --code-dir $OUT/judge_leakage_code \
     --out $OUT --refs judge_leakage_stored_refs.json --procs 16 --n-rand 30 --n-boot 1000 --n-perm 5 \
     || echo "TASK_FAILED $t"
done
date
echo JUDGE_LEAKAGE_ALL_DONE
touch $OUT/judge_leakage_ALL_DONE
