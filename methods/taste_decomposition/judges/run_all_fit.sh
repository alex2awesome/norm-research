#!/bin/bash
# sk3, CPU: fit the heads (v, va_full, va_top) of every task that has a frame and no heads yet. JOBS tasks at a time, THREADS cores each.
# usage: JOBS=6 THREADS=6 K=20 bash run_all_fit.sh [task ...]
export HOME=/lfs/skampere3/0/alexspan NR_REPO=/lfs/skampere3/0/alexspan/norm-research OMP_NUM_THREADS=${THREADS:-6}
PY=${JUDGE_PY:-/lfs/skampere3/0/alexspan/envs/ai_usage/bin/python}; K=${K:-20}
cd $NR_REPO/methods/taste_decomposition/judges || exit 1; mkdir -p logs heads
TASKS=${*:-$(ls frames/*.meta.json | xargs -n1 basename | sed 's/.meta.json//')}
for t in $TASKS; do [ -f heads/$t.joblib ] || echo $t; done | xargs -P ${JOBS:-6} -I{} sh -c "$PY judge.py fit --task {} --k $K > logs/fit_{}.log 2>&1; tail -1 logs/fit_{}.log | cut -c1-300"
echo FIT_ALL_DONE
