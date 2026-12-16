#!/bin/bash
# sk1 (A100 80 GB), 2026-11-16, while sk3's GPU driver is hung: single-seed (42) dense models of the new tasks, the recipe of record unchanged.
# usage: sk1_dense_lane_20261116.sh <card> <task> [task ...]      tasks: patent_outcome wp_award reedsy_contest compet_editorial
# Runs the tasks one after another on <card>; each writes the marker file the chain scripts read (dense_standard/run_*_dense.out).
export BOX_ROOT=/lfs/skampere1/0; export NR=$BOX_ROOT/alexspan/nr_pools_20261116; export PY=$BOX_ROOT/alexspan/envs/unified_v1/bin/python
export HOME=$BOX_ROOT/alexspan DENSE_SEEDS="42"
CARD=$1; shift; P=$NR/methods/taste_decomposition/rung2/pools_ext
for T in "$@"; do
  case $T in
    patent_outcome)   DD=datasets/patents/patent_outcome/dense_standard;                    ML=512;  OUT=run_patent_outcome_dense.out;;
    wp_award)         DD=datasets/creative-writing/wp_award/dense_standard;                 ML=1024; OUT=run_wp_award_dense.out;;
    reedsy_contest)   DD=datasets/creative-writing/reedsy_prompts/dense_standard;           ML=1024; OUT=run_reedsy_dense.out;;
    compet_editorial) DD=datasets/competition_unified/compet_editorial/dense_standard;      ML=2048; OUT=run_compet_dense.out;;
    *) echo "unknown task $T"; continue;;
  esac
  echo "=== $(date) $T on card $CARD (max_length $ML)"
  bash $P/dense_task_box.sh $CARD $T $DD $ML > $NR/$DD/$OUT 2>&1
  tail -1 $NR/$DD/$OUT | cut -c1-400
done
echo "SK1_LANE_DONE card $CARD: $* $(date)"
