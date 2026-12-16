#!/bin/bash
# sk3: best-paper awards (peer_bestpaper). usage: chain_bestpaper.sh <judge card> <dense card>
# 1. judge the population on <judge card>; in parallel train the three dense seeds on <dense card>;
# 2. when both are done, judge and dense-score the candidates (open models, then Codex) on <judge card>.
JC=$1; DC=$2
NR=/lfs/skampere3/0/alexspan/norm-research; B=$NR/datasets/peer-review/best_papers; P=$NR/methods/taste_decomposition/rung2/pools_ext
(bash $B/dense_standard/run_bestpaper_dense.sh $DC > $B/dense_standard/run_bestpaper_dense.out 2>&1 &)
bash $B/va/run_score_bestpaper_bank.sh $JC .55 > $B/va/run_score_bestpaper_bank.out 2>&1
grep -q BESTPAPER_BANK_OK $B/va/run_score_bestpaper_bank.out || { echo "CHAIN_BESTPAPER_FAILED population judging $(date)"; exit 1; }
until grep -q -E "BESTPAPER_DENSE_OK|BESTPAPER_DENSE_FAILED|BESTPAPER_DENSE_EVAL_FAILED" $B/dense_standard/run_bestpaper_dense.out 2>/dev/null; do sleep 60; done
grep -q BESTPAPER_DENSE_OK $B/dense_standard/run_bestpaper_dense.out || { echo "CHAIN_BESTPAPER_FAILED dense $(date)"; exit 1; }
cd $P
bash run_score_v2.sh $JC .55 open qwen14b,phi4 peer_bestpaper
bash run_score_v2.sh $JC .55 codex codex peer_bestpaper
echo "CHAIN_BESTPAPER_DONE $(date)"
