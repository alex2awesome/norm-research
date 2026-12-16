#!/bin/bash
# sk3: competition editorial-approach (compet_editorial). usage: chain_compet.sh <judge card> <dense card>
# 1. on <dense card> (background): train the three dense seeds (Llama-3.1-8B LoRA, recipe of record, max_length 2048) and run the
#    eval pass; on <judge card>: generate the candidates of the 150 pools (Qwen2.5-14B, then Phi-4; 6 conditions each);
# 2. when both are done: judge the candidates and the 400 reference rows on <judge card> (Gemma-4-31B, one offline vLLM engine,
#    35 criteria), then dense-score them on <dense card>.
# No population judging: the 999 bank rows were judged on 2026-09-29 (code_competitions/va/cc_base_gemma_scores.npz).
# Engine shares (vLLM needs that much FREE at start-up): GEN_UTIL (default .30), JUDGE_UTIL (default .55).
JC=$1; DC=$2; GU=${GEN_UTIL:-0.30}; JU=${JUDGE_UTIL:-0.55}
[ -n "$JC" ] && [ -n "$DC" ] || { echo "usage: chain_compet.sh <judge card> <dense card>"; exit 2; }
NR=/lfs/skampere3/0/alexspan/norm-research; D=$NR/datasets/competition_unified/compet_editorial/dense_standard; P=$NR/methods/taste_decomposition/rung2/pools_ext
VA=$NR/methods/taste_decomposition/code_competitions/va
for f in $P/t2_compet.py $P/pools_compet_editorial.json $D/data.csv $D/split/train.csv $D/split/eval.csv $D/split/test.csv $D/run_compet_dense.sh \
         $VA/score_cc_base_gemma.py $VA/cc_criteria.json; do
  [ -f "$f" ] || { echo "CHAIN_COMPET_FAILED missing $f (copy it from the laptop) $(date)"; exit 1; }
done
grep -q t2_compet $P/tasks2.py || { echo "CHAIN_COMPET_FAILED tasks2.py does not list t2_compet in GROUPS $(date)"; exit 1; }
(bash $D/run_compet_dense.sh $DC > $D/run_compet_dense.out 2>&1 &)
cd $P
bash run_gen_seq.sh $JC $GU compet_editorial > gen_compet_editorial.log 2>&1
echo "=== $(date) generation ended"; wc -l candidates_compet_editorial_*.csv
for F in qwen14b phi4; do          # run_gen_v1.sh prints "FAILED <family> <poolset>" when generate_ext.py exits non-zero (a resumed, complete run prints "nothing to do")
  if grep -q "FAILED $F compet_editorial" gen_compet_editorial.log || [ ! -s candidates_compet_editorial_$F.csv ]; then
    echo "CHAIN_COMPET_FAILED generation $F (see $P/gen_compet_editorial.log) $(date)"; exit 1
  fi
done
until grep -q -E "COMPET_DENSE_OK|COMPET_DENSE_FAILED|COMPET_DENSE_EVAL_FAILED" $D/run_compet_dense.out 2>/dev/null; do sleep 60; done
grep -q COMPET_DENSE_OK $D/run_compet_dense.out || { echo "CHAIN_COMPET_FAILED dense training (see $D/run_compet_dense.out) $(date)"; exit 1; }
bash run_bank_retry.sh $JC $JU open qwen14b,phi4 compet_editorial > bank_compet_editorial.log 2>&1
grep -q "BANK_OK compet_editorial" bank_compet_editorial.log || { echo "CHAIN_COMPET_FAILED judging (see $P/bank_compet_editorial.log) $(date)"; exit 1; }
bash run_dense_fix.sh $DC open qwen14b,phi4 compet_editorial > densescore_compet_editorial.log 2>&1
grep -q "EXT_DENSE_DONE" densescore_compet_editorial.log || { echo "CHAIN_COMPET_FAILED dense scoring (see $P/densescore_compet_editorial.log) $(date)"; exit 1; }
echo "CHAIN_COMPET_DONE $(grep EXT_DENSE_DONE densescore_compet_editorial.log | tail -1) $(date)"
