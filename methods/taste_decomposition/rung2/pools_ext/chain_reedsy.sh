#!/bin/bash
# sk3: Reedsy weekly short-story contest (reedsy_contest). usage: chain_reedsy.sh <judge card> <dense card> [judge util, default .55]
# (the judge util is the Gemma-4 engine's OWN share of <judge card>; generation takes .30 of the same card; vLLM needs it FREE at start-up)
# 1. in the background, train the three dense seeds and run the eval pass on <dense card>;
#    meanwhile judge the population on <judge card> (one offline batch Gemma-4 engine, which exits);
# 2. generate the candidates of the pool set "reedsy" on <judge card> (Qwen2.5-14B, then Phi-4; one engine at a time, each exits);
# 3. when the dense eval pass is done, judge and dense-score the candidates and reference rows (open tag) on <judge card>.
# Nothing holds a card while it waits. Logs: datasets/creative-writing/reedsy_prompts/{va/run_score_reedsy_bank.out,
# dense_standard/run_reedsy_dense.out}, pools_ext/{gen_reedsy.log,score_reedsy_open.log}.
JC=$1; DC=$2; JU=${3:-.55}
[ -n "$JC" ] && [ -n "$DC" ] || { echo "usage: chain_reedsy.sh <judge card> <dense card>"; exit 2; }
NR=/lfs/skampere3/0/alexspan/norm-research; B=$NR/datasets/creative-writing/reedsy_prompts; P=$NR/methods/taste_decomposition/rung2/pools_ext
PY=/lfs/skampere3/0/alexspan/envs/gemma4/bin/python
echo "=== $(date) chain_reedsy judge card $JC (util $JU), dense card $DC"
(bash $B/dense_standard/run_reedsy_dense.sh $DC > $B/dense_standard/run_reedsy_dense.out 2>&1 &)
bash $B/va/run_score_reedsy_bank.sh $JC $JU > $B/va/run_score_reedsy_bank.out 2>&1
grep -q REEDSY_BANK_OK $B/va/run_score_reedsy_bank.out || { echo "CHAIN_REEDSY_FAILED population judging $(date)"; exit 1; }
echo "=== $(date) population judged"
cd $P || exit 1
bash run_gen_seq.sh $JC 0.30 reedsy > gen_reedsy.log 2>&1
grep -q -E "^FAILED (qwen14b|phi4) reedsy" gen_reedsy.log && { echo "CHAIN_REEDSY_FAILED generation (see gen_reedsy.log) $(date)"; exit 1; }
for F in qwen14b phi4; do
  N=$($PY -c "import csv, sys; csv.field_size_limit(10 ** 9); print(sum(1 for _ in csv.DictReader(open(sys.argv[1]))))" candidates_reedsy_$F.csv 2>/dev/null)
  echo "candidates_reedsy_$F.csv: ${N:-0} rows (150 pools x 6 conditions = 900)"
  [ "${N:-0}" -gt 0 ] || { echo "CHAIN_REEDSY_FAILED no candidates for $F $(date)"; exit 1; }
done
until grep -q -E "REEDSY_DENSE_OK|REEDSY_DENSE_FAILED|REEDSY_DENSE_EVAL_FAILED" $B/dense_standard/run_reedsy_dense.out 2>/dev/null; do sleep 60; done
grep -q REEDSY_DENSE_OK $B/dense_standard/run_reedsy_dense.out || { echo "CHAIN_REEDSY_FAILED dense $(date)"; exit 1; }
echo "=== $(date) dense done: $(grep REEDSY_DENSE_OK $B/dense_standard/run_reedsy_dense.out)"
bash run_score_v2.sh $JC $JU open qwen14b,phi4 reedsy_contest > score_reedsy_open.log 2>&1
grep -q "BANK_OK reedsy_contest" score_reedsy_open.log && grep -q "DENSE_OK reedsy_contest" score_reedsy_open.log \
  || { echo "CHAIN_REEDSY_FAILED candidate scoring (see score_reedsy_open.log) $(date)"; exit 1; }
echo "CHAIN_REEDSY_DONE $(date)"
