#!/bin/bash
# sk3: patents, examiner outcome (patent_outcome). usage: [WAIT_LOGS=... WAIT_MARK=...] chain_patents_b.sh <judge card> <dense card> [judge util]
# (chain_patents.sh plus an optional wait before the judge card is used)
# 0. files present; CPU checks on this box: judge-prompt parity, V, storage rule, dense text (gemma4 env), dense text (ai_usage env);
#    any failure stops the chain;
# 1. on <dense card> (background): train the three dense seeds (Llama-3.1-8B LoRA, recipe of record, max_length 1024) + eval pass;
#    on <judge card>: judge the 11,935 held-out population rows (Gemma-4-31B, 30 criteria, 358,050 prompts + 4,500 anchor prompts);
#    check the stored bank (interrupted-generation gate, frame alignment, leak screen: no AUC above .85 from claim 1);
# 2. generate the candidates of the 150 pools on <judge card> (Qwen2.5-14B, then Phi-4; 6 conditions each);
# 3. judge the candidates + 400 reference rows on <judge card> (score_bank_ext); compare the recomputed reference rows with the stored
#    bank (select_ext --check, printed); when the dense models are done, leak-screen their eval pass (.85) and dense-score them on <dense card>.
# Every GPU step is an offline batch job that exits (no server). Logs: this script's stdout, patents/patent_outcome/va/
# run_score_patent_outcome_bank.out, patents/patent_outcome/dense_standard/run_patent_outcome_dense.out, pools_ext/gen_patent_outcome.log,
# pools_ext/bank_patent_outcome.log, pools_ext/densescore_patent_outcome.log.
# Engine shares (vLLM needs that much FREE at start-up): the judge = [judge util] (default .55), the generators = GEN_UTIL (default .30).
JC=$1; DC=$2; U=${3:-.55}; GU=${GEN_UTIL:-0.30}
[ -n "$JC" ] && [ -n "$DC" ] || { echo "usage: chain_patents.sh <judge card> <dense card> [judge util]"; exit 2; }
NR=/lfs/skampere3/0/alexspan/norm-research; PO=$NR/datasets/patents/patent_outcome; P=$NR/methods/taste_decomposition/rung2/pools_ext
CO=$NR/methods/taste_decomposition/closure/patents_claimonly
PYG=/lfs/skampere3/0/alexspan/envs/gemma4/bin/python; PYA=/lfs/skampere3/0/alexspan/envs/ai_usage/bin/python
export HOME=/lfs/skampere3/0/alexspan NR_REPO=$NR HF_HUB_OFFLINE=1
for f in $P/t2_patents.py $P/pools_patent_outcome.json $PO/va/build_patent_outcome_inputs.py $PO/va/score_patent_outcome_bank.py \
         $PO/va/run_score_patent_outcome_bank.sh $PO/va/patent_outcome_population.csv.gz $PO/dense_standard/data.csv \
         $PO/dense_standard/split/train.csv $PO/dense_standard/split/eval.csv $PO/dense_standard/split/test.csv \
         $PO/dense_standard/run_patent_outcome_dense.sh $CO/score_gemma_maps.py $CO/patents_claimonly_r0_species.json \
         $CO/patents_claimonly_population.csv $NR/datasets/patents/build_patents_v3_claimonly.py; do
  [ -f "$f" ] || { echo "CHAIN_PATENTS_FAILED missing $f (copy it from the laptop) $(date)"; exit 1; }
done
grep -q t2_patents $P/tasks2.py || { echo "CHAIN_PATENTS_FAILED tasks2.py does not list t2_patents in GROUPS $(date)"; exit 1; }
cd $P || exit 1
echo "=== $(date) patent_outcome chain: judge card $JC (util $U), dense card $DC"
T2_STRICT=1 $PYG t2_patents.py --parity || { echo "CHAIN_PATENTS_FAILED prompt parity / V / storage rule / dense text (gemma4 env) $(date)"; exit 1; }
T2_STRICT=1 $PYA t2_patents.py --check-dense || { echo "CHAIN_PATENTS_FAILED dense text (ai_usage env) $(date)"; exit 1; }

(bash $PO/dense_standard/run_patent_outcome_dense.sh $DC > $PO/dense_standard/run_patent_outcome_dense.out 2>&1 &)
# optional: hold the judge card until other chains have released it (the dense training above starts at once).
# WAIT_LOGS = space-separated log files of pools_ext, WAIT_MARK = extended regex each of them must contain before judging starts.
if [ -n "$WAIT_LOGS" ]; then
  for w in $WAIT_LOGS; do until grep -q -E "$WAIT_MARK" "$w" 2>/dev/null; do sleep 120; done; done
  echo "=== $(date) judge card released by: $WAIT_LOGS"
fi
bash $PO/va/run_score_patent_outcome_bank.sh $JC $U > $PO/va/run_score_patent_outcome_bank.out 2>&1
grep -q PATENT_OUTCOME_BANK_OK $PO/va/run_score_patent_outcome_bank.out || { echo "CHAIN_PATENTS_FAILED population judging $(date)"; exit 1; }
$PYG -c 'import json, sys; m = json.load(open(sys.argv[1])); print("bank:", m["n_items"], "rows,", m["n_criteria"], "criteria, collapsed", m["n_collapsed"], "rows all NA", m["rows_all_NA_rate"], "anchors", json.dumps(m["anchors"])); sys.exit(1 if m["INTERRUPTED_GENERATION_SUSPECTED"] else 0)' \
  $PO/va/bank_gemma4/patent_outcome_meta.json || { echo "CHAIN_PATENTS_FAILED interrupted generation suspected in the population bank $(date)"; exit 1; }
$PYG t2_patents.py --frame || { echo "CHAIN_PATENTS_FAILED stored bank does not align with the judged rows $(date)"; exit 1; }
$PYG t2_patents.py --leak-screen 2>&1 | grep -v "no eval-pass preds"; [ ${PIPESTATUS[0]} -eq 0 ] || { echo "CHAIN_PATENTS_FAILED the stored bank reads the outcome above .85 from claim 1: treat as leaking $(date)"; exit 1; }
echo "=== $(date) population judged"

echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$JC | job=gen patent_outcome | CLAIM" >> "$NR/gpu_ledger.txt"
bash run_gen_seq.sh $JC $GU patent_outcome > gen_patent_outcome.log 2>&1
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$JC | job=gen patent_outcome | RELEASE" >> "$NR/gpu_ledger.txt"
echo "=== $(date) generation ended"; wc -l candidates_patent_outcome_*.csv
for F in qwen14b phi4; do          # run_gen_v1.sh prints "FAILED <family> <poolset>" when generate_ext.py exits non-zero
  if grep -q "FAILED $F patent_outcome" gen_patent_outcome.log || [ ! -s candidates_patent_outcome_$F.csv ]; then
    echo "CHAIN_PATENTS_FAILED generation $F (see $P/gen_patent_outcome.log) $(date)"; exit 1
  fi
done

bash run_bank_retry.sh $JC $U open qwen14b,phi4 patent_outcome > bank_patent_outcome.log 2>&1
grep -q "BANK_OK patent_outcome" bank_patent_outcome.log && [ -f bank_scores_patent_outcome__open.npz ] || { echo "CHAIN_PATENTS_FAILED candidate judging (see $P/bank_patent_outcome.log) $(date)"; exit 1; }
$PYA select_ext.py --task patent_outcome --sources qwen14b,phi4 --tag open --check 2>&1 | grep -v "no eval-pass preds"     # reference rows: recomputed vs stored V and A_base
until grep -q -E "PATENT_OUTCOME_DENSE_OK|PATENT_OUTCOME_DENSE_FAILED|PATENT_OUTCOME_DENSE_EVAL_FAILED" $PO/dense_standard/run_patent_outcome_dense.out 2>/dev/null; do sleep 60; done
grep -q PATENT_OUTCOME_DENSE_OK $PO/dense_standard/run_patent_outcome_dense.out || { echo "CHAIN_PATENTS_FAILED dense training (see $PO/dense_standard/run_patent_outcome_dense.out) $(date)"; exit 1; }
grep PATENT_OUTCOME_DENSE_OK $PO/dense_standard/run_patent_outcome_dense.out
$PYA t2_patents.py --leak-screen 2>&1 | grep -v "no eval-pass preds"; [ ${PIPESTATUS[0]} -eq 0 ] || { echo "CHAIN_PATENTS_FAILED the dense model (or the bank) reads the outcome above .85 from claim 1: treat as leaking $(date)"; exit 1; }
bash run_dense_fix.sh $DC open qwen14b,phi4 patent_outcome > densescore_patent_outcome.log 2>&1
grep -q "EXT_DENSE_DONE" densescore_patent_outcome.log && [ -f dense_scores_patent_outcome__open.csv ] || { echo "CHAIN_PATENTS_FAILED dense scoring (see $P/densescore_patent_outcome.log) $(date)"; exit 1; }
echo "CHAIN_PATENTS_DONE $(grep EXT_DENSE_DONE densescore_patent_outcome.log | tail -1) $(date)"
