#!/bin/bash
# sk3: Law Stack Exchange, accepted and well-voted answer (law_se). usage: chain_lawse.sh <judge card> <dense card>
# 0. CPU checks on this box: judge-prompt parity and dense text (gemma4 env), dense text (ai_usage env); any failure stops the chain;
# 1. train the three dense seeds + eval pass on <dense card> (background); judge the population on <judge card>;
# 2. generate the candidates (qwen14b, then phi4) on <judge card>; check that both environments render every candidate identically;
# 3. judge the candidates + 400 reference rows on <judge card>; when the dense models are done, dense-score them on <dense card>.
# Every GPU step is an offline batch job that exits (no server). Logs: this script's stdout, va/run_score_lawse_bank.out,
# dense_standard/run_lawse_dense.out, pools_ext/gen_law_se.log.
JC=$1; DC=$2; U=${3:-.55}      # optional third argument: the judge engine's own share of the card
[ -n "$JC" ] && [ -n "$DC" ] || { echo "usage: chain_lawse.sh <judge card> <dense card>"; exit 2; }
NR=/lfs/skampere3/0/alexspan/norm-research; L=$NR/datasets/law_se; P=$NR/methods/taste_decomposition/rung2/pools_ext
PYG=/lfs/skampere3/0/alexspan/envs/gemma4/bin/python; PYA=/lfs/skampere3/0/alexspan/envs/ai_usage/bin/python
export HOME=/lfs/skampere3/0/alexspan NR_REPO=$NR HF_HUB_OFFLINE=1
cd $P || exit 1
echo "=== $(date) law_se chain: judge card $JC, dense card $DC"
$PYG t2_lawse.py --parity || { echo "CHAIN_LAWSE_FAILED prompt parity / dense text (gemma4 env) $(date)"; exit 1; }
$PYA t2_lawse.py --check-dense || { echo "CHAIN_LAWSE_FAILED dense text (ai_usage env) $(date)"; exit 1; }

(bash $L/dense_standard/run_lawse_dense.sh $DC > $L/dense_standard/run_lawse_dense.out 2>&1 &)
bash $L/va/run_score_lawse_bank.sh $JC $U > $L/va/run_score_lawse_bank.out 2>&1
grep -q LAWSE_BANK_OK $L/va/run_score_lawse_bank.out || { echo "CHAIN_LAWSE_FAILED population judging $(date)"; exit 1; }
echo "=== $(date) population judged"

echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$JC | job=gen law_se | CLAIM" >> "$NR/gpu_ledger.txt"
bash run_gen_seq.sh $JC 0.30 law_se > gen_law_se.log 2>&1
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$JC | job=gen law_se | RELEASE" >> "$NR/gpu_ledger.txt"
grep -q "GEN_SEQ_DONE" gen_law_se.log && ! grep -q "^FAILED" gen_law_se.log || { echo "CHAIN_LAWSE_FAILED generation (see gen_law_se.log) $(date)"; exit 1; }
echo "=== $(date) generation ended"; wc -l candidates_law_se_*.csv

DG=$($PYG t2_lawse.py --body-digest 2>/dev/null | grep "^BODY_DIGEST"); DA=$($PYA t2_lawse.py --body-digest 2>/dev/null | grep "^BODY_DIGEST")
echo "gemma4:   $DG"; echo "ai_usage: $DA"
[ -n "$DG" ] && [ "$(echo $DG | awk '{print $2, $3, $4}')" = "$(echo $DA | awk '{print $2, $3, $4}')" ] || { echo "CHAIN_LAWSE_FAILED candidate bodies / dense texts differ between the two environments $(date)"; exit 1; }

bash run_bank_retry.sh $JC $U open qwen14b,phi4 law_se
[ -f bank_scores_law_se__open.npz ] || { echo "CHAIN_LAWSE_FAILED candidate judging $(date)"; exit 1; }
until grep -q -E "LAWSE_DENSE_OK|LAWSE_DENSE_FAILED|LAWSE_DENSE_EVAL_FAILED" $L/dense_standard/run_lawse_dense.out 2>/dev/null; do sleep 60; done
grep -q LAWSE_DENSE_OK $L/dense_standard/run_lawse_dense.out || { echo "CHAIN_LAWSE_FAILED dense training (see $L/dense_standard/run_lawse_dense.out) $(date)"; exit 1; }
bash run_dense_fix.sh $DC open qwen14b,phi4 law_se
[ -f dense_scores_law_se__open.csv ] || { echo "CHAIN_LAWSE_FAILED candidate dense scoring $(date)"; exit 1; }
echo "CHAIN_LAWSE_DONE $(date)"
