#!/bin/bash
# sk3: (1) mined rounds of so_bounty (rounds 1-4) and so_accepted (rounds 1-3) for the stored candidates and reference rows; the base
#          block is reused from bank_scores_<task>_baseonly__<tag>.npz (the 2026-11-11 runs), so only the mined criteria are judged;
#      (2) the two Stack Overflow outcome item sets: base block judged under so_accepted_baseonly, reused by so_votes, then dense.
# usage: chain_so_mined.sh <card>
C=$1; cd /lfs/skampere3/0/alexspan/norm-research/methods/taste_decomposition/rung2/pools_ext
for t in so_bounty so_accepted; do for g in open codex; do
  [ -f bank_scores_${t}_baseonly__${g}.npz ] || { echo "CHAIN_SO_MINED_FAILED no base-only file for $t $g"; exit 1; }
  [ -f bank_scores_${t}__${g}.npz ] && mv bank_scores_${t}__${g}.npz bank_scores_${t}__${g}.npz.baseonly_20261111   # so run_bank_retry does not skip the task
done; done
bash run_bank_retry.sh $C 0.45 open qwen14b,phi4 so_bounty so_accepted
bash run_bank_retry.sh $C 0.45 codex codex so_bounty so_accepted
echo "SO_MINED_DONE $(date)"
for N in sovotes_to_accepted sovotes_to_bounty; do
  bash run_bank_retry.sh $C 0.45 x_$N x:$N so_accepted_baseonly so_votes
  bash run_dense_fix.sh $C x_$N x:$N so_votes
  echo "X_DONE $N $(date)"
done
echo "CHAIN_SO_MINED_DONE $(date)"
