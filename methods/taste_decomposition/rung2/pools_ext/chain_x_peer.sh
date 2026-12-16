#!/bin/bash
# sk3: cross-outcome scoring, science pairs. usage: chain_x_peer.sh <card>
# Each item set is judged on the criteria of the X task (reference rows are copied from the open tag) and scored by X's dense model.
C=$1; cd /lfs/skampere3/0/alexspan/norm-research/methods/taste_decomposition/rung2/pools_ext
run () {  # <X task> <item set>
  bash run_bank_retry.sh $C 0.41 x_$2 x:$2 $1
  bash run_dense_fix.sh $C x_$2 x:$2 $1
  echo "X_DONE $2 $(date)"
}
run peer_verdict verdict_to_citation
run peer_verdict verdict_to_oral
run peer_verdict verdict_to_bestpaper
run peer_revealed revealed_to_oral
run peer_revealed revealed_to_bestpaper
echo "CHAIN_X_PEER_DONE $(date)"
