#!/bin/bash
# sk3: restart everything that the GPU driver hang of 2026-11-15 (from about 19:50 PST) froze or left queued. Run ONCE, after a reboot.
# usage: relaunch_20261116.sh <card X> <card Y> <card Z>      (never 1 or 2; survey nvidia-smi first)
#   card X: outcome/benchmark sets (one judge engine at a time) + reedsy_contest dense; afterwards compet_editorial (dense + generation + judge)
#   card Y: law_se dense and candidate dense scoring; then wp_award (judge + dense); then patent_outcome judging and generation
#   card Z: patent_outcome dense (3 seeds, about 7.5 h) + reedsy_contest judging and generation
# Peak memory per card by this plan: X about 145 GB, Y about 130 GB, Z about 135 GB (judge .45-.48 of a card, dense up to 47 GB at 1024 tokens,
# up to about 90 GB at 2048 tokens for compet_editorial). Logs: pools_ext/{lane_x,lane_y,chain_reedsy,chain_patents}_r2.log, chain_wpextra_r2.log.
X=$1; Y=$2; Z=$3
for c in "$X" "$Y" "$Z"; do case "$c" in ""|1|2) echo "usage: relaunch_20261116.sh <X> <Y> <Z>  (cards 1 and 2 are kept free)"; exit 2;; esac; done
NR=/lfs/skampere3/0/alexspan/norm-research; P=$NR/methods/taste_decomposition/rung2/pools_ext; cd $P || exit 1
# refuse to run while any job of the earlier launch is still alive (the driver came back without a reboot: those jobs continue by themselves)
if pgrep -u "$(id -un)" -f "train_reward_model.py|score_bank_ext.py|dense_score_ext.py|generate_ext.py|chain_(so_mined|bench2|lawse|reedsy|wpextra|patents_b|compet)\.sh" > /dev/null; then
  echo "RELAUNCH_REFUSED jobs of the earlier launch are still alive:"; pgrep -u "$(id -un)" -af "train_reward_model.py|score_bank_ext.py|dense_score_ext.py|generate_ext.py|chain_(so_mined|bench2|lawse|reedsy|wpextra|patents_b|compet)\.sh" | cut -c1-160; exit 1
fi
[ -f relaunch_20261116.started ] && { echo "RELAUNCH_REFUSED already started: $(cat relaunch_20261116.started)"; exit 1; }
echo "$(date) cards $X $Y $Z" > relaunch_20261116.started
# training runs that froze without RUN_DONE: move the partial directory and its log aside (kept, never deleted) so the seed retrains cleanly
for d in $NR/datasets/law_se/dense_standard $NR/datasets/patents/patent_outcome/dense_standard; do
  for o in $d/rm_out_seed*_retrain20261115; do
    [ -d "$o" ] && [ ! -f "$o/RUN_DONE" ] || continue
    b=$(basename $o); mv "$o" "$d/hung_20261115__$b"; [ -f "$o.train.log" ] && mv "$o.train.log" "$d/hung_20261115__$b.train.log"
    echo "moved aside: $d/hung_20261115__$b"
  done
done
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | NOTE | GPU driver hang 2026-11-15: CLAIM lines of that evening without RELEASE belong to frozen jobs; relaunch on cards $X $Y $Z" >> "$NR/gpu_ledger.txt"
RD=$NR/datasets/creative-writing/reedsy_prompts/dense_standard/run_reedsy_dense.out
[ -f $RD ] && mv $RD $RD.before_relaunch_20261116     # so lane X never reads a marker of an earlier run
setsid nohup bash lane_x_20261116.sh $X $RD "REEDSY_DENSE_OK|REEDSY_DENSE_FAILED|REEDSY_DENSE_EVAL_FAILED" > lane_x_r2.log 2>&1 < /dev/null &
setsid nohup bash lane_y_20261116.sh $Y > lane_y_r2.log 2>&1 < /dev/null &
setsid nohup bash chain_reedsy.sh $Z $X .48 > chain_reedsy_r2.log 2>&1 < /dev/null &
WAIT_LOGS="lane_y_r2.log" WAIT_MARK="LANE_Y_DONE" setsid nohup bash chain_patents_b.sh $Y $Z .45 > chain_patents_r2.log 2>&1 < /dev/null &
sleep 5; echo "RELAUNCHED $(date): lane_x on $X, lane_y on $Y, chain_reedsy judge $Z dense $X, chain_patents_b judge $Y (after lane Y) dense $Z"
pgrep -u "$(id -un)" -af "lane_[xy]_20261116|chain_reedsy|chain_patents_b" | cut -c1-140
