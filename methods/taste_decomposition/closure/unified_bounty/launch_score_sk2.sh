#!/bin/bash
# Sync round-1 species + population to sk2 and launch the corpus-wide Gemma-4-31B
# scoring pass for the three UNIFIED-X bounty/verdict cells, under a PINNED GPU
# (per this campaign's dispatch spec -- unlike jokes_community's stacking runner,
# which hunts for whatever card has the most free memory).
#
# NOT RUN by the porting task that wrote this file -- GPU work is sealed-dispatch
# only. See DISPATCH.md / ROUND1_STATUS.md.
#
#   bash launch_score_sk2.sh                 # all three cells, round 1
#   bash launch_score_sk2.sh so_bounty_r1     # one cell/round
#
# WHAT GETS SHIPPED, and why `--relative`. `unified_cells.py` derives its own
# REPO path as two parents up from itself
# (methods/taste_decomposition/closure/unified_bounty/unified_cells.py -> REPO).
# rsync with `-a --relative`, run from the LOCAL repo root, reproduces exactly
# that directory shape under the remote campaigns root, so the remote checkout
# does not need to BE a full repo clone -- `REPO` on sk2 just resolves to
# /lfs/skampere2/0/alexspan/campaigns/unified_bounty and the population paths
# under it line up.  Only the population.csv.gz files are shipped (scoring
# reads `unified_cells.POP[cell]` directly, never the A/V bank or the OOF npz);
# the bank/OOF/dense-preds machinery this script does NOT need stays untouched.
#
# so_bounty's EXACT item view additionally needs two sk3-only files (see
# unified_score_gemma_maps.py's docstring): so_bounty_manual_population.jsonl.gz
# (question body) and qid_tags.json (question tags). Neither is shipped by this
# script. Without them, so_bounty scores on the title+answer-only
# APPROXIMATION (`_rows_so_bounty_approx`), which the scorer prints a warning
# about. To score so_bounty exactly, fetch both read-only from sk3 first:
#   scp sk3:/lfs/skampere3/0/alexspan/data/se_dumps/so_bounty_manual_population.jsonl.gz \
#       sk2:/lfs/skampere2/0/alexspan/campaigns/unified_bounty/so_bounty_aux.jsonl.gz
#   scp sk3:.../datasets/stackoverflow-votes/so_bounty/qid_tags.json \
#       sk2:/lfs/skampere2/0/alexspan/campaigns/unified_bounty/so_bounty_qid_tags.json
# and pass --so-bounty-aux/--so-bounty-tags to unified_score_gemma_maps.py below.
set -eu

JOBS="${1:-mathse_bounty_r1,so_bounty_r1,so_accepted_r1}"
GPU="${GPU:-2}"                # per this campaign's dispatch spec; override with GPU=<n>
GEMMA4_PATH=/lfs/skampere2/0/shared_hf_cache/models--google--gemma-4-31b-it/snapshots/3548789868c5356dbf307c98e6f609007b82b3eb
REMOTE_ROOT=/lfs/skampere2/0/alexspan/campaigns/unified_bounty
LOCAL="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$LOCAL/../../../.." && pwd)"     # closure/unified_bounty -> .. -> taste_decomposition -> .. -> methods -> .. -> REPO

CLOSURE_REL=methods/taste_decomposition/closure/unified_bounty

cd "$REPO"
ssh sk2 "mkdir -p $REMOTE_ROOT"
rsync -a --relative \
      "$CLOSURE_REL/unified_cells.py" \
      "$CLOSURE_REL/unified_score_gemma_maps.py" \
      "$CLOSURE_REL/harness_unified.py" \
      "$CLOSURE_REL/mathse_bounty_r1_species.json" \
      "$CLOSURE_REL/so_bounty_r1_species.json" \
      "$CLOSURE_REL/so_accepted_r1_species.json" \
      $(for c in mathse_bounty so_bounty so_accepted; do for f in ${c}_r1_species_strict.json ${c}_r1_routing_final.json; do [ -f "$CLOSURE_REL/$f" ] && printf "%s " "$CLOSURE_REL/$f"; done; done) \
      $(for t in ${JOBS//,/ }; do for f in ${t}_species.json ${t}_species_strict.json ${t}_routing_final.json; do [ -f "$CLOSURE_REL/$f" ] && printf "%s " "$CLOSURE_REL/$f"; done; done) \
      "datasets/math-se/mathse_bounty/population.csv.gz" \
      "datasets/stackoverflow-votes/so_bounty/population.csv.gz" \
      "datasets/stackoverflow-votes/va/population.csv.gz" \
      sk2:"$REMOTE_ROOT/"

ssh sk2 "export HOME=/lfs/skampere2/0/alexspan; cd $REMOTE_ROOT/$CLOSURE_REL && \
  mkdir -p \$HOME/campaigns/unified_bounty/logs && \
  GEMMA4_PATH=$GEMMA4_PATH \
  setsid nohup env CUDA_VISIBLE_DEVICES=$GPU \$HOME/envs/gemma4/bin/python \
    unified_score_gemma_maps.py --jobs $JOBS --gpu-mem 0.60 --max-model-len 8192 \
    > \$HOME/campaigns/unified_bounty/logs/score_${JOBS//,/_}.log 2>&1 & echo LAUNCHED \$!"
sleep 20
ssh sk2 "export HOME=/lfs/skampere2/0/alexspan; \
  tail -5 \$HOME/campaigns/unified_bounty/logs/score_${JOBS//,/_}.log; \
  pgrep -af unified_score_gemma_maps | head -2"
