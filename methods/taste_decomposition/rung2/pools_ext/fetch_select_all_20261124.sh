#!/bin/bash
# laptop: fetch what lane_scaling_all_20261124.sh (sk3) has finished, fit the articulated model on every task that has new scores, and read out.
# usage: fetch_select_all_20261124.sh [parallel fits, default 3] [noreadout]
# Safe to run again: rsync copies only new files; select_multi.py skips a tag whose select file is newer than its bank file.
cd "$(dirname "$0")"; PAR=${1:-3}
RS="ssh -o ProxyCommand=none -o ControlMaster=auto -o ControlPath=$HOME/.ssh/sockets/scaling_20261124b -o ControlPersist=16h -o ConnectTimeout=25"
R=sk3:/lfs/skampere3/0/alexspan/norm-research/methods/taste_decomposition/rung2/pools_ext
rsync -a -e "$RS" --exclude='*_test*' --include='bank_scores_*__rb3.npz' --include='bank_scores_*__ag2.npz' --include='dense_scores_*__rb3.csv' --include='dense_scores_*__ag2.csv' \
  --include='candidates_*_ag*__qwen14b.csv' --include='candidates_*_qwen3_14b.csv' --include='candidates_*_qwen3_8b.csv' --include='candidates_*_qwen3_4b.csv' --include='candidates_*_qwen3_*__rb*.csv' \
  --include='think_trace_*.csv' --include='agents_trace_*_qwen14b.jsonl' --include='lane_scaling_all.log' --exclude='*' $R/ ./ 2>&1 | grep -v "chdir to home" ; [ ${PIPESTATUS[0]} = 0 ] || { echo "rsync failed"; exit 1; }
AG=qwen14b; SRC_R=""; for m in qwen3_14b qwen3_8b qwen3_4b; do SRC_R="$SRC_R,$m"; for b in 128 512 2048 8192; do SRC_R="$SRC_R,${m}__rb$b"; done; done; SRC_R=${SRC_R#,}
SRC_A="agdraft__$AG,agind1__$AG"; for n in 2 4 8 16; do SRC_A="$SRC_A,agind${n}__$AG,agorc${n}__$AG"; done; for n in 2 4 8; do SRC_A="$SRC_A,agref${n}__$AG"; done
ALL="journalism_tweets si_v2 chandra_humor_v2 chandra_cw_v2 rr_community peer_verdict peer_revealed peer_curation compet_editorial code_v3 law_se so_bounty mathse_accepted_verdict aops_curation nc_responded nc_outcome nc_agree nc_cosign press_verdict cw_wigleaf_curation kindle_scout reedsy_contest"
TODO=""
for T in $ALL; do
  for TAG in rb3 ag2; do
    B=bank_scores_${T}__$TAG.npz; D=dense_scores_${T}__$TAG.csv; S=select_scores_${T}__$TAG.csv
    if [ -f $B ] && [ -f $D ] && { [ ! -f $S ] || [ $B -nt $S ]; }; then case " $TODO " in *" $T "*) ;; *) TODO="$TODO $T";; esac; fi
  done
done
echo "$(date +%T) tasks with new scores:${TODO:- none}"
[ -n "$TODO" ] && bash run_select_multi_20261118.sh "rb3:$SRC_R;ag2:$SRC_A" $PAR $TODO
N_R=$(ls select_scores_*__rb3.csv 2>/dev/null | wc -l); N_A=$(ls select_scores_*__ag2.csv 2>/dev/null | wc -l); echo "$(date +%T) fitted so far: reasoning tag $N_R of 21 tasks, team tag $N_A of 22 tasks"
[ "$2" = noreadout ] || python3 scaling_readout_all_20261124.py > scaling_readout_all.log 2>&1 && tail -3 scaling_readout_all.log | cut -c1-200
