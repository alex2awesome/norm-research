#!/bin/bash
# sk3 (2026-11-19 18:50). think_rb16k_run_20261119.sh was stopped one minute in (its shell only): card 0, meant for the SFT model, had been taken
# by another session's two-card job seconds before the launch. Its generation chains for the SFT+DPO and final models keep running on cards 6
# and 7. This script (1) generates the SFT model on the first card of the list with 151 GB free and no recon job, (2) waits for the two other
# chains to end, (3) hands all three to the patient lane, which fills any gap and scores them under one tag.
# usage: think_rb16k_finish_20261119.sh "<cards for the SFT model, never 1 or 2>" <tag>
CARDS_T=$1; TAG=$2
for c in $CARDS_T; do case "$c" in 0|3|4|5|6|7) ;; *) echo "cards 1 and 2 are kept free"; exit 2;; esac; done
cd /lfs/skampere3/0/alexspan/norm-research/methods/taste_decomposition/rung2/pools_ext || exit 1
PY=/lfs/skampere3/0/alexspan/envs/gemma4/bin/python
POOLSETS="hashtagwars_verdict bbc homepage patent_outcome so mathse_bounty peer_curation reedsy"
rows() { $PY -c "import csv, sys; csv.field_size_limit(10 ** 9); print(sum(1 for r in csv.DictReader(open(sys.argv[1])) if r['text'].strip()))" "$1" 2>/dev/null || echo 0; }
complete() { S=""; for PS in $POOLSETS; do [ "$(rows candidates_${PS}_$1.csv)" -ge 240 ] || S="$S $PS($(rows candidates_${PS}_$1.csv))"; done; echo "$S"; }
recon() { U=$(timeout 25 nvidia-smi --query-gpu=uuid --format=csv,noheader -i $1 2>/dev/null); [ -n "$U" ] || return 0
  for p in $(timeout 25 nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader 2>/dev/null | grep "$U" | awk -F', ' '{print $2}'); do ps -o args= -p $p 2>/dev/null | grep -q "recon_train_lora" && return 0; done; return 1; }
claimed() { f=/tmp/alexspan_patient_claim_$1; [ -f $f ] && [ $(( $(date +%s) - $(stat -c %Y $f) )) -lt 150 ]; }
pick() { for i in $(seq 1440); do for c in $CARDS_T; do F=$(timeout 25 nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $c 2>/dev/null); if [ "${F:-0}" -ge 151000 ] && ! claimed $c && ! recon $c; then touch /tmp/alexspan_patient_claim_$c; echo $c; return 0; fi; done; sleep 60; done; return 1; }
running() { pgrep -u alexspan -f "^bash ./run_gen_sizes.sh $1 " > /dev/null; }
echo "=== $(date) think_rb16k finish: SFT on one of [$CARDS_T], tag $TAG"
while running olmo7b_think_sft_rb16k; do sleep 20; done
M=olmo7b_think_sft_rb16k
for try in $(seq 6); do
  [ -z "$(complete $M)" ] && break
  C=$(pick) || break
  echo "$(date '+%F %T') $M try $try on card $C"
  GPU_MEM_UTIL=.80 bash ./run_gen_sizes.sh $M $C 50 $POOLSETS > gen_think_rb16k_sft_finish_try$try.log 2>&1
  sleep 60
done
echo "THINK_SFT_GEN $(date): incomplete pool sets:[$(complete $M)]"
while running olmo7b_think_dpo_rb16k || running olmo7b_think_rb16k; do sleep 60; done
echo "THINK_GEN_ALL_ENDED $(date) | prompts whose reasoning never closed: $(grep -h "reasoning never closed" gen_think_rb16k_*.log | awk '{n+=$NF} END {print n+0}')"
echo "5 4 3 6 7 0" > patient_cards.txt
bash ./lane_patient_v3_20261119.sh "5,4,3,6,7,0" $TAG "" "" "olmo7b_think_sft_rb16k olmo7b_think_dpo_rb16k olmo7b_think_rb16k" > lane_ptx_${TAG}p.log 2>&1
echo "THINK_RUN_DONE $TAG $(date) | $(grep -E "LANE_TAG_DONE|LANE_TAG_FAILED" lane_ptx_${TAG}p.log | tail -n 1)"
