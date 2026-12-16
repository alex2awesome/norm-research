#!/bin/bash
# v3 (2026-11-19 evening) = v2 plus plain-chat sources (fifth argument, generate_ext.py through run_gen_sizes.sh) and a large share for the
# reasoning models with a long reasoning budget (*_rb16k: .80 of a card, so that enough sequences run at once).
# usage: lane_patient_v3_20261119.sh <cards, comma list, never 1 or 2> <tag> "<doc models>" "<models for chat with examples>" "<plain-chat families>"
# v2 (01:35, same night). v1 started a judge beside a recon-train job whose memory use swings between 82 and 161 GB: that job could run out of
# memory because of us. v2 therefore (a) never uses a card that hosts a recon_train_lora process, (b) reads the list of cards it may use from
# patient_cards.txt at every look (edit that file to add or remove cards while lanes run; the first argument is only the fallback),
# (c) leaves a 150-second claim on a card it is about to use, so two patient lanes do not start on the same card at the same moment.
# sk3, 2026-11-19 01:30. A version of the pre-/post-training lane for a crowded server. Since about 00:50 other jobs on this account
# (recon-train-* containers of another project) take every card that has room, so an engine started with three quick tries
# (lane_ptx_v2 / v3) loses its model and a judge that asks for .45 of a card cannot start. This lane does not give up quickly:
#   - every engine start first WAITS until one card of the list has enough free memory (generation: the model's share; judge: .45, else .41;
#     dense scorer: 40 GB), then starts there; a failed start waits and tries again (up to 12 tries per model or task);
#   - a model whose candidates are already complete is not generated again; a task that already has its score file is skipped;
#   - a model whose checkpoint is still downloading waits for its PTX_OK line;
#   - document-style prompts and the chat prompt with examples only (no plain chat mode).
# usage: lane_patient_20261119.sh <cards, comma list, never 1 or 2> <tag> "<doc models>" "<models for chat with examples>"
# Markers as the other lanes: PTX_GEN_OK|PTX_GEN_SKIPPED <source>, LANE_TAG_DONE|LANE_TAG_FAILED <tag>, LANE_PTX_DONE <tag> sources ...
CARDS=${1//,/ }; TAG=$2; DOCM=$3; FSM=$4; CHATM=$5
for c in $CARDS; do case "$c" in 1|2) echo "cards 1 and 2 are kept free"; exit 2;; esac; done
export HOME=/lfs/skampere3/0/alexspan HF_HOME=/lfs/skampere3/0/shared_hf_cache HF_MODULES_CACHE=/lfs/skampere3/0/alexspan/.hf_modules XDG_CACHE_HOME=/lfs/skampere3/0/alexspan/.cache
export VLLM_CACHE_ROOT=$HOME/.cache/vllm TRITON_CACHE_DIR=$HOME/.cache/triton HF_HUB_OFFLINE=1
export NR_REPO=/lfs/skampere3/0/alexspan/norm-research HF_SHARED=/lfs/skampere3/0/shared_hf_cache CUDA_DEVICE_ORDER=PCI_BUS_ID
P=$NR_REPO/methods/taste_decomposition/rung2/pools_ext; cd $P || exit 1
PY=/lfs/skampere3/0/alexspan/envs/gemma4/bin/python; PYD=/lfs/skampere3/0/alexspan/envs/ai_usage/bin/python
POOLSETS="hashtagwars_verdict bbc homepage patent_outcome so mathse_bounty peer_curation reedsy"
TASKS="patent_outcome homepage_curation_storygrouped bbc_mostread reedsy_contest so_votes hashtagwars_verdict so_accepted mathse_bounty peer_bestpaper"
rows() { $PY -c "import csv, sys; csv.field_size_limit(10 ** 9); print(sum(1 for r in csv.DictReader(open(sys.argv[1])) if r['text'].strip()))" "$1" 2>/dev/null || echo 0; }
share() { case "$1" in *70b*|*72b*) echo .88;; *_rb16k) echo .80;; *32b*|*31b*|*27b*|*26b*) echo .50;; *14b*|*12b*) echo .32;; *) echo .24;; esac; }
need() { case "$(share $1)" in .88) echo 166000;; .80) echo 151000;; .50) echo 96000;; .32) echo 63000;; *) echo 48000;; esac; }      # MiB that must be free (nvidia-smi) before the start
complete() { S=""; for PS in $POOLSETS; do [ "$(rows candidates_${PS}_$1.csv)" -ge 240 ] || S="$S $PS($(rows candidates_${PS}_$1.csv))"; done; echo "$S"; }
freeof() { timeout 25 nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits -i $1 2>/dev/null | awk -F, '{print $2-$1}'; }
cards() { L=$(cat patient_cards.txt 2>/dev/null | tr ',' ' '); L=${L:-$CARDS}; O=""; for c in $L; do case "$c" in 0|3|4|5|6|7) O="$O $c";; esac; done; echo $O; }   # never 1 or 2
recon() {   # true if card $1 hosts a recon_train_lora process (another project of this account; its memory use swings, so we do not share with it)
  U=$(timeout 25 nvidia-smi --query-gpu=uuid --format=csv,noheader -i $1 2>/dev/null); [ -n "$U" ] || return 0
  for p in $(timeout 25 nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader 2>/dev/null | grep "$U" | awk -F', ' '{print $2}'); do
    ps -o args= -p $p 2>/dev/null | grep -q "recon_train_lora" && return 0
  done; return 1; }
claimed() { f=/tmp/alexspan_patient_claim_$1; [ -f $f ] && [ $(( $(date +%s) - $(stat -c %Y $f) )) -lt 150 ]; }
usable() { F=$(freeof $1); [ "${F:-0}" -ge $2 ] && ! claimed $1 && ! recon $1; }      # <card> <MiB needed>
pick() { for i in $(seq 1440); do for c in $(cards); do if usable $c $1; then touch /tmp/alexspan_patient_claim_$c; echo $c; return 0; fi; done; sleep 60; done; return 1; }   # waits up to 24 h
repo() { case "$1" in tulu70b_sft) echo allenai/Llama-3.1-Tulu-3-70B-SFT;; tulu70b_dpo) echo allenai/Llama-3.1-Tulu-3-70B-DPO;; tulu70b) echo allenai/Llama-3.1-Tulu-3-70B;;
         olmo32b_think_sft) echo allenai/Olmo-3-32B-Think-SFT;; olmo32b_think_dpo) echo allenai/Olmo-3-32B-Think-DPO;; olmo32b_think) echo allenai/Olmo-3-32B-Think;; esac; }
SRC=""
gen() {   # <model> <suffix: __doc or __fs> [--wrap]
  M=$1; SUF=$2; FLAG=$3
  if [ -z "$(complete ${M}${SUF})" ]; then echo "PTX_GEN_OK ${M}${SUF} (candidates already complete) $(date)"; SRC="$SRC,${M}${SUF}"; return; fi
  R=$(repo $M); if [ -n "$R" ]; then for i in $(seq 720); do grep -q "^PTX_OK $R " ptx_download_chain.log ptx_download_wave2.log 2>/dev/null && break; sleep 60; done; fi
  for try in $(seq 12); do
    C=$(pick $(need $M)) || break
    echo "$(date '+%F %T') ${M}${SUF} try $try on card $C"
    CUDA_VISIBLE_DEVICES=$C GPU_MEM_UTIL=$(share $M) $PY generate_doc.py --model $M $FLAG --variant ${DOC_VARIANT:-D} --temp ${DOC_TEMP:-1.0} > gen_patient2_${M}${SUF}_try$try.log 2>&1 && break
    sleep 120
  done
  S=$(complete ${M}${SUF}); if [ -z "$S" ]; then echo "PTX_GEN_OK ${M}${SUF} $(date)"; SRC="$SRC,${M}${SUF}"; else echo "PTX_GEN_SKIPPED ${M}${SUF}: incomplete:$S | $(grep -E "Error|error:" gen_patient2_${M}${SUF}_try*.log | grep -v core.py | tail -1 | cut -c1-160)"; fi
}
gen_chat() {   # <family>: plain chat, six conditions per pool, one engine per pool set (resumable)
  M=$1
  if [ -z "$(complete $M)" ]; then echo "PTX_GEN_OK $M (candidates already complete) $(date)"; SRC="$SRC,$M"; return; fi
  for try in $(seq 6); do
    C=$(pick $(need $M)) || break
    echo "$(date '+%F %T') $M plain chat try $try on card $C"
    GPU_MEM_UTIL=$(share $M) bash ./run_gen_sizes.sh $M $C 50 $POOLSETS > gen_patient3_chat_${M}_try$try.log 2>&1
    [ -z "$(complete $M)" ] && break
    sleep 120
  done
  S=$(complete $M); if [ -z "$S" ]; then echo "PTX_GEN_OK $M $(date)"; SRC="$SRC,$M"; else echo "PTX_GEN_SKIPPED $M: incomplete:$S | $(grep -E "Error|error:" gen_patient3_chat_${M}_try*.log | grep -v core.py | tail -1 | cut -c1-160)"; fi
}
echo "=== $(date) lane_patient v3 cards $CARDS tag $TAG | doc: $DOCM | chat with examples: $FSM | plain chat: $CHATM"
for M in $DOCM; do gen $M __doc ""; done
for M in $FSM; do gen $M __fs --wrap; done
for M in $CHATM; do gen_chat $M; done
SRC=${SRC#,}
[ -n "$SRC" ] || { echo "LANE_TAG_FAILED $TAG: nothing was generated"; exit 1; }
# scoring: environment of run_score_v2.sh
export HF_HUB_CACHE=/lfs/skampere3/0/shared_hf_cache GEMMA4_PATH=/lfs/skampere3/0/shared_hf_cache/models--google--gemma-4-31b-it
export AOPS_DENSE=runs/aops_same_approach_dense_llama8b/full_subset_1_0/best_model
for T in so_accepted_baseonly $TASKS; do
  [ -f bank_scores_${T}__$TAG.npz ] && continue
  for try in $(seq 12); do
    C=""; U=""
    for i in $(seq 1440); do
      for c in $(cards); do if usable $c 84500; then C=$c; U=.45; break 2; elif usable $c 77500; then C=$c; U=.41; break 2; fi; done
      sleep 60
    done
    [ -n "$C" ] && touch /tmp/alexspan_patient_claim_$C
    [ -n "$C" ] || break
    echo "=== $(date) bank $T $TAG try $try card $C util $U" >> score_$TAG.log
    CUDA_VISIBLE_DEVICES=$C $PY score_bank_ext.py --task $T --sources $SRC --tag $TAG --util $U >> score_$TAG.log 2>&1 && break
    sleep 90
  done
done
for T in $TASKS; do
  [ -f dense_scores_${T}__$TAG.csv ] && continue
  for try in $(seq 12); do
    C=$(pick 40000) || break
    echo "=== $(date) dense $T $TAG try $try card $C" >> score_$TAG.log
    CUDA_VISIBLE_DEVICES=$C $PYD dense_score_ext.py --task $T --sources $SRC --tag $TAG >> score_$TAG.log 2>&1 && break
    sleep 90
  done
done
BAD=""; for T in $TASKS; do [ -f bank_scores_${T}__$TAG.npz ] && [ -f dense_scores_${T}__$TAG.csv ] || BAD="$BAD $T"; done
[ -z "$BAD" ] && echo "LANE_TAG_DONE $TAG $(date)" || echo "LANE_TAG_FAILED $TAG:$BAD (see score_$TAG.log)"
echo "LANE_PTX_DONE $TAG sources $SRC $(date)"
