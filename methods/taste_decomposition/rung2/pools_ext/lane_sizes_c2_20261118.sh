#!/bin/bash
# sk3, the two 70B-class generators of the size ladder (2026-11-18). usage: lane_sizes_c2_20261118.sh ["cards to watch"] [judge util] [hours, default 12]
# Each engine needs a card nearly empty (about 166 GB). The lane surveys the watched cards every five minutes and takes one only when it is
# that empty, for the length of one generation (about an hour), then releases it; a size is given up after six failed starts or the time limit. Then the sizes that were written are judged and dense-scored under the tag "osize3". One engine at a time; each exits.
# Markers: BIG_GEN_OK|BIG_GEN_SKIPPED <family>, LANE_C_DONE, LANE_C_FAILED <step>
CARDS=${1:-"0 4 5 6"}; JU=${2:-.45}; HOURS=${3:-12}          # cards to watch (never 1 or 2; 3 and 7 carry the other lanes)
case " $CARDS " in *" 1 "*|*" 2 "*) echo "cards 1 and 2 are kept free"; exit 2;; esac
NR=/lfs/skampere3/0/alexspan/norm-research; P=$NR/methods/taste_decomposition/rung2/pools_ext; cd $P || exit 1
POOLSETS="hashtagwars_verdict bbc homepage patent_outcome so mathse_bounty peer_curation reedsy"
TASKS="patent_outcome homepage_curation_storygrouped bbc_mostread reedsy_contest so_votes hashtagwars_verdict so_accepted mathse_bounty peer_bestpaper"
PY=/lfs/skampere3/0/alexspan/envs/gemma4/bin/python
rows() { $PY -c "import csv, sys; csv.field_size_limit(10 ** 9); print(sum(1 for _ in csv.DictReader(open(sys.argv[1]))))" "$1" 2>/dev/null || echo 0; }
freecard() {   # -> the watched card with the most free memory, if it has at least $1 GB free
  for c in $CARDS; do echo "$(timeout 25 nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i $c | awk -F, '{print int(($1-$2)/1024)}') $c"; done | sort -rn | awk -v need=$1 'NR==1 && $1>=need {print $2}'
}
T_END=$(( $(date +%s) + HOURS * 3600 ))
echo "=== $(date) lane_sizes_c2 watching cards $CARDS for $HOURS h"
FAMS=""; C=""
for F in llama70b qwen72b; do
  try=0
  while [ $(date +%s) -lt $T_END ] && [ $try -lt 6 ]; do
    C=$(freecard 166)
    if [ -z "$C" ]; then sleep 300; continue; fi
    try=$((try+1)); echo "$(date '+%F %T') $F try $try on card $C"
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$C | job=lane_sizes_c2 $F generation | CLAIM" >> $NR/gpu_ledger.txt
    GPU_MEM_UTIL=.88 bash ./run_gen_sizes.sh $F $C 50 $POOLSETS > gen_sizes_${F}_try$try.log 2>&1
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$C | job=lane_sizes_c2 $F generation | RELEASE" >> $NR/gpu_ledger.txt
    grep -q "^FAILED $F" gen_sizes_${F}_try$try.log || break
    sleep 180
  done
  SHORT=""; for PS in $POOLSETS; do [ "$(rows candidates_${PS}_$F.csv)" -ge 295 ] || SHORT="$SHORT $PS($(rows candidates_${PS}_$F.csv))"; done
  if [ -z "$SHORT" ]; then echo "BIG_GEN_OK $F $(date)"; FAMS="$FAMS,$F"; else echo "BIG_GEN_SKIPPED $F: incomplete:$SHORT"; fi
done
FAMS=${FAMS#,}
if [ -n "$FAMS" ]; then
  C=""; while [ -z "$C" ] && [ $(date +%s) -lt $(( T_END + 7200 )) ]; do C=$(freecard 90); [ -z "$C" ] && sleep 300; done      # the judge needs about 85 GB
  [ -n "$C" ] || { echo "LANE_C_FAILED no card with 90 GB free for scoring $FAMS"; exit 1; }
  echo "=== $(date) scoring $FAMS under osize3 on card $C"
  echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$C | job=lane_sizes_c2 scoring osize3 | CLAIM" >> $NR/gpu_ledger.txt
  bash run_score_v2.sh $C $JU osize3 $FAMS $TASKS > score_osize3.log 2>&1
  echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$C | job=lane_sizes_c2 scoring osize3 | RELEASE" >> $NR/gpu_ledger.txt
  BAD=""; for T in $TASKS; do grep -q "BANK_OK $T" score_osize3.log && grep -q "DENSE_OK $T" score_osize3.log || BAD="$BAD $T"; done
  [ -z "$BAD" ] && echo "LANE_C_DONE $FAMS $(date)" || echo "LANE_C_FAILED osize3 scoring:$BAD (see score_osize3.log)"
else
  echo "LANE_C_FAILED neither 70B-class model could be generated in $HOURS h $(date)"
fi
