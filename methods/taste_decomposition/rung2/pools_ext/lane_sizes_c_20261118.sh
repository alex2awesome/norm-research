#!/bin/bash
# sk3, the two 70B-class generators of the size ladder (2026-11-18). usage: lane_sizes_c_20261118.sh <card> [judge util, default .45]   (never card 1 or 2)
# Each engine needs the card nearly empty (about 164 GB): a size is tried up to three times, ten minutes apart, and skipped if the card
# never has the room. Then the sizes that were written are judged and dense-scored under the tag "osize3". One engine at a time; each exits.
# Markers: BIG_GEN_OK|BIG_GEN_SKIPPED <family>, LANE_C_DONE, LANE_C_FAILED <step>
C=$1; JU=${2:-.45}
case "$C" in ""|1|2) echo "usage: lane_sizes_c_20261118.sh <card> [judge util]   (cards 1 and 2 are kept free)"; exit 2;; esac
NR=/lfs/skampere3/0/alexspan/norm-research; P=$NR/methods/taste_decomposition/rung2/pools_ext; cd $P || exit 1
POOLSETS="hashtagwars_verdict bbc homepage patent_outcome so mathse_bounty peer_curation reedsy"
TASKS="patent_outcome homepage_curation_storygrouped bbc_mostread reedsy_contest so_votes hashtagwars_verdict so_accepted mathse_bounty peer_bestpaper"
PY=/lfs/skampere3/0/alexspan/envs/gemma4/bin/python
rows() { $PY -c "import csv, sys; csv.field_size_limit(10 ** 9); print(sum(1 for _ in csv.DictReader(open(sys.argv[1]))))" "$1" 2>/dev/null || echo 0; }
echo "=== $(date) lane_sizes_c card $C"
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$C | job=lane_sizes_c 70B-class generators | CLAIM" >> $NR/gpu_ledger.txt
FAMS=""
for F in llama70b qwen72b; do
  DONE=0
  for try in 1 2 3; do
    FREE=$(timeout 25 nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i $C | awk -F, '{print int(($1-$2)/1024)}')
    if [ "${FREE:-0}" -lt 164 ]; then echo "$(date '+%T') $F try $try: card $C has ${FREE:-?} GB free, need about 164"; sleep 600; continue; fi
    GPU_MEM_UTIL=.88 bash ./run_gen_sizes.sh $F $C 50 $POOLSETS > gen_sizes_${F}_try$try.log 2>&1
    grep -q "^FAILED $F" gen_sizes_${F}_try$try.log || { DONE=1; break; }
    sleep 120
  done
  SHORT=""; for PS in $POOLSETS; do [ "$(rows candidates_${PS}_$F.csv)" -ge 295 ] || SHORT="$SHORT $PS($(rows candidates_${PS}_$F.csv))"; done
  if [ -z "$SHORT" ]; then echo "BIG_GEN_OK $F $(date)"; FAMS="$FAMS,$F"; else echo "BIG_GEN_SKIPPED $F: incomplete:$SHORT"; fi
done
FAMS=${FAMS#,}
if [ -n "$FAMS" ]; then
  echo "=== $(date) scoring $FAMS under osize3"
  bash run_score_v2.sh $C $JU osize3 $FAMS $TASKS > score_osize3.log 2>&1
  BAD=""; for T in $TASKS; do grep -q "BANK_OK $T" score_osize3.log && grep -q "DENSE_OK $T" score_osize3.log || BAD="$BAD $T"; done
  [ -z "$BAD" ] && echo "LANE_C_DONE $FAMS $(date)" || echo "LANE_C_FAILED osize3 scoring:$BAD (see score_osize3.log)"
else
  echo "LANE_C_FAILED neither 70B-class model could be generated $(date)"
fi
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$C | job=lane_sizes_c | RELEASE rc=0" >> $NR/gpu_ledger.txt
