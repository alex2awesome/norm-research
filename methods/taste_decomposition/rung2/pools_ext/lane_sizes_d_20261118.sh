#!/bin/bash
# sk3, repair lane of the generator size ladder (2026-11-18). usage: lane_sizes_d_20261118.sh ["cards to pick from", default "0 5 6"]   (never 1 or 2)
# Two things the first lanes got wrong, plus two models that did not generate:
#  * so_votes and so_accepted take their base judge scores from the sibling task so_accepted_baseonly under the SAME tag (base_from), and the
#    lanes' task lists did not include it, so their judge step fails for those two tasks. Here: (B) judge so_accepted_baseonly for every tag,
#    then (D) when a tag's main pass has ended, judge whichever of so_votes / so_accepted it could not (run_bank_retry.sh skips finished ones).
#  * gemma27b lost one pool set at engine start-up; the shared-cache copy of Qwen2.5-32B-Instruct is incomplete (7 of 17 shards, no tokenizer).
#    Here: (A) refill gemma27b, download Qwen2.5-32B-Instruct into the user's own cache (anonymous) and generate it; (C) score both under "osize4".
# Each step takes the emptiest of the listed cards when it has the room and gives it back; one engine at a time.
# Markers: SO_BASE_OK <tag>, FILL_OK|FILL_INCOMPLETE <family>, OSIZE4_DONE|OSIZE4_FAILED, SO_FIX_OK|SO_FIX_FAILED <tag>, LANE_D_DONE
CARDS=${1:-"0 5 6"}; JU=.45
case " $CARDS " in *" 1 "*|*" 2 "*) echo "cards 1 and 2 are kept free"; exit 2;; esac
NR=/lfs/skampere3/0/alexspan/norm-research; P=$NR/methods/taste_decomposition/rung2/pools_ext; cd $P || exit 1
export HOME=/lfs/skampere3/0/alexspan HF_HOME=/lfs/skampere3/0/shared_hf_cache HF_MODULES_CACHE=/lfs/skampere3/0/alexspan/.hf_modules
PY=/lfs/skampere3/0/alexspan/envs/gemma4/bin/python
POOLSETS="hashtagwars_verdict bbc homepage patent_outcome so mathse_bounty peer_curation reedsy"
TASKS="patent_outcome homepage_curation_storygrouped bbc_mostread reedsy_contest so_votes hashtagwars_verdict so_accepted mathse_bounty peer_bestpaper"
rows() { $PY -c "import csv, sys; csv.field_size_limit(10 ** 9); print(sum(1 for _ in csv.DictReader(open(sys.argv[1]))))" "$1" 2>/dev/null || echo 0; }
pickcard() {   # $1 = GB that must be free; waits until one of the listed cards has it; prints the card
  while true; do
    c=$(for c in $CARDS; do echo "$(timeout 25 nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i $c | awk -F, '{print int(($1-$2)/1024)}') $c"; done | sort -rn | awk -v need=$1 'NR==1 && $1>=need {print $2}')
    [ -n "$c" ] && { echo $c; return; }; sleep 300
  done
}
led() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$1 | job=lane_sizes_d $2 | $3" >> $NR/gpu_ledger.txt; }
bank() { tag=$1; src=$2; shift 2; C=$(pickcard 95); led $C "bank $tag $*" CLAIM; bash run_bank_retry.sh $C $JU $tag $src "$@" >> score_so_fix_$tag.log 2>&1; led $C "bank $tag $*" RELEASE; }
SRC_osize="qwen3b,llama3b,qwen7b,llama8bi"; SRC_osize2="llama1b,gemma4b,gemma12b"; SRC_osize3="llama70b,qwen72b"
echo "=== $(date) lane_sizes_d, cards $CARDS"
# (B) base scores of the two Stack Overflow tasks, for the tags whose candidates exist
for tag in osize3 osize osize2; do
  eval src=\$SRC_$tag; bank $tag $src so_accepted_baseonly
  [ -f bank_scores_so_accepted_baseonly__$tag.npz ] && echo "SO_BASE_OK $tag $(date)" || echo "SO_BASE_FAILED $tag (see score_so_fix_$tag.log)"
done
# (A) the two models that did not generate
C=$(pickcard 85); led $C "gemma27b fill" CLAIM
for try in 1 2 3; do GPU_MEM_UTIL=.40 bash ./run_gen_sizes.sh gemma27b $C 50 $POOLSETS > gen_sizes_fill_gemma27b_try$try.log 2>&1; grep -q "^FAILED gemma27b" gen_sizes_fill_gemma27b_try$try.log || break; sleep 90; done
led $C "gemma27b fill" RELEASE
env -u HF_HUB_OFFLINE HF_HUB_DISABLE_TELEMETRY=1 $PY - > qwen32b_download.log 2>&1 <<'PYEOF'
import os, shutil
os.environ.pop("HF_TOKEN", None); os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)
own = os.path.join(os.environ["HF_HOME"], "hub"); os.makedirs(own, exist_ok=True)
assert shutil.disk_usage(own).free / 1e9 > 300, "less than 300 GB free on the cache disk"
from huggingface_hub import snapshot_download
p = snapshot_download(repo_id="Qwen/Qwen2.5-32B-Instruct", cache_dir=own, token=False, max_workers=8, allow_patterns=["*.json", "*.safetensors", "*.txt", "LICENSE*", "README*"])
n = sum(f.endswith(".safetensors") for f in os.listdir(p)); print("QWEN32B_DOWNLOADED", p, n, "shards"); assert n == 17, n
PYEOF
if grep -q "QWEN32B_DOWNLOADED" qwen32b_download.log; then
  C=$(pickcard 100); led $C "qwen32b generation" CLAIM
  for try in 1 2 3; do GPU_MEM_UTIL=.50 bash ./run_gen_sizes.sh qwen32b $C 50 $POOLSETS > gen_sizes_fill_qwen32b_try$try.log 2>&1; grep -q "^FAILED qwen32b" gen_sizes_fill_qwen32b_try$try.log || break; sleep 90; done
  led $C "qwen32b generation" RELEASE
else
  echo "QWEN32B_DOWNLOAD_FAILED (see qwen32b_download.log): $(tail -1 qwen32b_download.log | cut -c1-160)"
fi
F4=""
for F in gemma27b qwen32b; do
  SHORT=""; for PS in $POOLSETS; do [ "$(rows candidates_${PS}_$F.csv)" -ge 295 ] || SHORT="$SHORT $PS($(rows candidates_${PS}_$F.csv))"; done
  if [ -z "$SHORT" ]; then echo "FILL_OK $F $(date)"; F4="$F4,$F"; else echo "FILL_INCOMPLETE $F:$SHORT"; fi
done
F4=${F4#,}
# (C) score them, with the Stack Overflow base block first
if [ -n "$F4" ]; then
  C=$(pickcard 95); led $C "scoring osize4 $F4" CLAIM
  bash run_bank_retry.sh $C $JU osize4 $F4 so_accepted_baseonly > score_osize4.log 2>&1
  bash run_score_v2.sh $C $JU osize4 $F4 $TASKS >> score_osize4.log 2>&1
  led $C "scoring osize4 $F4" RELEASE
  BAD=""; for T in $TASKS; do grep -q "BANK_OK $T" score_osize4.log && grep -q "DENSE_OK $T" score_osize4.log || BAD="$BAD $T"; done
  [ -z "$BAD" ] && echo "OSIZE4_DONE $F4 $(date)" || echo "OSIZE4_FAILED:$BAD (see score_osize4.log)"
fi
# (D) the Stack Overflow tasks a tag's main pass could not judge; the closed models' tag joins when their candidates are here
PENDING="osize3 osize osize2 csize"; CBASE=0; T_END=$(( $(date +%s) + 24 * 3600 ))
while [ -n "$PENDING" ] && [ $(date +%s) -lt $T_END ]; do
  NEXT=""
  for tag in $PENDING; do
    if [ $tag = csize ]; then
      [ -s closed_ready_20261118.txt ] || { NEXT="$NEXT $tag"; continue; }
      SRC_csize=$(tr -d ' \n' < closed_ready_20261118.txt)
      [ $CBASE = 1 ] || { bank csize $SRC_csize so_accepted_baseonly; CBASE=1; echo "SO_BASE_OK csize $(date)"; }
    fi
    grep -q "SCORE_CHAIN_DONE $tag" score_$tag.log 2>/dev/null || { NEXT="$NEXT $tag"; continue; }
    eval src=\$SRC_$tag; bank $tag $src so_votes so_accepted
    if [ -f bank_scores_so_votes__$tag.npz ] && [ -f bank_scores_so_accepted__$tag.npz ]; then echo "SO_FIX_OK $tag $(date)"; else echo "SO_FIX_FAILED $tag (see score_so_fix_$tag.log)"; fi
  done
  PENDING=$(echo $NEXT); [ -n "$PENDING" ] && sleep 300
done
[ -z "$PENDING" ] && echo "LANE_D_DONE $(date)" || echo "LANE_D_TIMEOUT still pending: $PENDING"
