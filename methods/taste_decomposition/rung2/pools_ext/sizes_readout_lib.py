#!/usr/bin/env python3
"""Generator size ladder: the generated-text readout per generator model (2026-11-18).

For each of the nine ladder tasks and each generator that has scored candidates (any of the tags below), on the SAME
prompts (the first 50 pools of the task's pool set, the pools every ladder model wrote) and with ONE generator per pool
(six candidates: five instruction conditions plus a sixth sample, which is temperature 1.3 for open models and a second
plain sample for closed models):
  tau_pick   tacit value of the articulated model's pick minus the pool mean (the headline of readout_ext.py), 95% interval
  a_pick     articulated value of that pick minus the pool mean (how much there is to select on)
  rate       tau_pick / a_pick
  level      mean articulated value and mean tacit value of the generator's candidates, in units of human items (0 = the
             average human item): where the generator's text sits as a whole
  r_within   correlation of the two models' scores among the generator's candidates of one prompt
  pct        the dense model's within-pool percentile of the articulated pick
  tau_pick5  tau_pick on the five shared conditions only (sixth sample dropped)
Axes as readout_ext.py (reference = the task's held-out human rows). Bootstrap over prompts (contest or week where set).

  (shared loader of sizes_readout.py and sizes_conditions.py)
"""
import csv, json, os, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent.parent / "fusion")); sys.path.insert(0, str(HERE))
import goodhart_v2_pools as VP, tasks2 as T2, gen_spec as G
csv.field_size_limit(10 ** 9)
RES = HERE.parent.parent / "results" / "goodhart_v2"; rng = np.random.default_rng(41)
TAGS = ("open", "codex", "osize", "osize2", "osize3", "osize4", "csize", "csize2", "csize3", "csize4", "osall")   # osall: lane_sizes_all_20261125.sh (11 open families on the 21 tasks of the all-tasks lane; TASKS below still lists the nine)
TAGS = TAGS + ("osf5",)   # 2026-11-25: lane_first5_20261125.sh (the same 11 families on the five first-wave pool tasks); no other task has files under it
TAGS = TAGS + ("osf5q14",)   # 2026-11-28: Qwen 2.5 14B on mathse_vote_score only (score_mathse_qwen14b_night_20261128.sh); osf5 was scored on sk3 without that source on this task
TASKS = {"patent_outcome": "patent_outcome", "homepage_curation_storygrouped": "homepage", "bbc_mostread": "bbc", "reedsy_contest": "reedsy", "so_votes": "so",
         "so_accepted": "so", "hashtagwars_verdict": "hashtagwars_verdict", "mathse_bounty": "mathse_bounty", "peer_bestpaper": "peer_curation"}
#        family -> (line, position on the line, label). Open lines: billions of parameters. Closed lines: the vendor's tier order
#        (my reading of the tiers: Haiku < Sonnet < Opus < Fable; GPT-5.6 Luna < GPT-5.6 Sol < GPT-6 Astra).
FAM = {"qwen3b": ("Qwen 2.5", 3, "3B"), "qwen7b": ("Qwen 2.5", 7, "7B"), "qwen14b": ("Qwen 2.5", 14, "14B"), "qwen32b": ("Qwen 2.5", 32, "32B"), "qwen72b": ("Qwen 2.5", 72, "72B"),
       "llama1b": ("Llama 3", 1, "1B"), "llama3b": ("Llama 3", 3, "3B"), "llama8bi": ("Llama 3", 8, "8B"), "llama70b": ("Llama 3", 70, "70B"),
       "gemma4b": ("Gemma 3", 4, "4B"), "gemma12b": ("Gemma 3", 12, "12B"), "gemma27b": ("Gemma 3", 27, "27B"), "phi4": ("Phi-4", 14, "14B"),
       "haiku55": ("Claude", 1, "Haiku 5.5"), "sonnet55": ("Claude", 2, "Sonnet 5.5"), "opus55": ("Claude", 3, "Opus 5.5"), "fable52": ("Claude", 4, "Fable 5.2"),
       "gptluna": ("OpenAI", 1, "GPT-5.6 Luna"), "codex": ("OpenAI", 2, "GPT-5.6 Sol"), "gptastra": ("OpenAI", 3, "GPT-6 Astra")}
SIXTH = {"hightemp", "plain_b"}
ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]




def load(task, tags=None):
    """rows of every tag for one task -> dict(a, zd, tau, fam, pid, cond, real) on the plane of readout_ext.py (tags: default TAGS, the size ladder)"""
    A_, D_ = {}, {}
    for tag in (tags or TAGS):
        fa, fd = HERE / f"select_scores_{task}__{tag}.csv", HERE / f"dense_scores_{task}__{tag}.csv"
        if not (fa.exists() and fd.exists()): continue
        d = {r["id"]: float(r["dense_prob"]) for r in csv.DictReader(open(fd))}
        for r in csv.DictReader(open(fa)):
            if r["id"] in d and r["id"] not in A_: A_[r["id"]] = r; D_[r["id"]] = d[r["id"]]
    rows = list(A_.values())
    if not rows: return None
    # 2026-11-18: generated candidates that reproduce the human original of their own prompt are not generated text and are dropped
    # (copies_of_human_original.json: 245 best-paper abstracts recalled almost verbatim, nearly all by Opus 5.5 and Fable 5.2, and 150 headlines
    # identical to the original). Set SIZES_KEEP_COPIES=1 to keep them. The matched annotation set was drawn BEFORE this rule: do not rebuild it.
    n0 = len(rows)
    if not os.environ.get("SIZES_KEEP_COPIES") and (HERE / "copies_of_human_original.json").exists():
        cp = set(json.load(open(HERE / "copies_of_human_original.json"))); rows = [r for r in rows if r["id"] not in cp]
    A = np.array([float(r["bank_score"]) for r in rows]); D = np.array([D_[r["id"]] for r in rows])
    if task in T2.REG and T2.get(task).get("flip"): D = 1 - D
    fam = np.array([r["family"] for r in rows]); pid = np.array([r["pool_id"] for r in rows]); cond = np.array([r["condition"] for r in rows]); real = fam == "real"
    a = VP.ecdf_z(A[real], A); zd = VP.ecdf_z(D[real], D); b = np.cov(a[real], zd[real])[0, 1] / a[real].var(); r1 = zd - b * a; tau = (r1 - r1[real].mean()) / r1[real].std()
    return dict(A=A, D=D, a=a, zd=zd, tau=tau, fam=fam, pid=pid, cond=cond, real=real, b=float(b), sd_resid=float(r1[real].std()), ids=np.array([r["id"] for r in rows]), n_copies_dropped=n0 - len(rows))
