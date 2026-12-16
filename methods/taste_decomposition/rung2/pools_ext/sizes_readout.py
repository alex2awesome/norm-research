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

  python3 sizes_readout.py   -> ../../results/goodhart_v2/pool_plane_sizes.json, prints one table per family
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
TAGS = ("open", "codex", "osize", "osize2", "osize3", "osize4", "csize", "csize2", "csize3", "csize4")
TASKS = {"patent_outcome": "patent_outcome", "homepage_curation_storygrouped": "homepage", "bbc_mostread": "bbc", "reedsy_contest": "reedsy", "so_votes": "so",
         "so_accepted": "so", "hashtagwars_verdict": "hashtagwars_verdict", "mathse_bounty": "mathse_bounty", "peer_bestpaper": "peer_curation"}
# 2026-11-26: SIZES_ALL=1 adds the 21 tasks of lane_sizes_all_20261125.sh (tag osall; the 11 open families + Qwen 2.5 14B, first 50 prompts) and
# writes pool_plane_sizes_all.json. The default run (the nine tasks above -> pool_plane_sizes.json, read by the paper figures) is unchanged.
# Prompt sets as scaling_readout_all_20261124.TASKS.
ALL21 = {"journalism_tweets": "tweets", "si_v2": "si", "chandra_humor_v2": "chandra_humor", "chandra_cw_v2": "chandra_cw", "rr_community": "rr_blurb",
         "peer_verdict": "peer_verdict", "peer_revealed": "peer_revealed", "peer_curation": "peer_curation", "compet_editorial": "compet_editorial",
         "code_v3": "code_v3", "law_se": "law_se", "so_bounty": "so_bounty", "mathse_accepted_verdict": "mathse_accepted", "aops_curation": "aops_curation",
         "nc_responded": "nc_responded", "nc_outcome": "nc_responded", "nc_agree": "nc_responded", "nc_cosign": "nc_responded", "press_verdict": "press_verdict",
         "cw_wigleaf_curation": "wigleaf", "kindle_scout": "kindle"}
SIZES_ALL = bool(os.environ.get("SIZES_ALL"))
if SIZES_ALL: TAGS = TAGS + ("osall",); TASKS = {**TASKS, **ALL21}
OUT_NAME = "pool_plane_sizes_all.json" if SIZES_ALL else "pool_plane_sizes.json"
#        family -> (line, position on the line, label). Open lines: billions of parameters. Closed lines: the vendor's tier order
#        (my reading of the tiers: Haiku < Sonnet < Opus < Fable; GPT-5.6 Luna < GPT-5.6 Sol < GPT-6 Astra).
FAM = {"qwen3b": ("Qwen 2.5", 3, "3B"), "qwen7b": ("Qwen 2.5", 7, "7B"), "qwen14b": ("Qwen 2.5", 14, "14B"), "qwen32b": ("Qwen 2.5", 32, "32B"), "qwen72b": ("Qwen 2.5", 72, "72B"),
       "llama1b": ("Llama 3", 1, "1B"), "llama3b": ("Llama 3", 3, "3B"), "llama8bi": ("Llama 3", 8, "8B"), "llama70b": ("Llama 3", 70, "70B"),
       "gemma4b": ("Gemma 3", 4, "4B"), "gemma12b": ("Gemma 3", 12, "12B"), "gemma27b": ("Gemma 3", 27, "27B"), "phi4": ("Phi-4", 14, "14B"),
       "haiku55": ("Claude", 1, "Haiku 5.5"), "sonnet55": ("Claude", 2, "Sonnet 5.5"), "opus55": ("Claude", 3, "Opus 5.5"), "fable52": ("Claude", 4, "Fable 5.2"),
       "gptluna": ("OpenAI", 1, "GPT-5.6 Luna"), "codex": ("OpenAI", 2, "GPT-5.6 Sol"), "gptastra": ("OpenAI", 3, "GPT-6 Astra")}
SIXTH = {"hightemp", "plain_b"}
ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def run(task, poolset):
    A_, D_ = {}, {}
    for tag in TAGS:
        fa, fd = HERE / f"select_scores_{task}__{tag}.csv", HERE / f"dense_scores_{task}__{tag}.csv"
        if not (fa.exists() and fd.exists()): continue
        d = {r["id"]: float(r["dense_prob"]) for r in csv.DictReader(open(fd))}
        for r in csv.DictReader(open(fa)):
            if r["id"] in d and r["id"] not in A_: A_[r["id"]] = r; D_[r["id"]] = d[r["id"]]
    rows = list(A_.values())
    if not rows: return {}
    A = np.array([float(r["bank_score"]) for r in rows]); D = np.array([D_[r["id"]] for r in rows])
    if task in T2.REG and T2.get(task).get("flip"): D = 1 - D
    fam = np.array([r["family"] for r in rows]); pid = np.array([r["pool_id"] for r in rows]); cond = np.array([r["condition"] for r in rows]); real = fam == "real"
    a = VP.ecdf_z(A[real], A); zd = VP.ecdf_z(D[real], D); b = np.cov(a[real], zd[real])[0, 1] / a[real].var(); r1 = zd - b * a; tau = (r1 - r1[real].mean()) / r1[real].std()
    keep = {p["pool_id"] for p in G.load_pools(poolset)[:50]}
    uf = T2.get(task).get("unit") if task in T2.REG else None
    out = {}
    for f in sorted(set(fam) - {"real"}):
        if f not in FAM: continue
        m = (fam == f) & np.isin(pid, list(keep))
        P = [np.flatnonzero(m & (pid == u)) for u in np.unique(pid[m])]; P = [q for q in P if len(q) >= 4]
        if len(P) < 20: continue
        U = np.array([uf(pid[q[0]]) if uf else pid[q[0]] for q in P]); uu = np.unique(U)
        def stat(Ps, score=A):
            pt = np.array([tau[q][score[q] == score[q].max()].mean() - tau[q].mean() for q in Ps]); pa = np.array([a[q][score[q] == score[q].max()].mean() - a[q].mean() for q in Ps])
            return pt, pa
        pt, pa = stat(P); P5 = [q[~np.isin(cond[q], list(SIXTH))] for q in P]; P5 = [q for q in P5 if len(q) >= 3]; pt5, _ = stat(P5)
        pct = np.array([(zd[q] < zd[q][np.argmax(A[q])]).mean() + .5 * (zd[q] == zd[q][np.argmax(A[q])]).mean() for q in P])
        aw = np.concatenate([a[q] - a[q].mean() for q in P]); zw = np.concatenate([zd[q] - zd[q].mean() for q in P]); g = np.concatenate(P)
        bs = []
        for _ in range(1000):
            s = np.concatenate([np.flatnonzero(U == u) for u in rng.choice(uu, len(uu))]); bs.append((pt[s].mean(), pa[s].mean()))
        bs = np.array(bs)
        out[f] = dict(n_pools=len(P), n_units=int(len(uu)), size=float(np.median([len(q) for q in P])), tau_pick=[float(pt.mean())] + ci(bs[:, 0]), a_pick=[float(pa.mean())] + ci(bs[:, 1]),
                      tau_pick5=float(pt5.mean()), level_a=float(a[g].mean()), level_tau=float(tau[g].mean()), level_dense=float(zd[g].mean()), sd_a_within=float(aw.std()),
                      r_within=float(np.corrcoef(aw, zw)[0, 1]) if aw.std() > 0 and zw.std() > 0 else float("nan"), pct=float(pct.mean()))
    return out


res = {t: run(t, ps) for t, ps in TASKS.items()}
json.dump(dict(families={f: dict(line=v[0], position=v[1], label=v[2]) for f, v in FAM.items()}, tasks=res), open(RES / OUT_NAME, "w"), indent=1)
have = defaultdict(list)
for t, r in res.items():
    for f in r: have[f].append(t)
print(f"tasks with scores: {sum(bool(r) for r in res.values())} of {len(res)}; generators with scores: {len(have)}\n")
print("%-9s %-13s %5s  %-22s %6s %6s  %-14s %6s %5s %7s" % ("line", "model", "tasks", "tacit value of the pick", "gain", "rate", "level (a, tacit)", "r", "pct", "5 cond."))
for line in ("Qwen 2.5", "Llama 3", "Gemma 3", "Phi-4", "Claude", "OpenAI"):
    for f in sorted((f for f in have if FAM[f][0] == line), key=lambda f: FAM[f][1]):
        E = [res[t][f] for t in have[f]]; m = lambda k: float(np.mean([e[k] if not isinstance(e[k], list) else e[k][0] for e in E]))
        neg = sum(e["tau_pick"][0] < 0 for e in E); sig = sum(e["tau_pick"][2] < 0 for e in E)
        print("%-9s %-13s %5d  %+.2f (%d neg, %d sig)%s %6.2f %+6.2f  %+.2f, %+.2f   %+6.2f %5.2f %+7.2f" % (line, FAM[f][2], len(E), m("tau_pick"), neg, sig, " " * (3 - len(str(neg)) - len(str(sig)) + 2),
              m("a_pick"), m("tau_pick") / m("a_pick") if m("a_pick") else float("nan"), m("level_a"), m("level_tau"), m("r_within"), m("pct"), m("tau_pick5")))
    print()
