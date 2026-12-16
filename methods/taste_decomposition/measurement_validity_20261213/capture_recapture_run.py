#!/usr/bin/env python3
"""Capture-recapture sensitivity of the Paper 3 missing-value bound (app:part-bound).

Reads ONLY stored artifacts under methods/taste_decomposition/closure and
methods/taste_decomposition/results.  CPU only, no model call, no network.  Writes
  capture_recapture_records.csv     one row per proposal x partition (the proposal record)
  capture_recapture_results.json    every table of the report
next to this script.  Nothing outside this directory is written.

Proposal records.  Each mining round's fleet file lists every proposed criterion with its
proposer and model family.  The matched-concept id (the dedup key) exists WITHIN a round
only; it is rebuilt here member by member and checked against the stored species table:
  tau     single linkage at cosine .79 on the cached bge-large vectors
          (closure/robust_mm/emb_cache.npz, read only; no embedding is computed)
  strict  union of the cross-proposer pairs that both blind judges called SAME
          (closure/<dir>/<tag>_bmerge*_key.json + the two judge verdict files)
  stored  story upvotes and N&C keep the member lists in the species file itself
A partition is used member-level only if it reproduces the stored (S_obs, f1, f2) and the
stored per-concept (n_members, n_proposers) multiset.  Otherwise the stored species table is
used (proposer lists where present, counts only where not).
"""
from __future__ import annotations

import csv
import glob
import hashlib
import itertools
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import capture_recapture_lib as L  # noqa: E402

TD = os.path.dirname(HERE)
CL = os.path.join(TD, "closure")
RES = os.path.join(TD, "results")
TAU = 0.79
K_A = 15
BOILER = re.compile(r"^(composite:\s*|score\s+0-10\s*(on|for|how)?\s*|score\s+the\s+)", re.I)


def J(p):
    with open(p) as fh:
        return json.load(fh)


def fam_norm(f, proposer=""):
    f = (f or "").lower()
    if f in ("openai", "codex_luna", "codex") or proposer.startswith("codex"):
        return "codex"
    if f == "claude" or proposer.startswith("claude"):
        return "claude"
    if f == "glm" or proposer.startswith("glm"):
        return "glm"
    return f or "unknown"


# ----------------------------------------------------------------------------- registry
# rec = the species artifact behind the paper's mu-hat (tab:whisker-coverage, or the
#       "Four further campaigns" paragraph); paper_mu = the value printed in main.tex.
# G_master = "+mined" minus VA in tab:master-results (the whisker the figures draw);
# G_c = campaign-frame gain (tab:whisker-coverage right-hand columns / the paragraph).
# gap_master = max(T, VAT) minus the better of VA and +mined, tab:master-results.
R = lambda a, b: list(range(a, b + 1))  # noqa: E731
CAMPAIGNS = [
    dict(key="press_verdict", task="Editorial pickup (press)", dir="press_verdict", cell="press_verdict",
         rounds=R(1, 2), rec="press_verdict_r2_species.json", paper_mu=.589, paper_whisker=.130,
         G_master=.091, G_c=.022, full=.774, art=.749),
    dict(key="peer_revealed", task="Citation percentile", dir="peer_revealed", cell="peer_revealed",
         rounds=R(1, 6), rec="peer_revealed_r6_species.json", paper_mu=.456, paper_whisker=.058,
         G_master=.069, G_c=.048, full=.888, art=.724),
    dict(key="mathse_vote", task="Math.SE answer votes", dir="mathse_vote", cell="mathse_vote",
         rounds=[1, 3], rec="mathse_vote_r3_species.json", paper_mu=.283, paper_whisker=.011,
         G_master=.029, G_c=.016, full=.688, art=.640),
    dict(key="jokes_community", task="Joke upvotes (r/Jokes)", dir="jokes_community", cell="jokes_community",
         rounds=[1, 2, 4, 5, 6], rec="jokes_community_r6_species.json", paper_mu=.400, paper_whisker=.022,
         G_master=.032, G_c=.028, full=.760, art=.721),
    dict(key="bbc_mostread", task="BBC most-read", dir="bbc_mostread", cell="bbc_mostread",
         rounds=R(1, 6), rec="bbc_mostread_r6_species.json", paper_mu=.608, paper_whisker=.065,
         G_master=.041, G_c=.041, full=.823, art=.778),
    dict(key="peer_curation", task="Spotlight/oral pick", dir="peer_curation_ext", cell="peer_curation",
         rounds=R(1, 5), rec="peer_curation_r5_species_strictA.json", paper_mu=.589, paper_whisker=.086,
         G_master=.060, G_c=-.003, full=.639, art=.589),
    dict(key="hashtagwars", task="#HashtagWars staff picks", dir="maps_hw_si", cell="hashtagwars_verdict",
         rounds=R(1, 4), rec="hashtagwars_verdict_r4_species_strictA.json", paper_mu=.367, paper_whisker=.101,
         G_master=.174, G_c=.029, full=.732, art=.703),
    dict(key="aops_curation", task="AoPS editorial approach", dir="aops_curation", cell="aops_curation",
         rounds=[1], rec="aops_curation_r1_species_strictA.json", paper_mu=.492, paper_whisker=.001,
         G_master=.001, G_c=.001, full=.785, art=.772),
    dict(key="cw_community", task="Story upvotes (WritingPrompts)", dir="cw_community", cell=None, kind="cw",
         rounds=R(1, 6), rec="round6_species.json", paper_mu=.367, paper_whisker=.009,
         G_master=.015, G_c=.015, full=.792, art=.665),
    dict(key="nc_responded", task="N&C: received a response", dir="nc_responded", cell=None, kind="nc",
         rounds=R(1, 4), rec="round4_species_a.json", paper_mu=.450, paper_whisker=.013,
         G_master=.016, G_c=.016, full=.832, art=.791),
    # campaigns whose bound is quoted in text only ("Four further campaigns", campaign frame)
    dict(key="rr_community", task="RoyalRoad follower count", dir="rr_community", cell="rr_community",
         rounds=R(1, 2), rec="rr_community_r2_species.PREMERGE.json", paper_mu=.356, paper_whisker=.0017,
         G_master=None, G_c=.0030, full=.699, art=.632, gap_c=.7271 - .5999, frame="MONITOR"),
    dict(key="so_accepted", task="Stack Overflow accepted answer", dir="unified_bounty", cell="so_accepted",
         rounds=R(1, 3), rec="so_accepted_r3_species.json", paper_mu=.685, paper_whisker=.0078,
         G_master=None, G_c=.0036, full=.764, art=.733, gap_c=.7433 - .7049, frame="TEST"),
    dict(key="so_bounty", task="Stack Overflow bounty award", dir="unified_bounty", cell="so_bounty",
         rounds=R(1, 4), rec="so_bounty_r4_species.json", paper_mu=.511, paper_whisker=.0248,
         G_master=None, G_c=.0237, full=.811, art=.787, gap_c=.8044 - .7571, frame="TEST"),
    dict(key="mathse_bounty", task="Math.SE bounty award", dir="unified_bounty", cell="mathse_bounty",
         rounds=R(1, 5), rec="mathse_bounty_r5_species.json", paper_mu=.663, paper_whisker=.0730,
         G_master=None, G_c=.0371, full=.738, art=.714, gap_c=.7325 - .6845, frame="TEST"),
    # mined column in the master table, whisker quoted only in tab:metric-discovery (+.001)
    dict(key="mathse_accepted", task="Math.SE accepted answer", dir="mathse_accepted", cell="mathse_accepted",
         rounds=R(1, 2), rec="mathse_accepted_r2_species.json", paper_mu=.325, paper_whisker=.001,
         G_master=None, G_c=.0019, full=.644, art=.632, frame="MONITOR"),
    # records exist, no bound in the paper
    dict(key="nc_outcome", task="N&C: rule change made", dir="maps_batch1", cell="nc_outcome",
         rounds=R(1, 2), rec="nc_outcome_r2_species.json", paper_mu=None, paper_whisker=0.0,
         G_master=.004, G_c=None, full=.636, art=.616),
    dict(key="style_inv", task="Style Invitational tiers", dir="maps_hw_si", cell="style_inv_toptier",
         rounds=R(1, 2), rec="style_inv_toptier_r2_species.json", paper_mu=None, paper_whisker=None,
         G_master=None, G_c=None, full=None, art=None),
]
BY = {c["key"]: c for c in CAMPAIGNS}

# ----------------------------------------------------------------------------- embeddings
_EMB = None


def emb():
    global _EMB
    if _EMB is None:
        z = np.load(os.path.join(CL, "robust_mm", "emb_cache.npz"), allow_pickle=True)
        _EMB = {k: i for i, k in enumerate(z["keys"].tolist())}, z["vecs"]
    return _EMB


def _key(t):
    return hashlib.sha256(t.encode()).hexdigest()


def crit_text(name, definition=""):
    d = BOILER.sub("", (definition or "")).strip()
    return f"{name}. {d}" if d else str(name)


def single_linkage(S, tau):
    n = S.shape[0]
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(n):
        for j in range(i + 1, n):
            if S[i, j] >= tau:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj
    lab = [find(i) for i in range(n)]
    remap = {}
    return [remap.setdefault(x, len(remap)) for x in lab]


def tau_candidates(props):
    idx, vecs = emb()
    out = []
    for nm, fn in (("crit_text", lambda p: crit_text(p["name"], p.get("instruction", p.get("description", "")))),
                   ("raw", lambda p: f"{p['name']}. {p.get('instruction', p.get('description', ''))}")):
        keys = [_key(fn(p)) for p in props]
        if not all(k in idx for k in keys):
            continue
        V = vecs[[idx[k] for k in keys]]
        out.append((f"tau[{nm}]", single_linkage(V @ V.T, TAU)))
    return out


def strict_candidates(d, tag, props):
    out = []
    for keyf in sorted(glob.glob(os.path.join(CL, d, f"{tag}_bmerge*_key.json"))):
        stem = keyf[:-len("_key.json")]
        if stem.endswith("bmergeB"):
            continue
        key = J(keyf)
        items = [it for it in key.get("items", []) if it.get("track", "A") == "A"]
        if not items or "_i" not in items[0]:
            continue
        if not all(it["_i"] < len(props) and it["_j"] < len(props)
                   and props[it["_i"]]["name"] == it["X_name"] and props[it["_j"]]["name"] == it["Y_name"]
                   for it in items):
            continue
        judges = sorted(f for f in glob.glob(stem + "_judge*.json"))
        for combo in itertools.combinations(judges, 2):
            maps = []
            try:
                for jf in combo:
                    maps.append({v["pair_id"]: str(v["verdict"]).upper() for v in J(jf)["verdicts"]})
            except Exception:
                continue
            par = list(range(len(props)))

            def find(x):
                while par[x] != x:
                    par[x] = par[par[x]]
                    x = par[x]
                return x

            for it in items:
                if all(m.get(it["pair_id"]) == "SAME" for m in maps):
                    a, b = find(it["_i"]), find(it["_j"])
                    if a != b:
                        par[a] = b
            lab = [find(i) for i in range(len(props))]
            remap = {}
            lab = [remap.setdefault(x, len(remap)) for x in lab]
            jn = "+".join(os.path.basename(c)[len(os.path.basename(stem)) + 1:-5] for c in combo)
            out.append((f"strict[{os.path.basename(stem).split('_')[-1]}:{jn}]", lab))
    return out


# ----------------------------------------------------------------------------- partitions
def species_from_labels(props, lab):
    sp = defaultdict(Counter)
    for p, l in zip(props, lab):
        sp[l][p["proposer"]] += 1
    return [dict(per=dict(c), n=sum(c.values()), y=len(c)) for _, c in sorted(sp.items())]


def signature(species):
    return sorted((s["n"], s["y"]) for s in species)


def load_props(c, k):
    d, cell = c["dir"], c["cell"]
    for f in (f"{cell}_r{k}_proposals_fleet.json", f"{cell}_r{k}_proposals.json"):
        p = os.path.join(CL, d, f)
        if os.path.exists(p):
            raw = [x for x in J(p)["proposals"] if x.get("track") == "A"]
            props = []
            for i, x in enumerate(raw):
                x = dict(x)
                x["family"] = fam_norm(x.get("family"), x.get("proposer", ""))
                x.setdefault("pid", f"A:{x['proposer']}#{i:03d}")
                props.append(x)
            return props, f
    return None, None


def build_round(c, k):
    """Return list of partitions for campaign c, round k."""
    parts = []
    d = c["dir"]
    if c.get("kind") == "cw":
        f = os.path.join(CL, d, f"round{k}_species.json")
        if not os.path.exists(f) or "A" not in J(f):
            return parts
        members, species = [], []
        for sid, (nm, pids) in enumerate(J(f)["A"].items()):
            per = Counter()
            for pid in pids:
                prop = pid.split("|")[1].split("#")[0]
                per[prop] += 1
                members.append(dict(pid=pid, proposer=prop, family=fam_norm("", prop), name="", species=sid))
            species.append(dict(per=dict(per), n=sum(per.values()), y=len(per), name=nm))
        parts.append(dict(artifact=f"round{k}_species.json", rule="stored (two-judge merge, cw)", level="member",
                          members=members, species=species, verified=True))
        return parts
    if c.get("kind") == "nc":
        f = os.path.join(CL, d, f"round{k}_species_a.json")
        if not os.path.exists(f):
            return parts
        members, species = [], []
        for sid, s in enumerate(J(f)["species"]):
            per = Counter()
            for pid in s["members"]:
                prop = pid.split(":")[1].split("#")[0]
                per[prop] += 1
                members.append(dict(pid=pid, proposer=prop, family=fam_norm("", prop), name="", species=sid))
            species.append(dict(per=dict(per), n=sum(per.values()), y=len(per), name=s.get("name", "")))
        parts.append(dict(artifact=f"round{k}_species_a.json", rule="stored (two-judge merge, nc)", level="member",
                          members=members, species=species, verified=True))
        return parts

    tag = f"{c['cell']}_r{k}"
    props, pf = load_props(c, k)
    cands = []
    if props:
        cands = tau_candidates(props) + strict_candidates(d, tag, props)
    fam_of = {p["proposer"]: p["family"] for p in (props or [])}
    for f in sorted(glob.glob(os.path.join(CL, d, f"{tag}_species*.json"))):
        base = os.path.basename(f)
        if "strictB" in base or "SINGLEJUDGE" in base or "STRICT_TWOJUDGE" in base:
            continue
        sp = J(f)
        A = sp.get("tracks", {}).get("A") if isinstance(sp.get("tracks"), dict) else None
        if not A or "good_turing" not in A or "species_table" not in A:
            continue
        table = A["species_table"]
        target = sorted((r["n_members"], r["n_proposers"]) for r in table)
        hit = None
        for nm, lab in cands:
            s = species_from_labels(props, lab)
            if signature(s) == target:
                hit = (nm, lab, s)
                break
        gt = A["good_turing"]
        if hit:
            nm, lab, s = hit
            members = [dict(pid=p["pid"], proposer=p["proposer"], family=p["family"], name=p["name"], species=l)
                       for p, l in zip(props, lab)]
            parts.append(dict(artifact=base, rule=nm, level="member", members=members, species=s, verified=True,
                              stored_gt=dict(N=gt.get("N_proposals"), S=gt.get("S_obs"), f1=gt.get("f1"),
                                             f2=gt.get("f2"), mu=gt.get("good_turing_missing_mass"))))
        elif table and "proposers" in table[0]:
            species, n_approx = [], 0
            for r in table:
                per = {p: 1 for p in r["proposers"]}
                extra = r["n_members"] - len(per)
                if extra > 0:
                    per[r["proposers"][0]] += extra
                    n_approx += 1
                species.append(dict(per=per, n=r["n_members"], y=r["n_proposers"], name=r.get("rep_name", "")))
            for r in table:
                for p in r["proposers"]:
                    fam_of.setdefault(p, fam_norm("", p))
            parts.append(dict(artifact=base, rule="stored species table (proposer lists)", level="table",
                              members=None, species=species, verified=False, n_species_member_split_assumed=n_approx,
                              stored_gt=dict(N=gt.get("N_proposals"), S=gt.get("S_obs"), f1=gt.get("f1"),
                                             f2=gt.get("f2"), mu=gt.get("good_turing_missing_mass"))))
        else:
            species = [dict(per=None, n=r["n_members"], y=r["n_proposers"], name=r.get("rep_name", ""))
                       for r in table]
            parts.append(dict(artifact=base, rule="stored species table (counts only)", level="counts",
                              members=None, species=species, verified=False, P=gt.get("P"),
                              stored_gt=dict(N=gt.get("N_proposals"), S=gt.get("S_obs"), f1=gt.get("f1"),
                                             f2=gt.get("f2"), mu=gt.get("good_turing_missing_mass"))))
    for p in parts:
        p["fam_of"] = fam_of
        p["proposals_file"] = pf
    return parts


# ----------------------------------------------------------------------------- estimators
def proposers_of(part):
    if part["species"] and part["species"][0]["per"] is not None:
        return sorted({p for s in part["species"] for p in s["per"]})
    return None


def fam_of(part, p):
    return part.get("fam_of", {}).get(p) or fam_norm("", p)


def estimators(counts, ys, T):
    out = {}
    out["good_turing"] = L.good_turing(counts)
    out["chao_jost"] = L.chao_jost_coverage(counts)
    out["chao1"] = L.chao1(counts)
    cl = L.chao_lee(counts)
    out["cl_homog"] = cl["homog"]
    out["ace"] = cl["ace"]
    out["chao_lee_cl3"] = cl["cl3"]
    if T and T >= 2:
        out["inc_coverage"] = L.incidence_turing(ys, T)
        out["chao2"] = L.chao2(ys, T)
        out["jack1"] = L.jackknife1(ys, T)
        out["jack2"] = L.jackknife2(ys, T)
        out["ice"] = L.ice(ys, T)
    return out


EST_ORDER = ["good_turing", "chao_jost", "chao1", "cl_homog", "ace", "chao_lee_cl3",
             "inc_coverage", "chao2", "jack1", "jack2", "ice"]


def sub_counts(part, keep):
    counts, ys = [], []
    for s in part["species"]:
        n = sum(v for p, v in s["per"].items() if p in keep)
        if n > 0:
            counts.append(n)
            ys.append(sum(1 for p in s["per"] if p in keep))
    return counts, ys


def scored_mass(part, k=K_A):
    sp = sorted(part["species"], key=lambda s: (-s["y"], -s["n"]))
    N = sum(s["n"] for s in sp)
    top = sp[:k]
    return dict(k=k, n_concepts=len(sp), mass_scored=sum(s["n"] for s in top) / N,
                min_proposers_in_scored_set=min(s["y"] for s in top) if top else None,
                n_singletons_in_scored_set=sum(1 for s in top if s["n"] == 1))


def analyse(part):
    counts = [s["n"] for s in part["species"]]
    ys = [s["y"] for s in part["species"]]
    props = proposers_of(part)
    T = len(props) if props else part.get("P")
    f = L.freq(counts); q = L.freq(ys)
    res = dict(N=sum(counts), S=len(counts), f1=f.get(1, 0), f2=f.get(2, 0), f3plus=sum(v for k, v in f.items() if k >= 3),
               max_n=max(counts), U=sum(ys), Q1=q.get(1, 0), Q2=q.get(2, 0), T=T,
               estimators=estimators(counts, ys, T), scored=scored_mass(part))
    if props:
        fams = sorted({fam_of(part, p) for p in props})
        res["proposers"] = props
        res["families"] = {fm: [p for p in props if fam_of(part, p) == fm] for fm in fams}
        # leave-one-proposer-out range of every mu-equivalent
        lopo = defaultdict(list)
        for drop in props:
            keep = set(props) - {drop}
            c2, y2 = sub_counts(part, keep)
            e2 = estimators(c2, y2, len(keep))
            for nm, v in e2.items():
                if v.get("mu") is not None:
                    lopo[nm].append(v["mu"])
        res["lopo_mu_range"] = {nm: [min(v), max(v)] for nm, v in lopo.items() if v}
        # ---- leave one family out
        lofo = {}
        if len(fams) >= 2:
            for F in fams:
                inF = set(res["families"][F]); rest = set(props) - inF
                c2, y2 = sub_counts(part, rest)
                gt = L.good_turing(c2)
                S_F = new_F = N_F = newp_F = 0
                for s in part["species"]:
                    nF = sum(v for p, v in s["per"].items() if p in inF)
                    nR = sum(v for p, v in s["per"].items() if p in rest)
                    if nF:
                        S_F += 1; N_F += nF
                        if nR == 0:
                            new_F += 1; newp_F += nF
                lofo[F] = dict(n_proposers_left_out=len(inF), n_proposers_rest=len(rest),
                               rest=dict(N=sum(c2), S=len(c2), f1=sum(1 for x in c2 if x == 1),
                                         mu=gt["mu"], mu_ci=gt["ci"],
                                         chao_jost=L.chao_jost_coverage(c2)["mu"],
                                         chao1_count_share=L.chao1(c2)["mu"]),
                               left_out=dict(n_concepts=S_F, n_concepts_not_found_by_rest=new_F,
                                             share_concepts_not_found=new_F / S_F,
                                             share_concepts_ci=L.wilson(new_F, S_F),
                                             n_proposals=N_F, n_proposals_in_new_concepts=newp_F,
                                             share_proposals_new=newp_F / N_F,
                                             share_proposals_ci=L.wilson(newp_F, N_F)),
                               observed_minus_predicted=newp_F / N_F - gt["mu"])
        res["lofo"] = lofo
        # ---- leave one PROPOSER out, same statistic (within-family baseline for the LOFO check)
        lopo_new = []
        for drop in props:
            rest = set(props) - {drop}
            c2, _ = sub_counts(part, rest)
            mu_rest = L.good_turing(c2)["mu"]
            Np = sum(s["per"].get(drop, 0) for s in part["species"])
            newp = sum(s["per"].get(drop, 0) for s in part["species"] if len(s["per"]) == 1 and drop in s["per"])
            samef = set(res["families"][fam_of(part, drop)]) - {drop}
            otherf = rest - samef
            miss_same = sum(s["per"].get(drop, 0) for s in part["species"]
                            if drop in s["per"] and not (set(s["per"]) & samef)) / Np if samef else None
            miss_other = sum(s["per"].get(drop, 0) for s in part["species"]
                             if drop in s["per"] and not (set(s["per"]) & otherf)) / Np if otherf else None
            lopo_new.append(dict(proposer=drop, family=fam_of(part, drop), predicted_mu_rest=mu_rest,
                                 observed_share_new=newp / Np,
                                 share_not_named_by_same_family_others=miss_same,
                                 share_not_named_by_other_families=miss_other))
        res["lopo_recapture"] = lopo_new
        # ---- families as occasions
        ysf = [len({fam_of(part, p) for p in s["per"]}) for s in part["species"]]
        Tf = len(fams)
        fc = dict(T=Tf, Q1=sum(1 for y in ysf if y == 1), Q2=sum(1 for y in ysf if y == 2),
                  Q3=sum(1 for y in ysf if y >= 3), U=sum(ysf),
                  share_concepts_named_by_2plus_families=sum(1 for y in ysf if y >= 2) / len(ysf))
        if Tf >= 2:
            fc["inc_coverage"] = L.incidence_turing(ysf, Tf)
            fc["chao2"] = L.chao2(ysf, Tf)
            fc["jack1"] = L.jackknife1(ysf, Tf)
            fc["ice"] = L.ice(ysf, Tf)
            if Tf == 2:
                a, b = fams
                n1 = sum(1 for s in part["species"] if any(fam_of(part, p) == a for p in s["per"]))
                n2 = sum(1 for s in part["species"] if any(fam_of(part, p) == b for p in s["per"]))
                fc["chapman"] = L.chapman(n1, n2, fc["Q2"])
            # single-family mass: share of proposals in concepts that no second family named
            fc["mass_in_single_family_concepts"] = sum(s["n"] for s, y in zip(part["species"], ysf) if y == 1) / sum(counts)
        res["family_occasions"] = fc
        # ---- pairwise overlap, within vs across family
        w, x = [], []
        sets = {p: {i for i, s in enumerate(part["species"]) if p in s["per"]} for p in props}
        for p, qq in itertools.combinations(props, 2):
            m = len(sets[p] & sets[qq])
            rec = dict(m=m, n1=len(sets[p]), n2=len(sets[qq]),
                       chapman_N=(len(sets[p]) + 1) * (len(sets[qq]) + 1) / (m + 1) - 1)
            (w if fam_of(part, p) == fam_of(part, qq) else x).append(rec)

        def summ(v):
            if not v:
                return None
            return dict(n_pairs=len(v), mean_shared=float(np.mean([r["m"] for r in v])),
                        mean_share_of_a_proposers_concepts=float(np.mean([r["m"] / min(r["n1"], r["n2"]) for r in v])),
                        median_chapman_N=float(np.median([r["chapman_N"] for r in v])))
        res["pairwise"] = dict(within_family=summ(w), across_family=summ(x))
        if w and x:
            mw = np.mean([r["m"] for r in w]); mx = np.mean([r["m"] for r in x])
            res["pairwise"]["ratio_within_over_across"] = float(mw / mx) if mx > 0 else None
            # permutation p-value on the family labels of proposers (one-sided: within > across)
            rng = np.random.default_rng(0)
            labels = [fam_of(part, p) for p in props]
            obs = mw - mx
            ge = 0; nperm = 2000
            M = {(p, qq): len(sets[p] & sets[qq]) for p, qq in itertools.combinations(props, 2)}
            for _ in range(nperm):
                perm = dict(zip(props, rng.permutation(labels)))
                ww = [m for (p, qq), m in M.items() if perm[p] == perm[qq]]
                xx = [m for (p, qq), m in M.items() if perm[p] != perm[qq]]
                if ww and xx and np.mean(ww) - np.mean(xx) >= obs - 1e-12:
                    ge += 1
            res["pairwise"]["perm_p_one_sided"] = (ge + 1) / (nperm + 1)
    return res


# ----------------------------------------------------------------------------- per-round AUC
def va_series():
    """campaign key -> dict(frame, VA0, rounds {k: VA}) in the campaign's own frame."""
    out = {}
    bt = J(os.path.join(RES, "u13_backtest_extended.json"))
    m = {"BBC most-read": "bbc_mostread", "r/Jokes upvotes": "jokes_community", "Spotlight/oral pick": "peer_curation",
         "Citation percentile": "peer_revealed", "#HashtagWars picks": "hashtagwars", "Story upvotes (WP)": "cw_community",
         "N&C responded": "nc_responded"}
    for lab, v in bt["campaigns"].items():
        out[m[lab]] = dict(frame=v["frame"], VA0=v["VA0"], rounds={int(k): r["VA"] for k, r in v["rounds"].items()},
                           stored_mu={int(k): r["mu"] for k, r in v["rounds"].items()}, source="results/u13_backtest_extended.json",
                           in_paper_backtest=True)
    extra = [("press_verdict", "press_verdict", "press_verdict", R(1, 2), "VA_nl_HONEST"),
             ("mathse_vote", "mathse_vote", "mathse_vote", R(1, 3), "VA_nl_HONEST"),
             ("mathse_accepted", "mathse_accepted", "mathse_accepted", R(1, 2), "VA_nl_MONITOR"),
             ("rr_community", "rr_community", "rr_community", R(1, 2), "VA_nl_MONITOR"),
             ("so_accepted", "unified_bounty", "so_accepted", R(1, 3), "VA_nl_TEST"),
             ("so_bounty", "unified_bounty", "so_bounty", R(1, 4), "VA_nl_TEST"),
             ("mathse_bounty", "unified_bounty", "mathse_bounty", R(1, 5), "VA_nl_TEST")]
    for key, d, cell, rs, fld in extra:
        rounds, va0 = {}, None
        for k in rs:
            r = J(os.path.join(CL, d, f"{cell}_r{k}_results.json"))["track_A"]
            if k == rs[0]:
                va0 = r["state_entering_round"][fld]
            rounds[k] = r[f"state_after_round_{k}"][fld]
        out[key] = dict(frame=fld, VA0=va0, rounds=rounds, source=f"closure/{d}/{cell}_r*_results.json",
                        in_paper_backtest=False)
    return out


def main():
    results = dict(meta=dict(
        script=os.path.relpath(__file__, TD),
        inputs=["closure/<campaign>/*_proposals_fleet.json | *_proposals.json", "closure/<campaign>/*_species*.json",
                "closure/<campaign>/*_bmerge*_key.json + judge verdicts", "closure/robust_mm/emb_cache.npz (read only)",
                "results/u13_backtest_extended.json", "results/u13_extension_harvest.json",
                "results/u13_uncertainty_split_campaign.json", "closure/<campaign>/*_results.json",
                "main.tex tab:master-results, tab:whisker-coverage (values transcribed in CAMPAIGNS)"],
        conversions=dict(mass="mu = estimated probability that the next proposal names an unseen concept",
                         count="mu = f0/(S+f0), unseen share of concepts; bound = G*f0/S"),
        excluded="New Yorker caption campaigns (cap_crowd, cap_finalist; retired), nc_agree (not a master-table task), "
                 "peer_verdict / ICLR (exploratory single-proposer pilot), code_v3 (decomposition round only)"))

    # ---------------- build partitions
    allparts = {}
    rows = []
    for c in CAMPAIGNS:
        for k in c["rounds"]:
            parts = build_round(c, k)
            for p in parts:
                allparts[(c["key"], k, p["artifact"])] = p
                if p["members"]:
                    for mbr in p["members"]:
                        rows.append(dict(campaign=c["key"], task=c["task"], round=k, partition_artifact=p["artifact"],
                                         partition_rule=p["rule"], proposer=mbr["proposer"], family=mbr["family"],
                                         pid=mbr["pid"], name=mbr["name"],
                                         concept_id=f"{c['key']}|r{k}|{p['artifact']}|{mbr['species']:03d}"))
    with open(os.path.join(HERE, "capture_recapture_records.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    # ---------------- analyse every partition
    ana = {}
    for kk, p in allparts.items():
        a = analyse(p)
        a.update(artifact=p["artifact"], rule=p["rule"], level=p["level"], verified=p["verified"],
                 stored_gt=p.get("stored_gt"), n_species_member_split_assumed=p.get("n_species_member_split_assumed"))
        ana[kk] = a

    # ---------------- Table 1: inventory (record partition, final round) + all rounds
    t1, t2, t3, inv_all = [], [], [], []
    for c in CAMPAIGNS:
        key = c["key"]
        for k in c["rounds"]:
            for (ck, kk, art), a in ana.items():
                if ck == key and kk == k:
                    inv_all.append(dict(campaign=key, round=k, artifact=art, rule=a["rule"], level=a["level"],
                                        N=a["N"], S=a["S"], f1=a["f1"], f2=a["f2"], T=a["T"],
                                        n_families=len(a.get("families", {})) or None,
                                        mu_gt=a["estimators"]["good_turing"]["mu"],
                                        stored_mu=(a.get("stored_gt") or {}).get("mu")))
        kf = c["rounds"][-1]
        a = ana.get((key, kf, c["rec"]))
        if a is None:
            t1.append(dict(campaign=key, task=c["task"], status="record artifact not parsed", artifact=c["rec"]))
            continue
        fams = a.get("families") or {}
        n_rounds_with_records = len({kk for (ck, kk, art) in ana if ck == key})
        t1.append(dict(campaign=key, task=c["task"], rounds_with_records=n_rounds_with_records,
                       proposals_all_rounds=sum(max(x["N"] for (ck, kk, art), x in ana.items() if ck == key and kk == k2)
                                                for k2 in {kk for (ck, kk, art) in ana if ck == key}),
                       final_round=kf, artifact=c["rec"], rule=a["rule"], level=a["level"],
                       N=a["N"], S=a["S"], f1=a["f1"], f2=a["f2"], max_n=a["max_n"], T_proposers=a["T"],
                       families={f: len(v) for f, v in fams.items()} or None,
                       n_species_member_split_assumed=a.get("n_species_member_split_assumed")))
        # ---- Table 2
        e = a["estimators"]
        mu_gt = e["good_turing"]["mu"]
        G_draw = c["G_master"] if c["G_master"] is not None else c["G_c"]
        row = dict(campaign=key, task=c["task"], artifact=c["rec"], rule=a["rule"], N=a["N"], S=a["S"], f1=a["f1"], f2=a["f2"],
                   T=a["T"], paper_mu=c["paper_mu"], mu_recomputed=mu_gt,
                   diff_mu=(mu_gt - c["paper_mu"]) if c["paper_mu"] is not None else None,
                   stored_json_mu=(a.get("stored_gt") or {}).get("mu"),
                   G_master=c["G_master"], G_c=c["G_c"], G_used_for_bound_columns=G_draw,
                   paper_whisker=c["paper_whisker"],
                   bound_recomputed=(max(0, G_draw) * L.odds(mu_gt)) if G_draw is not None else None,
                   bound_recomputed_campaign_frame=(max(0, c["G_c"]) * L.odds(mu_gt)) if c["G_c"] is not None else None,
                   gt_ci=e["good_turing"]["ci"], cv_ace=e["ace"].get("cv"), cv_cl3=e["chao_lee_cl3"].get("cv"),
                   cv_ice=(e.get("ice") or {}).get("cv"), est={})
        for nm in EST_ORDER:
            v = e.get(nm)
            if not v:
                continue
            mu = v.get("mu")
            row["est"][nm] = dict(kind=v["kind"], f0=v.get("f0"), mu=mu, odds=L.odds(mu) if mu is not None else None,
                                  bound=(max(0, G_draw) * L.odds(mu)) if (mu is not None and G_draw is not None) else None,
                                  f0_ci=v.get("f0_ci"), mu_ci=v.get("mu_ci") or v.get("ci"),
                                  lopo_mu_range=(a.get("lopo_mu_range") or {}).get(nm))
        # scored-mass variant
        ms = a["scored"]["mass_scored"]
        row["scored_set"] = dict(**a["scored"], odds_unscored=(1 - ms) / ms,
                                 bound_unscored=(max(0, G_draw) * (1 - ms) / ms) if G_draw is not None else None)
        # same estimators on the other stored partition(s) of the final round
        alt = {}
        for (ck, kk, art), a2 in ana.items():
            if ck == key and kk == kf and art != c["rec"]:
                alt[art] = dict(rule=a2["rule"], N=a2["N"], S=a2["S"], f1=a2["f1"], f2=a2["f2"],
                                mu={nm: (a2["estimators"].get(nm) or {}).get("mu") for nm in EST_ORDER})
        row["other_partitions_final_round"] = alt
        t2.append(row)
        # ---- Table 3
        if a.get("lofo") is not None:
            fo = a["family_occasions"]
            t3.append(dict(campaign=key, task=c["task"], artifact=c["rec"], mu_all=mu_gt,
                           families={f: len(v) for f, v in fams.items()},
                           lofo={F: dict(mu_rest=v["rest"]["mu"], mu_rest_ci=v["rest"]["mu_ci"], N_rest=v["rest"]["N"],
                                         bound_rest=(max(0, G_draw) * L.odds(v["rest"]["mu"])) if G_draw is not None else None,
                                         n_concepts=v["left_out"]["n_concepts"],
                                         share_concepts_not_found=v["left_out"]["share_concepts_not_found"],
                                         share_concepts_ci=v["left_out"]["share_concepts_ci"],
                                         n_proposals=v["left_out"]["n_proposals"],
                                         share_proposals_new=v["left_out"]["share_proposals_new"],
                                         share_proposals_ci=v["left_out"]["share_proposals_ci"],
                                         observed_minus_predicted=v["observed_minus_predicted"])
                                 for F, v in a["lofo"].items()},
                           lopo_recapture=dict(
                               mean_predicted=float(np.mean([x["predicted_mu_rest"] for x in a["lopo_recapture"]])),
                               mean_observed=float(np.mean([x["observed_share_new"] for x in a["lopo_recapture"]])),
                               mean_share_not_named_by_same_family=_mean([x["share_not_named_by_same_family_others"] for x in a["lopo_recapture"]]),
                               mean_share_not_named_by_other_families=_mean([x["share_not_named_by_other_families"] for x in a["lopo_recapture"]])),
                           family_occasions=dict(
                               T=fo["T"], Q1=fo["Q1"], Q2=fo["Q2"], Q3=fo.get("Q3"),
                               share_concepts_2plus_families=fo["share_concepts_named_by_2plus_families"],
                               mass_single_family=fo.get("mass_in_single_family_concepts"),
                               inc_coverage_mu=(fo.get("inc_coverage") or {}).get("mu"),
                               chao2=_pick(fo.get("chao2")), jack1=_pick(fo.get("jack1")), ice=_pick(fo.get("ice")),
                               chapman=_pick(fo.get("chapman")),
                               bound_chao2=_b(G_draw, fo.get("chao2")), bound_jack1=_b(G_draw, fo.get("jack1")),
                               bound_single_family_mass=(max(0, G_draw) * L.odds(fo.get("mass_in_single_family_concepts")))
                               if (G_draw is not None and fo.get("mass_in_single_family_concepts") is not None) else None),
                           proposer_occasions=dict(chao2_mu=e["chao2"]["mu"], jack1_mu=e["jack1"]["mu"]),
                           pairwise=a["pairwise"]))
    results["table1_inventory_record_partition"] = t1
    results["table1_all_partitions"] = inv_all
    results["table2_estimators"] = t2
    results["table3_families"] = t3

    # ---------------- Table 4: value
    va = va_series()
    bt_stored = J(os.path.join(RES, "u13_backtest_extended.json"))["rows"]
    # (a) reproduce the stored backtest from its own campaign series
    rep = []
    for key, v in va.items():
        ks = sorted(v["rounds"])
        K = ks[-1]
        for k in ks[:-1]:
            # partition used by the stored backtest at round k = the main species file of the round
            c = BY[key]
            if c.get("kind") == "cw":
                art = f"round{k}_species.json"
            elif c.get("kind") == "nc":
                art = f"round{k}_species_a.json"
            else:
                art = f"{c['cell']}_r{k}_species.json"
            a = ana.get((key, k, art))
            if a is None:
                continue
            Gk = max(0.0, v["rounds"][k] - v["VA0"])
            realized = v["rounds"][K] - v["rounds"][k]
            row = dict(campaign=key, task=c["task"], frame=v["frame"], k=k, K=K, in_paper_backtest=v["in_paper_backtest"],
                       artifact=art, G_k=Gk, realized=realized, mu_k=a["estimators"]["good_turing"]["mu"],
                       stored_mu_k=(v.get("stored_mu") or {}).get(k), bounds={}, holds={})
            for nm in EST_ORDER:
                e = a["estimators"].get(nm)
                if not e or e.get("mu") is None:
                    continue
                b = Gk * L.odds(e["mu"])
                row["bounds"][nm] = b
                row["holds"][nm] = bool(realized <= b + 1e-9)
            ms = a["scored"]["mass_scored"]
            row["bounds"]["unscored_mass"] = Gk * (1 - ms) / ms
            row["holds"]["unscored_mass"] = bool(realized <= row["bounds"]["unscored_mass"] + 1e-9)
            fo = a.get("family_occasions")
            if fo and fo.get("chao2") and fo["chao2"].get("mu") is not None:
                row["bounds"]["family_chao2"] = Gk * L.odds(fo["chao2"]["mu"])
                row["holds"]["family_chao2"] = bool(realized <= row["bounds"]["family_chao2"] + 1e-9)
            b0 = row["bounds"]["good_turing"]
            row["realized_over_bound"] = (realized / b0) if b0 > 0 else (float("inf") if realized > 0 else 0.0)
            # factor by which value per unit of mass of later concepts must exceed that of earlier ones
            rep.append(row)
    results["table4_backtest_rows"] = rep

    def tally(rows_, nm):
        v = [r["holds"][nm] for r in rows_ if nm in r["holds"]]
        return dict(n=len(v), holds=int(sum(v)), ci=L.wilson(int(sum(v)), len(v)) if v else None)
    names = EST_ORDER + ["unscored_mass", "family_chao2"]
    paper_rows = [r for r in rep if r["in_paper_backtest"]]
    extra_rows = [r for r in rep if not r["in_paper_backtest"]]
    results["table4_backtest_summary"] = dict(
        stored_file=dict(n_rows=len(bt_stored), holds_yes=sum(1 for r in bt_stored if r["holds"] == "yes"),
                         borderline=sum(1 for r in bt_stored if r["holds"] == "borderline"),
                         fails=sum(1 for r in bt_stored if r["holds"] == "no")),
        paper_campaigns={nm: tally(paper_rows, nm) for nm in names},
        paper_campaigns_Gk_positive={nm: tally([r for r in paper_rows if r["G_k"] > 0], nm) for nm in names},
        extra_campaigns={nm: tally(extra_rows, nm) for nm in names},
        all_campaigns={nm: tally(rep, nm) for nm in names},
        all_campaigns_k_ge_2={nm: tally([r for r in rep if r["k"] >= 2], nm) for nm in names},
        ratio_realized_over_gt_bound=dict(
            paper_campaigns=_ratio_summary(paper_rows), extra_campaigns=_ratio_summary(extra_rows)))
    # stored vs recomputed mu at each stored truncation
    diffs = []
    for r in bt_stored:
        pass
    # (b) break-even
    be = []
    for row in t2:
        c = BY[row["campaign"]]
        if c["full"] is None:
            continue
        gap = c["full"] - c["art"]
        mu = row["mu_recomputed"]
        out = dict(campaign=c["key"], task=c["task"], gap_master=gap, gap_campaign_frame=c.get("gap_c"),
                   G_master=c["G_master"], G_c=c["G_c"], mu=mu, frames={})
        for fr, G, g in (("master", c["G_master"], gap), ("campaign", c["G_c"], c.get("gap_c") or gap)):
            if G is None:
                continue
            Gp = max(0.0, G)
            b = Gp * L.odds(mu)
            ests = {nm: (Gp * v["odds"]) for nm, v in row["est"].items() if v.get("odds") is not None}
            ests["unscored_mass"] = Gp * row["scored_set"]["odds_unscored"]
            fam = next((x for x in t3 if x["campaign"] == c["key"]), None)
            if fam and fam["family_occasions"]["chao2"] and fam["family_occasions"]["chao2"]["mu"] is not None:
                ests["family_chao2"] = Gp * L.odds(fam["family_occasions"]["chao2"]["mu"])
            if fam and fam["family_occasions"].get("mass_single_family") is not None:
                ests["single_family_mass"] = Gp * L.odds(fam["family_occasions"]["mass_single_family"])
            worst = max(ests, key=lambda n: ests[n]) if ests else None
            out["frames"][fr] = dict(G=G, gap=g, bound_gt=b, break_even_factor=(g / b) if b > 0 else None,
                                     mu_break_even=(g / (g + Gp)) if Gp > 0 else None,
                                     bounds_by_estimator=ests,
                                     break_even_by_estimator={n: (g / v if v > 0 else None) for n, v in ests.items()},
                                     largest_bound_estimator=worst,
                                     largest_bound=ests.get(worst) if worst else None,
                                     break_even_factor_largest=(g / ests[worst]) if worst and ests[worst] > 0 else None,
                                     estimators_whose_bound_reaches_gap=sorted(n for n, v in ests.items() if v >= g))
        be.append(out)
    results["table4_break_even"] = be

    # ---------------- cross-campaign summaries (campaigns that carry a bound in the paper)
    with_bound = [c["key"] for c in CAMPAIGNS if c["paper_mu"] is not None]
    t2b = [x for x in t2 if x["campaign"] in with_bound]
    t3b = [x for x in t3 if x["campaign"] in with_bound]
    mult = {}
    for nm in EST_ORDER:
        v = [x["est"][nm]["odds"] / x["est"]["good_turing"]["odds"] for x in t2b
             if nm in x["est"] and x["est"][nm].get("odds") is not None]
        if v:
            mult[nm] = dict(n=len(v), median=float(np.median(v)), min=float(min(v)), max=float(max(v)),
                            n_larger_than_paper=int(sum(1 for z in v if z > 1 + 1e-9)))
    lofo_rows = [(x["campaign"], F, v) for x in t3b for F, v in x["lofo"].items()]
    d = [v["observed_minus_predicted"] for _, _, v in lofo_rows]
    sfm = [(x["family_occasions"]["mass_single_family"], x["mu_all"]) for x in t3b]
    fam_vs_prop = [(x["family_occasions"]["chao2"]["mu"], x["proposer_occasions"]["chao2_mu"]) for x in t3b
                   if x["family_occasions"]["chao2"] and x["family_occasions"]["chao2"]["mu"] is not None]
    ratios = [x["pairwise"].get("ratio_within_over_across") for x in t3b if x["pairwise"].get("ratio_within_over_across")]
    results["summaries"] = dict(
        campaigns_with_paper_bound=with_bound,
        reproduction=dict(max_abs_diff_mu=float(max(abs(x["diff_mu"]) for x in t2b)),
                          max_abs_diff_whisker=float(max(abs((x["bound_recomputed"] or 0) - x["paper_whisker"]) for x in t2b))),
        bound_multiplier_vs_paper_by_estimator=mult,
        cv_catchability=dict(ace=[float(np.median([x["cv_ace"] for x in t2b])), float(min(x["cv_ace"] for x in t2b)),
                                  float(max(x["cv_ace"] for x in t2b))],
                             ice=[float(np.median([x["cv_ice"] for x in t2b])), float(min(x["cv_ice"] for x in t2b)),
                                  float(max(x["cv_ice"] for x in t2b))]),
        lofo=dict(n_leave_outs=len(d), mean_observed_minus_predicted=float(np.mean(d)),
                  median_observed_minus_predicted=float(np.median(d)),
                  n_observed_above_predicted=int(sum(1 for z in d if z > 0)),
                  n_observed_above_upper_95_of_predicted=int(sum(1 for _, _, v in lofo_rows
                                                                 if v["share_proposals_new"] > v["mu_rest_ci"][1])),
                  n_predicted_below_lower_95_of_observed=int(sum(1 for _, _, v in lofo_rows
                                                                 if v["mu_rest"] < v["share_proposals_ci"][0])),
                  share_concepts_not_found_median=float(np.median([v["share_concepts_not_found"] for _, _, v in lofo_rows])),
                  share_concepts_not_found_range=[float(min(v["share_concepts_not_found"] for _, _, v in lofo_rows)),
                                                  float(max(v["share_concepts_not_found"] for _, _, v in lofo_rows))]),
        single_family_mass_vs_good_turing=dict(
            n=len(sfm), n_single_family_mass_larger=int(sum(1 for a_, b_ in sfm if a_ > b_)),
            median_difference=float(np.median([a_ - b_ for a_, b_ in sfm])),
            range_difference=[float(min(a_ - b_ for a_, b_ in sfm)), float(max(a_ - b_ for a_, b_ in sfm))],
            median_bound_multiplier=float(np.median([L.odds(a_) / L.odds(b_) for a_, b_ in sfm])),
            range_bound_multiplier=[float(min(L.odds(a_) / L.odds(b_) for a_, b_ in sfm)),
                                    float(max(L.odds(a_) / L.odds(b_) for a_, b_ in sfm))]),
        family_vs_proposer_occasions_chao2=dict(
            n=len(fam_vs_prop), n_family_larger=int(sum(1 for a_, b_ in fam_vs_prop if a_ > b_)),
            median_difference=float(np.median([a_ - b_ for a_, b_ in fam_vs_prop]))),
        pairwise_within_over_across=dict(n=len(ratios), median=float(np.median(ratios)), min=float(min(ratios)),
                                         max=float(max(ratios)), n_gt_1=int(sum(1 for z in ratios if z > 1)),
                                         n_perm_p_below_05=int(sum(1 for x in t3b if (x["pairwise"].get("perm_p_one_sided") or 1) < .05))),
        share_concepts_named_by_2plus_families=dict(
            median=float(np.median([x["family_occasions"]["share_concepts_2plus_families"] for x in t3b])),
            min=float(min(x["family_occasions"]["share_concepts_2plus_families"] for x in t3b)),
            max=float(max(x["family_occasions"]["share_concepts_2plus_families"] for x in t3b))),
        last_truncation_ratio_realized_over_bound={
            r_["campaign"]: r_["realized_over_bound"] for r_ in rep if r_["k"] == max(q["k"] for q in rep if q["campaign"] == r_["campaign"])},
        text_vs_record_differences=[
            "main.tex Section 'missing mass' (line ~659): 'the first term held at all 30 truncation points'; the stored "
            "backtest (results/u13_backtest_extended.json) and the SI table have 18 holds, 2 borderline, 10 failures.",
            "main.tex app:missing-mass-derivation defines f1 as 'the number of the final round's proposals that were "
            "first-time discoveries'; every stored species file computes f1 as the number of concepts named exactly once "
            "WITHIN the final round (no matching against earlier rounds is stored or used).",
            "main.tex app:missing-mass-derivation: 'Substituting mu_union for mu ... tightens the whisker'; in the records the "
            "family-level estimates are larger than the pooled Good-Turing value (see single_family_mass_vs_good_turing)."],
    )
    for x in t2:
        lo, hi = x["gt_ci"]
        G = x["G_used_for_bound_columns"]
        x["bound_ci_from_mu_only"] = [max(0, G) * L.odds(lo), max(0, G) * L.odds(hi)] if G is not None else None
    results["all_partition_analyses"] = {f"{a}|r{b}|{c_}": v for (a, b, c_), v in ana.items()}

    with open(os.path.join(HERE, "capture_recapture_results.json"), "w") as fh:
        json.dump(results, fh, indent=1, default=_json)
    print("wrote", os.path.join(HERE, "capture_recapture_results.json"))
    print("wrote", os.path.join(HERE, "capture_recapture_records.csv"), len(rows), "rows")


def _mean(v):
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


def _pick(e):
    if not e:
        return None
    return dict(f0=e.get("f0"), mu=e.get("mu"), mu_ci=e.get("mu_ci"), cv=e.get("cv"))


def _b(G, e):
    if G is None or not e or e.get("mu") is None:
        return None
    return max(0, G) * L.odds(e["mu"])


def _ratio_summary(rows_):
    pos = [r for r in rows_ if r["bounds"]["good_turing"] > 0]
    ratios = [r["realized"] / r["bounds"]["good_turing"] for r in pos]
    return dict(n=len(rows_), n_bound_zero=len(rows_) - len(pos),
                n_bound_zero_with_positive_realized=sum(1 for r in rows_ if r["bounds"]["good_turing"] <= 0 and r["realized"] > 0),
                median_ratio_bound_positive=float(np.median(ratios)) if ratios else None,
                max_ratio_bound_positive=float(np.max(ratios)) if ratios else None,
                n_ratio_gt_1=int(sum(1 for x in ratios if x > 1)))


def _json(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


if __name__ == "__main__":
    main()
