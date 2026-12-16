#!/usr/bin/env python3
"""VARIANT 2026-12-08 of make_missing_mass_appendix.py: identical, except that the two New Yorker
caption-contest campaigns (cap_crowd, cap_finalist) are dropped, the Style Invitational panel gets a
readable title, and the output is fig_missing_mass_appendix_nocaptions.pdf. The original script and
fig_missing_mass_appendix.pdf are unchanged.

Appendix missing-mass figure (Addendum F-e artifact 1, 2026-08-25).

Per closure campaign, Track A (quality criteria): the per-round Good-Turing
missing mass M-hat = f1/N and the species-accumulation curve (cumulative
distinct species vs cumulative proposals). Handles the three species-artifact
schemas in the repo (cw roundN_species.json; <cell>_rN_species[_strictA].json
with tracks.A.good_turing; nc roundN_species_a.json with a species list).
Strict variants preferred where present.
"""
import glob
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CLOS = Path(__file__).resolve().parents[3] / "methods/taste_decomposition/closure"

LABEL = {
    "cw_community": "Creative writing (upvotes)",
    "peer_revealed": "Peer review (citations)",
    "peer_curation_ext": "Peer review (spotlight)",
    "nc_responded": "Notice & Comment (responded)",
    "jokes_community": "Humor (joke upvotes)",
    "mathse_vote": "Math.SE (votes)",
    "mathse_accepted": "Math.SE (accepted)",
    "aops_curation": "Math (AoPS)",
    "bbc_mostread": "Journalism (BBC most-read)",
    "cap_crowd": "Humor (crowd captions)",
    "cap_finalist": "Humor (caption finalists)",
    "hashtagwars_verdict": "Humor (HashtagWars)",
    "press_verdict": "Journalism (press pickup)",
    "homepage_curation": "Journalism (homepage)",
    "style_inv_toptier": "Humor (Style Invitational)",
}


def species_counts(members):
    """members: dict name -> list of proposal ids. Returns N, S, f1, f2."""
    sizes = [len(v) for v in members.values()]
    return sum(sizes), len(sizes), sum(1 for s in sizes if s == 1), \
        sum(1 for s in sizes if s == 2)


def collect(campdir):
    """Yield (round, N, S, f1, f2) for Track A, preferring strict artifacts."""
    rounds = {}
    # style 1: cw roundN_species.json  {'A': {name: [ids]}, 'B': ...}
    for f in glob.glob(str(campdir / "round[0-9]_species.json")):
        r = int(re.search(r"round(\d+)_species", f).group(1))
        d = json.load(open(f))
        if isinstance(d, dict) and "A" in d and isinstance(d["A"], dict):
            rounds[r] = species_counts(d["A"])
    # style 2: nc roundN_species_a.json (species list w/ members)
    for f in glob.glob(str(campdir / "round[0-9]_species_a.json")):
        r = int(re.search(r"round(\d+)_species_a", f).group(1))
        d = json.load(open(f))
        sp = d.get("species")
        if isinstance(sp, list) and sp and isinstance(sp[0], dict):
            key = next((k for k in ("members", "member_ids", "proposal_ids", "ids")
                        if k in sp[0]), None)
            if key:
                rounds[r] = species_counts({s.get("name", str(i)): s[key]
                                            for i, s in enumerate(sp)})
            elif "n_members" in sp[0]:
                sizes = [int(s["n_members"]) for s in sp]
                rounds[r] = (sum(sizes), len(sizes),
                             sum(1 for x in sizes if x == 1),
                             sum(1 for x in sizes if x == 2))
    # style 3: <cell>_rN_species[_strictA].json with tracks.A.good_turing
    for strict in (False, True):     # strict second so it overwrites
        pat = "*_r[0-9]_species_strictA.json" if strict else "*_r[0-9]_species.json"
        for f in glob.glob(str(campdir / pat)):
            r = int(re.search(r"_r(\d+)_species", f).group(1))
            d = json.load(open(f))
            gt = (d.get("tracks") or {}).get("A", {}).get("good_turing")
            if gt:
                rounds[r] = (gt["N_proposals"], gt["S_obs"], gt["f1"],
                             gt.get("f2", 0))
    return dict(sorted(rounds.items()))


campaigns = {}
SKIP = {"maps_batch1", "maps_hw_si"}          # maps_batch1 = duplicate of r1/r2; maps_hw_si handled below (two cells)
for d in sorted(CLOS.iterdir()):
    if not d.is_dir() or d.name in SKIP:
        continue
    r = collect(d)
    if len(r) >= 2:
        campaigns[d.name] = r
# maps_hw_si holds TWO campaigns (hashtagwars_verdict_r*, style_inv_toptier_r*);
# collect() would merge them, so split by stem (2026-09-09 fix: HashtagWars was
# silently absent from this figure).
import tempfile, shutil, pathlib
for stem, name in (("hashtagwars_verdict", "hashtagwars_verdict"),
                   ("style_inv_toptier", "style_inv_toptier")):
    tmp = pathlib.Path(tempfile.mkdtemp())
    for f in (CLOS / "maps_hw_si").glob(f"{stem}_r[0-9]_species*.json"):
        shutil.copy(f, tmp / f.name)
    r = collect(tmp)
    shutil.rmtree(tmp)
    if len(r) >= 2:
        campaigns[name] = r
# 2026-12-08 variant: the two New Yorker caption-contest campaigns are not tasks of the paper.
# rr_community and unified_bounty have campaign records on disk now but were not panels of
# fig_missing_mass_appendix.pdf as it stands in the paper, so they are left out here as well:
# this variant is the paper's figure minus the two caption panels, nothing added.
for _k in ("cap_crowd", "cap_finalist", "rr_community", "unified_bounty"):
    campaigns.pop(_k, None)
print("campaigns:", list(campaigns))

plt.rcParams.update({"font.size": 9, "axes.linewidth": .7,
                     "font.family": "serif"})
import math
n = len(campaigns)
ncol = 4
nrow = math.ceil(n / ncol)
fig, axes = plt.subplots(nrow, ncol, figsize=(2.9 * ncol, 2.3 * nrow),
                         squeeze=False)
for i, (cell, rounds) in enumerate(campaigns.items()):
    ax = axes[i // ncol][i % ncol]
    rs = list(rounds)
    cum = 0
    ys, mh = [], []
    for r in rs:
        N, S, f1, f2 = rounds[r]
        cum += S
        ys.append(cum)
        mh.append(f1 / max(N, 1))
    ax.plot(rs, ys, "o-", color="#46237a", ms=3, lw=1.2)
    ax.set_title(LABEL.get(cell, cell), fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_xticks(rs)
    ax2 = ax.twinx()
    ax2.plot(rs, mh, "s--", color="#5a6b8c", ms=3, lw=1.0)
    ax2.set_ylim(0, 1)
    ax2.tick_params(labelsize=7, colors="#5a6b8c")
    for a in (ax,):
        for sp in ("top",):
            a.spines[sp].set_visible(False)
    if i % ncol == 0:
        ax.set_ylabel("cum. species", fontsize=8, color="#2f1754")
    if i % ncol == ncol - 1:
        ax2.set_ylabel(r"$\hat M = f_1/N$", fontsize=8, color="#5a6b8c")
    if i // ncol == nrow - 1:
        ax.set_xlabel("round", fontsize=8)
for j in range(n, nrow * ncol):
    axes[j // ncol][j % ncol].axis("off")
plt.tight_layout()
out = Path(__file__).parent / "fig_missing_mass_appendix_nocaptions.pdf"
plt.savefig(out, bbox_inches="tight")
print("wrote", out)
