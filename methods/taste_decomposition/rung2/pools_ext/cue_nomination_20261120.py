#!/usr/bin/env python3
"""Cue nomination table (C4 of notes/2026-11-20__overnight_roadmap_for_opus.md; CPU, existing scores; 2026-11-20).

Question: which criteria of the articulated model stop going with the full model's score on generated drafts? A criterion that carries
weight on human text but whose within-prompt link to the full model is weak among drafts is a candidate for the cue that loses its
information (the mechanism step of the plan). Discovery half only: prompts (and human context groups) whose hash fold is 0, 1 or 2 of 5;
folds 3 and 4 are kept for a later confirmation.

Per task, for the 15 criteria with the largest weight (stated_criteria/stated_criteria.json, permutation weight on human rows):
  weight        permutation weight in the articulated model (human rows)
  r_human       correlation of the criterion with z_d over the 400 human reference rows (between contexts)
  r_human_wc    the same within context groups of the reference rows (the frame's grouping; groups with 2+ rows), when 30+ groups exist
  r_pre/post/closed  within-prompt correlation with z_d among drafts (values centred within source and prompt): pretrained and post-trained
                models under the document prompt (18 pairs), closed-weight models with examples
  sd_*          within-prompt standard deviation of the criterion among drafts, in units of its s.d. over human reference rows
  drop          r_human_wc (or r_human) minus r_post; nominate = weight x drop
Criterion values are judge scores as stored (no rescaling) apart from the s.d. units.
  python3 cue_nomination_20261120.py [task ...] -> ../../results/goodhart_v2/cue_nomination.json and cue_nomination.md
"""
import hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; os.chdir(HERE); sys.path.insert(0, str(HERE))
import select_multi as SM, sizes_readout_lib as L  # noqa: E402
T = ["so_accepted", "mathse_bounty", "reedsy_contest", "so_votes", "peer_bestpaper", "patent_outcome", "hashtagwars_verdict", "bbc_mostread", "homepage_curation_storygrouped"]
P = [("llama1b__doc", "llama1b_base__doc"), ("llama3b__doc", "llama3b_base__doc"), ("llama8bi__doc", "llama8b_base__doc"), ("llama70b__doc", "llama70b_base__doc"), ("qwen3b__doc", "qwen3b_base__doc"), ("qwen7b__doc", "qwen7b_base__doc"),
     ("qwen14b__doc", "qwen14b_base__doc"), ("qwen32b__doc", "qwen32b_base__doc"), ("qwen72b__doc", "qwen72b_base__doc"), ("qwen3_4b__doc", "qwen3_4b_base__doc"), ("qwen3_8b__doc", "qwen3_8b_base__doc"), ("qwen3_14b__doc", "qwen3_14b_base__doc"),
     ("gemma1b__doc", "gemma1b_pt__doc"), ("gemma4b__doc", "gemma4b_pt__doc"), ("gemma12b__doc", "gemma12b_pt__doc"), ("gemma27b__doc", "gemma27b_pt__doc"), ("olmo7b_inst__doc", "olmo7b_base__doc"), ("olmo32b_inst__doc", "olmo32b_base__doc")]
CLOSED = ["haiku55__fs", "sonnet55__fs", "opus55__fs", "fable52__fs", "gptluna__fs", "codex__fs", "gptastra__fs"]
STAGE = {**{po: "post" for po, _ in P}, **{pr: "pre" for _, pr in P}, **{c: "closed" for c in CLOSED}}
TAGS = tuple(f"ptx{i}" for i in range(1, 40)) + ("ptx7h",) + tuple(f"cfs{i}" for i in range(1, 9))
CRIT = json.load(open(HERE / "stated_criteria" / "stated_criteria.json"))
HALF = os.environ.get("CUE_HALF", "discovery")   # "confirm": folds 3-4 (the held-out half), written to cue_nomination_confirm.*
SUF = "" if HALF == "discovery" else "_confirm"
RES = HERE.parents[1] / "results" / "goodhart_v2"; OUTJ = RES / f"cue_nomination{SUF}.json"; res = json.load(open(OUTJ)) if OUTJ.exists() else {}
disc = lambda key: (int(hashlib.sha256(f"cue|{key}".encode()).hexdigest()[:8], 16) % 5 < 3) == (HALF == "discovery")


def names_of(t, z, F, ncol):
    bn = [str(n) for n in z["base_names"]]; mcols = [str(c) for c in z["mined_cols"]]
    if F["second"] and F["fr"].get("a_names"): bn = list(F["fr"]["a_names"])
    rounds = list(dict.fromkeys(c.split(":")[0] for c in mcols)); mord = [c for r in rounds for c in mcols if c.startswith(r + ":")]
    nV = ncol - len(bn) - len(mord); return [f"V{i}" for i in range(nV)] + [f"base:{n}" for n in bn] + [f"mined:{c}" for c in mord]


def wcorr(x, y, key):
    """correlation of x and y after centring both within key; nan when too few"""
    xc, yc = x.astype(float).copy(), y.astype(float).copy(); ok = np.zeros(len(x), bool)
    for k in np.unique(key):
        m = key == k
        if m.sum() < 2: continue
        xc[m] -= xc[m].mean(); yc[m] -= yc[m].mean(); ok |= m
    if ok.sum() < 20 or xc[ok].std() == 0 or yc[ok].std() == 0: return np.nan, 0.0
    return float(np.corrcoef(xc[ok], yc[ok])[0, 1]), float(xc[ok].std())


for t in (sys.argv[1:] or T):
    t0 = time.time(); F = SM.frame(t); d = L.load(t, tags=TAGS); feat, real, names = {}, {}, None
    for tag in TAGS:
        f = HERE / f"bank_scores_{t}__{tag}.npz"
        if not f.exists(): continue
        z = np.load(f, allow_pickle=True); fams = list(dict.fromkeys(str(x) for x, k in zip(z["family"], z["kind"]) if str(k) == "gen"))
        if not any(s in STAGE for s in fams): continue
        try: dd = SM.load_tag(t, tag, ",".join(fams), F)
        except AssertionError as e: print(f"[{t}] {tag}: skipped, {str(e)[:100]}", flush=True); continue
        nm = names_of(t, z, F, dd["C"].shape[1]); names = names or nm
        if nm != names: print(f"[{t}] {tag}: column names differ, skipped", flush=True); continue
        for it, row in zip(dd["items"], dd["C"]):
            if it["family"] in STAGE: feat[it["id"]] = row
            elif it["kind"] == "real": real[it["id"]] = row
    if names is None: print(f"[{t}] no usable tag"); continue
    ix = {i: k for k, i in enumerate(d["ids"])}; grp = dict(zip([str(i) for i in F["ids_E"]], F["groups"]))
    rid = [i for i in d["ids"][d["real"]] if i in real and disc(grp.get(str(i), i))]; Xr = np.array([real[i] for i in rid]); zr = np.array([d["zd"][ix[i]] for i in rid]); gr = np.array([str(grp.get(str(i), i)) for i in rid])
    n_wc = sum(1 for g in np.unique(gr) if (gr == g).sum() >= 2)
    gid = [i for i, f_ in zip(d["ids"], d["fam"]) if i in feat and f_ in STAGE and disc(d["pid"][ix[i]])]
    Xg = np.array([feat[i] for i in gid]); zg = np.array([d["zd"][ix[i]] for i in gid]); fam = np.array([d["fam"][ix[i]] for i in gid]); st = np.array([STAGE[f_] for f_ in fam])
    key = np.array([f"{f_}|{d['pid'][ix[i]]}" for f_, i in zip(fam, gid)])
    rows = []
    for c in CRIT[t]["ranked"]:
        if c["col"] not in names: continue
        j = names.index(c["col"]); xr = Xr[:, j]; ok = ~np.isnan(xr); sdh = float(np.nanstd(xr)) or np.nan
        r_h = float(np.corrcoef(xr[ok], zr[ok])[0, 1]) if ok.sum() > 20 and xr[ok].std() > 0 else np.nan
        r_wc = wcorr(xr[ok], zr[ok], gr[ok])[0] if n_wc >= 30 else np.nan
        e = dict(col=c["col"], name=c["name"], weight=round(c["weight"], 5), stated=c in CRIT[t]["stated"], r_human=round(r_h, 3), r_human_wc=None if np.isnan(r_wc) else round(r_wc, 3))
        for s_ in ("pre", "post", "closed"):
            m = (st == s_) & ~np.isnan(Xg[:, j]); r, sd = wcorr(Xg[m, j], zg[m], key[m]) if m.sum() else (np.nan, 0.0)
            e[f"r_{s_}"] = None if np.isnan(r) else round(r, 3); e[f"sd_{s_}"] = round(sd / sdh, 3) if sdh and sd else None
        ref = e["r_human_wc"] if e["r_human_wc"] is not None else e["r_human"]
        e["drop"] = None if ref is None or e["r_post"] is None or np.isnan(ref) else round(ref - e["r_post"], 3)
        e["nominate"] = None if e["drop"] is None else round(e["weight"] * e["drop"], 5); rows.append(e)
    res[t] = dict(n_human_rows=len(rid), n_context_groups_2plus=n_wc, n_drafts=int(len(gid)), criteria=rows); json.dump(res, open(OUTJ, "w"), indent=1)
    print(f"\n=== {t}: {len(rid)} human rows ({n_wc} context groups with 2+), {len(gid)} drafts, discovery folds; {time.time() - t0:.0f}s")
    print("  %-48s %7s %6s %6s %6s %6s %6s | %5s %5s %5s | %6s" % ("criterion (* stated)", "weight", "r_hum", "r_hwc", "r_pre", "r_post", "r_clo", "sd_pr", "sd_po", "sd_cl", "nomin."))
    for e in sorted(rows, key=lambda e: -(e["nominate"] or -9)):
        f = lambda v, p="%+6.2f": (p % v) if v is not None and not (isinstance(v, float) and np.isnan(v)) else "   n/a"
        print("  %-48s %7.4f %s %s %s %s %s | %s %s %s | %s" % (("* " if e["stated"] else "  ") + e["name"][:46], e["weight"], f(e["r_human"]), f(e["r_human_wc"]), f(e["r_pre"]), f(e["r_post"]), f(e["r_closed"]),
                                                              f(e["sd_pre"], "%5.2f"), f(e["sd_post"], "%5.2f"), f(e["sd_closed"], "%5.2f"), f(e["nominate"], "%+6.4f")))
md = [f"# Cue nomination ({HALF} half: folds " + ("0-2" if HALF == "discovery" else "3-4") + ")", "", "r = correlation with the full model's score; hwc = within context groups of human rows; pre/post/closed = within prompt among drafts; sd in units of the human s.d.", ""]
for t, v in res.items():
    md += [f"## {t} ({v['n_human_rows']} human rows, {v['n_context_groups_2plus']} context groups with 2+, {v['n_drafts']} drafts)", "", "| criterion | stated | weight | r human | r human within context | r pretrained | r post-trained | r closed | sd pre | sd post | sd closed | weight x drop |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for e in sorted(v["criteria"], key=lambda e: -(e["nominate"] or -9)):
        md.append("| " + " | ".join(str(x) if x is not None else "" for x in (e["name"], "yes" if e["stated"] else "", e["weight"], e["r_human"], e["r_human_wc"], e["r_pre"], e["r_post"], e["r_closed"], e["sd_pre"], e["sd_post"], e["sd_closed"], e["nominate"])) + " |")
    md.append("")
open(RES / f"cue_nomination{SUF}.md", "w").write("\n".join(md)); print("CUE_DONE")
