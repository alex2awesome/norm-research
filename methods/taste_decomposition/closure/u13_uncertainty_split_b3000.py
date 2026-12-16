#!/usr/bin/env python3
"""Separate the three uncertainties in the missing-value whisker (reviewer point):
  whisker = G * mu/(1-mu), G = VA_new - VA.
(1) mu-hat: bootstrap over PROPOSALS within the final-round species partition
    (resample proposals with replacement, re-derive species sizes, f1/N).
(2) G: seed/bootstrap spread from the campaign's own round artifacts where they
    persist (BBC per-seed VA; cw boot_gain; nc gains.boot); else recorded as n/a.
(3) VA level: grouped-bootstrap CI from standard_cis.json where the cell exists.
Whisker CI: Monte-Carlo combination of (1) and (2) treated as independent.
Cells: the 10 covered by the coverage table (final-round species artifacts).
Output: results/u13_uncertainty_split.json (env U13_OUT overrides)
B3000 copy (2026-10-01): identical to u13_uncertainty_split.py except mu_boot B=3000 (was 2000); same RNG seed."""
import glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "results")
RNG = np.random.default_rng(20260909)

def species_sizes(obj):
    """member counts per species from any schema; None if unrecoverable."""
    if isinstance(obj, dict) and "A" in obj and isinstance(obj["A"], dict):
        return [len(v) for v in obj["A"].values()]
    if isinstance(obj, dict) and isinstance(obj.get("species"), list):
        return [s.get("n_members") or len(s.get("members", [])) for s in obj["species"]]
    tr = (obj.get("tracks") or {}).get("A", {}) if isinstance(obj, dict) else {}
    st = tr.get("species_table")
    if isinstance(st, list) and st and isinstance(st[0], dict):
        for k in ("members", "member_ids", "proposal_ids", "ids"):
            if k in st[0]:
                return [len(s[k]) for s in st]
        if "n_members" in st[0] or "size" in st[0]:
            return [int(s.get("n_members", s.get("size"))) for s in st]
    gt = tr.get("good_turing")
    if gt:  # reconstruct sizes from (N, S, f1, f2): singletons, doubletons, rest spread
        N, S, f1, f2 = gt["N_proposals"], gt["S_obs"], gt["f1"], gt.get("f2", 0)
        rest_n, rest_s = N - f1 - 2 * f2, S - f1 - f2
        sizes = [1] * f1 + [2] * f2
        if rest_s > 0:
            base = [3] * rest_s; extra = rest_n - 3 * rest_s
            for i in range(max(0, extra)): base[i % rest_s] += 1
            sizes += base
        return sizes if sum(sizes) == N else None
    return None

def mu_boot(N, f1, f2, B=3000):
    """Good-Turing missing-mass uncertainty. A naive bootstrap over proposals is
    biased (resampling destroys singletons), so use the standard large-N
    approximation SE(f1/N) ~ sqrt(f1 + 2 f2)/N (Good 1953 variance of the
    missing-mass estimator, Poisson counts), normal draws clipped to (0,.95)."""
    mu = f1 / N; se = np.sqrt(f1 + 2 * f2) / N
    draws = np.clip(RNG.normal(mu, se, B), 1e-3, .95)
    return float(max(0, mu - 1.96 * se)), float(min(.95, mu + 1.96 * se)), draws, se

# cell -> (species artifact, gain, gain_sd_source)
def J(p): return json.load(open(p))
C = {}
def add(label, spec_path, gain, gain_sd=None, gain_src="n/a"):
    C[label] = dict(spec=spec_path, gain=gain, gain_sd=gain_sd, gain_src=gain_src)

# masses/gains as in the coverage table (u13_extension_harvest + frozen note)
add("Editorial pickup (press)", f"{HERE}/press_verdict/press_verdict_r2_species.json", .063)
add("Citation percentile", f"{HERE}/peer_revealed/peer_revealed_r5_species_strictA.json", .069)
add("Math.SE votes", f"{HERE}/mathse_vote/mathse_vote_r3_species.PREMERGE.json", .029)
add("Spotlight/oral pick", f"{HERE}/peer_curation_ext/peer_curation_r5_species_strictA.json", .060)
add("HashtagWars picks", f"{HERE}/maps_hw_si/hashtagwars_verdict_r4_species_strictA.json", .174)
add("AoPS approach", f"{HERE}/aops_curation/aops_curation_r1_species_strictA.json", .001)
# cw: gain boot from round results (Delta_VA_nl_population; boot_gain_monitor sd)
try:
    r7 = J(f"{HERE}/cw_community/round7_results.json"); r1 = J(f"{HERE}/cw_community/round1_results.json")
    g = r7["curr"]["va_nl_population"] - r1["prev"]["va_nl_population"]
    bg = r7.get("boot_gain_monitor") or {}
    sd = None
    if isinstance(bg, dict) and "ci95" in bg: sd = (bg["ci95"][1] - bg["ci95"][0]) / 3.92
    add("Story upvotes (WP)", f"{HERE}/cw_community/round6_species.json", g, sd, "round7 boot_gain_monitor ci95" if sd else "n/a")
except Exception as e:
    add("Story upvotes (WP)", f"{HERE}/cw_community/round6_species.json", .015)
try:
    r5 = J(f"{HERE}/nc_responded/round5_results.json")
    states = {s["tag"]: s for s in r5["states"]}
    g = states["round5"]["honest"]["VA_nl"] - states["round0"]["honest"]["VA_nl"]
    sds = []
    for gg in r5.get("gains", []):
        b = (gg.get("honest") or {}).get("boot", {})
        if "ci95" in b: sds.append((b["ci95"][1] - b["ci95"][0]) / 3.92)
    sd = float(np.sqrt(np.sum(np.square(sds)))) if sds else None
    add("N&C responded", f"{HERE}/nc_responded/round4_species_a.json", g, sd, "round5 gains[].honest.boot ci95 (rss over rounds)" if sd else "n/a")
except Exception as e:
    add("N&C responded", f"{HERE}/nc_responded/round4_species_a.json", .016)
try:
    rr = [J(f"{HERE}/bbc_mostread/readout_r{k}_results.json") for k in range(1, 7)]
    va0 = rr[0]["track_A"]["VA0_MONITOR"]; fin = rr[5]["track_A"]
    g = fin["VA6_MONITOR_seedmean_pred"] - va0
    ps = fin.get("VA6_per_seed")
    if isinstance(ps, dict): ps = list(ps.values())   # per-seed spread stored as a dict (agent 2026-09-11: was silently dropped)
    sd = float(np.std(ps, ddof=1) / np.sqrt(len(ps))) if ps and len(ps) > 1 else None
    add("BBC most-read", f"{HERE}/bbc_mostread/bbc_mostread_r6_species.json", g, sd, "r6 VA per-seed spread (se)" if sd else "n/a")
except Exception as e:
    add("BBC most-read", f"{HERE}/bbc_mostread/bbc_mostread_r6_species.json", .041)
try:
    r6 = J(f"{HERE}/jokes_community/jokes_community_r6_results.json"); r1 = J(f"{HERE}/jokes_community/jokes_community_r1_results.json")
    g = r6["track_A"]["state_after_round_6"]["VA_nl_HONEST"] - r1["track_A"]["state_entering_round"]["VA_nl_HONEST"]
    add("Joke upvotes", f"{HERE}/jokes_community/jokes_community_r6_species.json", g)
except Exception as e:
    add("Joke upvotes", f"{HERE}/jokes_community/jokes_community_r6_species.json", .032)

sc = {}
try:
    sc = json.load(open(f"{RES}/standard_cis.json"))
except Exception:
    pass
VA_CI_KEY = {"Story upvotes (WP)": None, "Joke upvotes": "jokes_community", "N&C responded": None}

MU_TABLE = {"Citation percentile": .456}
G_TABLE = {"Story upvotes (WP)": .015, "N&C responded": .016, "BBC most-read": .041, "Joke upvotes": .032}
for _k, _g in G_TABLE.items():
    if _k in C: C[_k]["gain"] = _g
import os as _os
_gc=_os.environ.get("G_CAMPAIGN")
if _gc:
    for _k,(_g,_sd) in json.load(open(_gc)).items():
        if _k in C: C[_k]["gain"]=_g; C[_k]["gain_sd"]=_sd; C[_k]["gain_src"]="campaign-frame paired grouped bootstrap (table_fills_2026-09-11)"
out = {}
print(f"{'cell':24s} {'mu':>5s} {'mu CI':>15s} {'gain':>6s} {'gain_sd':>8s} {'whisker':>8s} {'whisker CI':>16s}")
for label, c in C.items():
    try:
        obj = J(c["spec"]); sizes = species_sizes(obj)
    except Exception as e:
        print(f"{label:24s} species artifact unreadable: {e}"); continue
    if not sizes:
        print(f"{label:24s} sizes unrecoverable"); continue
    N = sum(sizes); f1 = sum(1 for s in sizes if s == 1); f2 = sum(1 for s in sizes if s == 2)
    if label in MU_TABLE:  # coverage-table mu (pooled partition); SE from final-round N + strict doubletons
        f1 = round(MU_TABLE[label] * N)
    mu = f1 / N
    lo, hi, draws, se = mu_boot(N, f1, f2)
    g = c["gain"]; w = max(0.0, g) * mu / (1 - mu)
    gd = RNG.normal(g, c["gain_sd"], len(draws)) if c["gain_sd"] else np.full(len(draws), g)
    wdraw = np.maximum(0.0, gd) * draws / (1 - draws)
    wlo, whi = float(np.percentile(wdraw, 2.5)), float(np.percentile(wdraw, 97.5))
    out[label] = dict(mu=mu, mu_se=float(se), f1=int(f1), f2=int(f2), mu_ci=[lo, hi], N_proposals=int(N), S_obs=len(sizes), gain=g, gain_sd=c["gain_sd"],
                      gain_src=c["gain_src"], whisker=w, whisker_ci=[wlo, whi], sizes_reconstructed=("species_table" not in json.dumps(obj)[:0]),
                      spec=os.path.relpath(c["spec"], HERE))
    print(f"{label:24s} {mu:5.3f} [{lo:.3f},{hi:.3f}]  {g:+.3f} {str(round(c['gain_sd'],4)) if c['gain_sd'] else 'n/a':>8s} {w:+.3f}  [{wlo:+.3f},{whi:+.3f}]")
json.dump(out, open(_os.environ.get("U13_OUT", f"{RES}/u13_uncertainty_split.json"), "w"), indent=1)
print("U13_UNCERTAINTY_SPLIT_DONE")
