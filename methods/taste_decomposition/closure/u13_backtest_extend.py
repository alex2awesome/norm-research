#!/usr/bin/env python3
"""U13 backtest EXPANSION (two campaigns were too narrow a base) + species-merge
SENSITIVITY (species defined, merge sensitivity quantified).

Truncation backtest, per campaign: cut at round k, bound_k = max(0, VA_k - VA_0)
* mu_k/(1-mu_k) from rounds <= k only; realized_k = VA_final - VA_k; holds iff
realized <= bound. Frames per campaign are the FROZEN readout frames recorded in
each campaign's results files (declared in FRAMES below). Species schemas handled
via u13_extend.mass_from. BBC r2-r5 species files were never persisted; their
published masses (.41,.49,.51,.49; main.tex + registry) are used with a flag.

Sensitivity: per campaign/round where saved variant partitions exist, mu under
tau-only (PREMERGE), merged (default), strictA; plus LOPO jackknife range.
Outputs results/u13_backtest_extended.json + results/u13_species_sensitivity.json.
"""
import glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from u13_extend import mass_from  # noqa: E402
RES = os.path.join(os.path.dirname(HERE), "results")

def J(p):
    return json.load(open(p))

def dig(d, *path):
    for k in path:
        if d is None: return None
        d = d.get(k) if isinstance(d, dict) else None
    return d

def mass_file(path):
    try:
        return mass_from(J(path))[0]
    except Exception:
        return None

# ---------------- campaign definitions (frozen frames) ----------------
BBC_PUBLISHED = {2: .41, 3: .49, 4: .51, 5: .49}  # species files never persisted

def bbc():
    d = f"{HERE}/bbc_mostread"
    va0 = dig(J(f"{d}/readout_r1_results.json"), "track_A", "VA0_MONITOR")
    rows = {}
    for k in range(1, 7):
        r = J(f"{d}/readout_r{k}_results.json")
        va = dig(r, "track_A", f"VA{k}_MONITOR_seedmean_pred")
        mu = mass_file(f"{d}/bbc_mostread_r{k}_species.json") if k in (1, 6) else BBC_PUBLISHED.get(k)
        rows[k] = (va, mu)
    return "BBC most-read", "MONITOR seedmean", va0, rows, {2, 3, 4, 5}

def jokes():
    d = f"{HERE}/jokes_community"
    va0 = dig(J(f"{d}/jokes_community_r1_results.json"), "track_A", "state_entering_round", "VA_nl_HONEST")
    rows = {}
    for k in (1, 2, 4, 5, 6):
        r = J(f"{d}/jokes_community_r{k}_results.json")
        rows[k] = (dig(r, "track_A", f"state_after_round_{k}", "VA_nl_HONEST"),
                   mass_file(f"{d}/jokes_community_r{k}_species.json"))
    return "r/Jokes upvotes", "HONEST", va0, rows, set()

def peer(prefix, label):
    d = f"{HERE}/{ 'peer_curation_ext' if prefix=='peer_curation' else 'peer_revealed'}"
    r1 = J(f"{d}/{prefix}_r1_results.json")
    va0 = dig(r1, "track_A", "round0", "VA_nl_MONITOR")
    rows = {}
    for k in range(1, 6):
        r = J(f"{d}/{prefix}_r{k}_results.json")
        va = dig(r, "track_A", f"round{k}", "VA_nl_MONITOR") if k <= 2 else \
             dig(r, "track_A", f"state_after_round_{k}", "VA_nl_MONITOR")
        rows[k] = (va, mass_file(f"{d}/{prefix}_r{k}_species.json"))
    return label, "MONITOR", va0, rows, set()

def hashtagwars():
    d = f"{HERE}/maps_hw_si"
    va0 = dig(J(f"{d}/hashtagwars_verdict_r1_results.json"), "track_A", "state_entering_round", "VA_nl_HONEST")
    rows = {}
    for k in range(1, 5):
        r = J(f"{d}/hashtagwars_verdict_r{k}_results.json")
        rows[k] = (dig(r, "track_A", f"state_after_round_{k}", "VA_nl_HONEST"),
                   mass_file(f"{d}/hashtagwars_verdict_r{k}_species.json"))
    return "#HashtagWars picks", "HONEST", va0, rows, set()

def cw():
    d = f"{HERE}/cw_community"
    va0 = dig(J(f"{d}/round1_results.json"), "prev", "va_nl_population")
    rows = {}
    for k in range(1, 8):
        r = J(f"{d}/round{k}_results.json")
        mu = mass_file(f"{d}/round{k}_species.json") if k <= 6 else None
        rows[k] = (dig(r, "curr", "va_nl_population"), mu)
    return "Story upvotes (WP)", "population", va0, rows, set()

def nc():
    d = f"{HERE}/nc_responded"
    r5 = J(f"{d}/round5_results.json")
    states = {s["tag"]: s for s in r5["states"]}
    va0 = dig(states.get("round0"), "honest", "VA_nl")
    rows = {}
    for k in range(1, 6):
        mu = mass_file(f"{d}/round{k}_species_a.json") if k <= 4 else None
        rows[k] = (dig(states.get(f"round{k}"), "honest", "VA_nl"), mu)
    return "N&C responded", "HONEST (monitor_full gain ~0: bound collapses)", va0, rows, set()

CAMPAIGNS = [bbc, jokes, lambda: peer("peer_curation", "Spotlight/oral pick"),
             lambda: peer("peer_revealed", "Citation percentile"), hashtagwars, cw, nc]

def backtest():
    out, table = {}, []
    for fn in CAMPAIGNS:
        try:
            label, frame, va0, rows, flagged = fn()
        except Exception as e:
            print(f"SKIP {fn}: {e}"); continue
        ks = sorted(k for k, (va, mu) in rows.items() if va is not None)
        if not ks or va0 is None: continue
        kfin = ks[-1]; va_fin = rows[kfin][0]
        for k in ks[:-1]:
            va_k, mu_k = rows[k]
            if mu_k is None or va_k is None: continue
            gain = max(0.0, va_k - va0)
            bound = gain * mu_k / (1 - mu_k)
            realized = va_fin - va_k
            hold = "yes" if realized <= bound + 1e-9 else ("borderline" if realized - bound < .003 else "no")
            used = realized / bound if bound > 0 else float("inf") if realized > 0 else 0.0
            row = dict(campaign=label, frame=frame, k=k, K=kfin, mu_k=mu_k, VA0=va0, VA_k=va_k,
                       VA_final=va_fin, bound=bound, realized=realized, used=used, holds=hold,
                       mu_source="published(not persisted)" if k in flagged else "species file")
            table.append(row)
            print(f"{label:22s} k={k} mu={mu_k:.3f} bound={bound:+.4f} realized={realized:+.4f} {hold}")
        out[label] = dict(frame=frame, VA0=va0, rounds={k: {"VA": rows[k][0], "mu": rows[k][1]} for k in ks})
    n = len(table); nh = sum(1 for r in table if r["holds"] == "yes"); nb = sum(1 for r in table if r["holds"] == "borderline")
    late = [r for r in table if r["k"] >= 2]
    print(f"\nTOTAL rows {n}: hold {nh}, borderline {nb}, fail {n-nh-nb}; k>=2 rows {len(late)}: hold "
          f"{sum(1 for r in late if r['holds']=='yes')}, fail {sum(1 for r in late if r['holds']=='no')}")
    json.dump({"rows": table, "campaigns": out}, open(f"{RES}/u13_backtest_extended.json", "w"), indent=1)
    return table

# ---------------- species-merge sensitivity ----------------
PAIRS = [  # (label, dir, stem)  -> looks for stem.json / stem_strictA.json / stem.PREMERGE.json
 ("HashtagWars r4", "maps_hw_si", "hashtagwars_verdict_r4_species"),
 ("Spotlight r5", "peer_curation_ext", "peer_curation_r5_species"),
 ("Citations r5", "peer_revealed", "peer_revealed_r5_species"),
 ("AoPS r1", "aops_curation", "aops_curation_r1_species"),
 ("BBC r1", "bbc_mostread", "bbc_mostread_r1_species"),
 ("BBC r6", "bbc_mostread", "bbc_mostread_r6_species"),
 ("Press r2", "press_verdict", "press_verdict_r2_species"),
 ("math.SE votes r3", "mathse_vote", "mathse_vote_r3_species"),
 ("math.SE accepted r2", "mathse_accepted", "mathse_accepted_r2_species"),
 ("r/Jokes r1", "jokes_community", "jokes_community_r1_species"),
 ("r/Jokes r2", "jokes_community", "jokes_community_r2_species"),
 ("r/Jokes r4", "jokes_community", "jokes_community_r4_species"),
 ("r/Jokes r5", "jokes_community", "jokes_community_r5_species"),
 ("r/Jokes r6", "jokes_community", "jokes_community_r6_species"),
]

def sensitivity():
    rows = []
    for label, d, stem in PAIRS:
        base = f"{HERE}/{d}/{stem}"
        merged = mass_file(base + ".json")
        strict = mass_file(base + "_strictA.json") if os.path.exists(base + "_strictA.json") else None
        pre = mass_file(base + ".PREMERGE.json") if os.path.exists(base + ".PREMERGE.json") else None
        lopo = None
        try:
            gt = dig(J(base + ".json"), "tracks", "A", "good_turing")
            if gt and "jackknife_LOPO_missing_mass" in gt:
                v = gt["jackknife_LOPO_missing_mass"]
                lopo = (min(v), max(v)) if isinstance(v, list) else (v.get("min"), v.get("max"))
            if pre is None and dig(J(base + ".json"), "tracks", "A", "good_turing_PREMERGE_tau_only"):
                pre = dig(J(base + ".json"), "tracks", "A", "good_turing_PREMERGE_tau_only", "good_turing_missing_mass")
        except Exception:
            pass
        vals = [x for x in (merged, strict, pre) if x is not None]
        r = dict(label=label, merged=merged, strictA=strict, premerge_tau=pre, lopo=lopo,
                 mu_range=(min(vals), max(vals)) if vals else None)
        rows.append(r)
        print(f"{label:20s} merged={merged} strictA={strict} tau-only={pre} lopo={lopo}")
    json.dump(rows, open(f"{RES}/u13_species_sensitivity.json", "w"), indent=1)
    return rows

if __name__ == "__main__":
    print("=== BACKTEST EXTENSION ==="); backtest()
    print("\n=== SPECIES-MERGE SENSITIVITY ==="); sensitivity()
    print("U13_BACKTEST_EXTEND_DONE")
