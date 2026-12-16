#!/usr/bin/env python3
"""Does catchability track value?  The missing-value bound assumes that concepts the fleet
names often (high proposal mass) are worth at least as much per unit of mass as concepts it
names rarely.  The stored records allow one direct check: for every SCORED Track-A concept of
a round, the number of proposers that named it (its support, the selection key) and its
stand-alone AUC on the campaign's honest population.

Inputs (read only): closure/<dir>/<cell>_r<k>_species.json ("selected": blind_id, support),
closure/<dir>/<cell>_r<k>_results.json ("track_A_alone_AUC"), and for story upvotes
closure/cw_community/round<k>_proposals_provenance.json + round<k>_results.json.
Output: capture_recapture_support_vs_value.json next to this script.  CPU only.

Limits, stated in the output: only the 15 highest-support concepts of a round are scored, so
the value of a concept named once is observed only where fewer than 15 concepts had support
of two or more; stand-alone AUC is not the marginal gain in the bank.
"""
from __future__ import annotations

import json
import os
import re

import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
CL = os.path.join(os.path.dirname(HERE), "closure")
R = lambda a, b: list(range(a, b + 1))  # noqa: E731
FLEET = [("press_verdict", "press_verdict", "press_verdict", R(1, 2)),
         ("peer_revealed", "peer_revealed", "peer_revealed", R(1, 6)),
         ("peer_curation", "peer_curation_ext", "peer_curation", R(1, 5)),
         ("mathse_vote", "mathse_vote", "mathse_vote", [1, 3]),
         ("mathse_accepted", "mathse_accepted", "mathse_accepted", R(1, 2)),
         ("jokes_community", "jokes_community", "jokes_community", [1, 2, 4, 5, 6]),
         ("hashtagwars", "maps_hw_si", "hashtagwars_verdict", R(1, 4)),
         ("aops_curation", "aops_curation", "aops_curation", [1]),
         ("rr_community", "rr_community", "rr_community", R(1, 2)),
         ("so_accepted", "unified_bounty", "so_accepted", R(1, 3)),
         ("so_bounty", "unified_bounty", "so_bounty", R(1, 4)),
         ("mathse_bounty", "unified_bounty", "mathse_bounty", R(1, 5))]


def J(p):
    with open(p) as fh:
        return json.load(fh)


def norm(s):
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def main():
    rows, notes = [], []
    for key, d, cell, rounds in FLEET:
        for k in rounds:
            fr = os.path.join(CL, d, f"{cell}_r{k}_results.json")
            if not os.path.exists(fr):
                notes.append(f"{key} r{k}: results file missing")
                continue
            al = J(fr).get("track_A_alone_AUC")
            if not al:
                notes.append(f"{key} r{k}: no per-concept stand-alone AUC")
                continue
            # the scored set is the "selected" list of whichever species file was current at scoring;
            # take the stored species file whose selected (id, name) pairs agree best, keep exact matches only
            best = (0, None, None)
            for suf in ("_species.json", "_species_strict.json", "_species_strictA.json", "_species.PREMERGE.json"):
                fs = os.path.join(CL, d, f"{cell}_r{k}{suf}")
                if not os.path.exists(fs):
                    continue
                sel = {c["blind_id"]: c for c in J(fs).get("selected", []) if c.get("track") == "A"}
                n_ok = sum(1 for a in al if a["criterion_id"] in sel and norm(sel[a["criterion_id"]]["name"]) == norm(a["name"]))
                if n_ok > best[0]:
                    best = (n_ok, sel, os.path.basename(fs))
            if best[1] is None:
                notes.append(f"{key} r{k}: no species file whose selected list matches the scored concepts")
                continue
            sel = best[1]
            n_drop = 0
            for a in al:
                c = sel.get(a["criterion_id"])
                if c is None or c.get("n_proposers_naming") is None or norm(c["name"]) != norm(a["name"]):
                    n_drop += 1
                    continue
                rows.append(dict(campaign=key, round=k, cid=a["criterion_id"], support=c["n_proposers_naming"],
                                 n_members=c.get("n_members"), auc=a["alone_AUC_HONEST"], name_match=True,
                                 species_file=best[2]))
            if n_drop:
                notes.append(f"{key} r{k}: {n_drop} of {len(al)} scored concepts not matched by id and name in {best[2]}; dropped")
    for k in R(1, 6):
        fp = os.path.join(CL, "cw_community", f"round{k}_proposals_provenance.json")
        fr = os.path.join(CL, "cw_community", f"round{k}_results.json")
        if not (os.path.exists(fp) and os.path.exists(fr)):
            continue
        al = J(fr).get("alone_auc_population") or {}
        for c in J(fp)["criteria"]:
            pv = c.get("provenance") or {}
            if c.get("proposed_track") != "A" or pv.get("species_support_proposers") is None or c["cid"] not in al:
                continue
            rows.append(dict(campaign="cw_community", round=k, cid=c["cid"], support=pv["species_support_proposers"],
                             n_members=len(pv.get("species_members", [])), auc=al[c["cid"]], name_match=True))
    for r in rows:
        r["value"] = abs(r["auc"] - 0.5)

    out = dict(n_concepts=len(rows), n_rounds=len({(r["campaign"], r["round"]) for r in rows}),
               n_campaigns=len({r["campaign"] for r in rows}),
               n_id_matched_with_different_name=int(sum(1 for r in rows if not r["name_match"])), notes=notes)
    # per round Spearman
    per = []
    for ck in sorted({(r["campaign"], r["round"]) for r in rows}):
        rr = [r for r in rows if (r["campaign"], r["round"]) == ck]
        s = [r["support"] for r in rr]; v = [r["value"] for r in rr]
        rho = float(spearmanr(s, v).statistic) if len(set(s)) > 1 and len(rr) >= 5 else None
        per.append(dict(campaign=ck[0], round=ck[1], n=len(rr), support_min=min(s), support_max=max(s),
                        n_support_1=sum(1 for x in s if x == 1), spearman_support_value=rho,
                        mean_value_support_1=float(np.mean([r["value"] for r in rr if r["support"] == 1])) if any(x == 1 for x in s) else None,
                        mean_value_support_2plus=float(np.mean([r["value"] for r in rr if r["support"] >= 2])) if any(x >= 2 for x in s) else None))
    out["per_round"] = per
    rhos = [p["spearman_support_value"] for p in per if p["spearman_support_value"] is not None]
    out["per_round_spearman"] = dict(n_rounds=len(rhos), median=float(np.median(rhos)), mean=float(np.mean(rhos)),
                                     n_positive=int(sum(1 for x in rhos if x > 0)),
                                     iqr=[float(np.percentile(rhos, 25)), float(np.percentile(rhos, 75))])
    # pooled, within-round centred ranks; round-level bootstrap interval
    def pooled(sample_rounds):
        S, V = [], []
        for ck in sample_rounds:
            rr = [r for r in rows if (r["campaign"], r["round"]) == ck]
            if len(rr) < 5:
                continue
            s = np.array([r["support"] for r in rr], float); v = np.array([r["value"] for r in rr], float)
            S.extend((s - s.mean()).tolist()); V.extend((v - v.mean()).tolist())
        return float(spearmanr(S, V).statistic)
    keys = sorted({(r["campaign"], r["round"]) for r in rows})
    rng = np.random.default_rng(0)
    boot = [pooled([keys[i] for i in rng.integers(0, len(keys), len(keys))]) for _ in range(2000)]
    out["pooled_within_round_spearman"] = dict(estimate=pooled(keys), ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                                               interval="bootstrap over rounds, 2000 draws")
    # by support level, value relative to the round mean
    rel = {}
    for ck in keys:
        rr = [r for r in rows if (r["campaign"], r["round"]) == ck]
        m = np.mean([r["value"] for r in rr])
        for r in rr:
            lv = "1" if r["support"] == 1 else "2" if r["support"] == 2 else "3" if r["support"] == 3 else "4+"
            rel.setdefault(lv, []).append(r["value"] - m)
    out["value_minus_round_mean_by_support"] = {lv: dict(n=len(v), mean=float(np.mean(v)),
                                                        se=float(np.std(v, ddof=1) / np.sqrt(len(v))))
                                                for lv, v in sorted(rel.items())}
    out["mean_value_by_support"] = {}
    for lv, f in (("1", lambda s: s == 1), ("2", lambda s: s == 2), ("3", lambda s: s == 3), ("4+", lambda s: s >= 4)):
        v = [r["value"] for r in rows if f(r["support"])]
        out["mean_value_by_support"][lv] = dict(n=len(v), mean_abs_auc_minus_half=float(np.mean(v)) if v else None)
    # best concept of each round: how often is it a top-support one?
    top = []
    for ck in keys:
        rr = [r for r in rows if (r["campaign"], r["round"]) == ck]
        if len(rr) < 5:
            continue
        best = max(rr, key=lambda r: r["value"])
        srt = sorted((r["support"] for r in rr), reverse=True)
        top.append(dict(campaign=ck[0], round=ck[1], best_support=best["support"], max_support=srt[0],
                        median_support=float(np.median(srt)), best_is_at_or_below_median_support=bool(best["support"] <= np.median(srt))))
    out["best_concept_per_round"] = dict(n_rounds=len(top),
                                         n_best_has_max_support=int(sum(1 for t in top if t["best_support"] == t["max_support"])),
                                         n_best_at_or_below_median_support=int(sum(1 for t in top if t["best_is_at_or_below_median_support"])),
                                         rows=top)
    out["limits"] = ["only the 15 highest-support concepts of a round are scored (range restriction on support)",
                     "value = |stand-alone AUC - .5| on the campaign's honest population, not the marginal gain in the bank",
                     "BBC most-read and N&C are absent: no per-concept stand-alone AUC keyed to the selected list in their results files"]
    with open(os.path.join(HERE, "capture_recapture_support_vs_value.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("per_round", "best_concept_per_round")}, indent=1))
    print({k: v for k, v in out["best_concept_per_round"].items() if k != "rows"})
    for p in per:
        print(p)


if __name__ == "__main__":
    main()
