#!/usr/bin/env python3
"""U13 extension (2026-09-03): apply the FROZEN missing-value whisker to
every master-table cell with a mined column, using each cell's latest sealed
Track-A species artifact.

Frozen estimator (notes/2026-08-19__u13-va-missing-value-whisker-frozen.md):
    whisker = max(0, VA_new - VA) * M_hat / (1 - M_hat);  top = min(VA_new + w, .99)
Track-A masses only; strict-merge variant preferred; cells without a sealed
mining campaign are n/e by rule. VA / VA_new scalars from tab:master-results
(same frame as the +mined column). Writes results/u13_extension_harvest.json.
"""
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "results")

# (label, artifact-glob newest-first preference, VA, VA_new)
CELLS = [
 ("peer_spotlight", "peer_curation_ext/peer_curation_r[0-9]_species*.json", .529, .589),
 ("hashtagwars", "maps_hw_si/hashtagwars_verdict_r[0-9]_species*.json", .529, .703),
 ("aops_curation", "aops_curation/aops_curation_r[0-9]_species*.json", .771, .772),
 ("cw_wp_upvotes", "cw_community/round[1-6]_species.json", .650, .665),
 ("nc_responded", "nc_responded/round[0-9]_species_a.json", .775, .791),
 ("code_pr_merge", "code_v3/code_v3_rd_species.json", .631, .638),
]


def mass_from(obj):
    """Return (M_hat, f1, N, method) from any of the three species schemas."""
    if isinstance(obj, dict) and obj.get("tracks", {}).get("A", {}).get("good_turing"):
        gt = obj["tracks"]["A"]["good_turing"]
        return gt["good_turing_missing_mass"], gt.get("f1"), gt.get("N_proposals"), "tracks.A"
    if isinstance(obj, dict) and isinstance(obj.get("species"), list):
        counts = [s.get("n_members") or len(s.get("members", [])) for s in obj["species"]]
        N = sum(counts); f1 = sum(1 for c in counts if c == 1)
        return f1 / N, f1, N, "species-members"
    if isinstance(obj, dict) and "A" in obj and isinstance(obj["A"], dict):
        sp = obj["A"]
        counts = [len(v) for v in sp.values()]
        N = sum(counts); f1 = sum(1 for c in counts if c == 1)
        return f1 / N, f1, N, "A-dict"
    if isinstance(obj, list):
        counts = [len(s.get("proposal_ids", s.get("ids", []))) or
                  s.get("count", 1) for s in obj]
        N = sum(counts); f1 = sum(1 for c in counts if c == 1)
        return f1 / N, f1, N, "species-list"
    raise ValueError("unknown schema")


def pick(pattern):
    hits = sorted(glob.glob(os.path.join(HERE, pattern)))
    if not hits:
        return None
    strict = [h for h in hits if "strictA" in h]
    pool = strict if strict else [h for h in hits if "strict" not in h]
    return pool[-1]


def main():
    out = {}
    print(f"{'cell':16s} {'artifact':38s} {'M_hat':>6s} {'gain':>6s} "
          f"{'whisker':>8s} {'top':>6s}")
    for label, pat, va, van in CELLS:
        f = pick(pat)
        if not f:
            print(f"{label:16s} NO ARTIFACT -> n/e")
            out[label] = {"status": "no_artifact"}
            continue
        try:
            m, f1, n, how = mass_from(json.load(open(f)))
        except Exception as e:
            print(f"{label:16s} PARSE FAIL {os.path.basename(f)}: {e}")
            out[label] = {"status": f"parse_fail: {e}", "artifact": f}
            continue
        gain = max(0.0, van - va)
        w = gain * m / (1 - m)
        top = min(van + w, .99)
        out[label] = {"artifact": os.path.relpath(f, HERE), "schema": how,
                      "M_hat": m, "f1": f1, "N": n, "VA": va, "VA_new": van,
                      "gain": gain, "whisker": w, "whisker_top": top,
                      "status": "ok"}
        print(f"{label:16s} {os.path.basename(f)[:38]:38s} {m:6.3f} "
              f"{gain:6.3f} {w:8.3f} {top:6.3f}")
    os.makedirs(RES, exist_ok=True)
    p = os.path.join(RES, "u13_extension_harvest.json")
    json.dump(out, open(p, "w"), indent=1)
    print(f"saved -> {p}\nU13_EXTEND_DONE")


if __name__ == "__main__":
    main()
