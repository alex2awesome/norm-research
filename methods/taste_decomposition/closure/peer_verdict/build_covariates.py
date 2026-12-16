#!/usr/bin/env python3
"""OBSERVED COVARIATE BUILD for the NEW peer_verdict sealed closure campaign.

FREEZE ADDENDUM 4 (position-in-container) asks every campaign to carry an ordinal /
position covariate for its corpus. Unlike jokes_community (which had to recover
`created_utc` from a raw scrape via a sha1 join, 86.1% matched) or mathse_vote
(`answer_position` recovered from the raw XML dump), the ICLR-verdict cell's `year` and
`venue` are ALREADY first-class fields on every row of
`datasets/peer-review/vat_3y/verdict.jsonl` -- no join is needed, fuzzy or otherwise.

This script therefore does the SIMPLEST thing that is still honest about provenance: it
re-derives the population in `cells._load_peer_verdict()`'s exact row order, extracts
`year` / `venue` directly, and writes them to a campaign-local CSV + report so the
covariate build step exists as a first-class, auditable artifact in this campaign's
round-0 sequence (matching jokes_community's RUNBOOK step 1), even though the
"join" here is the identity join (both fields travel with the row already).

WHAT IS AND IS NOT CARRIED. `year` and `venue` only. The row's `judgement` (accept/
reject) is the label itself and is never carried here.

CPU only. Usage: python3 build_covariates.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import cells as C

HERE = Path(__file__).resolve().parent


def main():
    d = C._load_peer_verdict()
    ids, years, venues = d["ids"], d["years"], d["venue"]
    n = len(ids)
    n_year = int(np.isfinite(years).sum())
    venue_counts = {}
    for v in venues:
        venue_counts[v] = venue_counts.get(v, 0) + 1

    with open(C.COV_CSV_VERDICT, "w") as fh:
        fh.write("i,id,year,venue\n")
        for i, (rid, yr, ve) in enumerate(zip(ids, years, venues)):
            yr_s = "" if not np.isfinite(yr) else str(int(yr))
            fh.write(f"{i},{rid},{yr_s},{ve}\n")

    rep = {
        "n": n,
        "matched_year": n_year,
        "match_rate_year": n_year / n,
        "matched_venue": int(sum(1 for v in venues if v)),
        "match_rate_venue": sum(1 for v in venues if v) / n,
        "venue_counts": venue_counts,
        "year_range": [float(np.nanmin(years)), float(np.nanmax(years))] if n_year else None,
        "columns_carried": ["year", "venue"],
        "columns_deliberately_omitted": ["judgement (the label itself)"],
        "join": "IDENTITY -- year/venue are native fields on every "
                "datasets/peer-review/vat_3y/verdict.jsonl row, no join required "
                "(unlike jokes_community's sha1(title+selftext) recovery join)",
        "note": "no timestamp/covariate is MISSING here (unlike a cell with no "
                "sibling-container ordinal); this step is a re-derivation + export for "
                "audit-trail parity with the RUNBOOK's step 1, not a rescue join.",
    }
    (HERE / "peer_verdict_covariates.report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
