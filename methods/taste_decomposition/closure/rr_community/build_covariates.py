#!/usr/bin/env python3
"""OBSERVED COVARIATE BUILD for the RoyalRoad community closure cell.

FREEZE ADDENDUM 4 (position-in-container) asks every campaign to carry an ordinal /
position covariate for its corpus. Unlike jokes_community, this build needs NO external
join and NO raw-scrape recovery: the population
(`datasets/creative-writing/royalroad_community_cell/rr_community_population.jsonl.gz`)
already carries `date_created` (ISO 8601, e.g. "2025-09-09T17:28:26+00:00") for every
row -- verified 100% coverage on all 3,604 rows, a strictly better starting point than
jokes_community's 86.1%-matched sha1 join against a separate raw-scrape file.

WHAT IS AND IS NOT CARRIED. `date_created`, converted to a POSIX-epoch float so the rest
of the pipeline (era_line.py, cells.py::_created_utc) can read it with the SAME
`float(v)` parser jokes_community uses; the on-disk CSV column is written as a plain
Unix timestamp, not the ISO string. The scrape-derived engagement columns (`followers`,
`views`, `rating_pct`) are NOT carried here: `followers` is what y is defined from
(top vs bottom of the within-(genre,year) median), so pulling it into the campaign
would put the label one join away from every readout -- the same discipline
jokes_community's build_covariates.py applies to `score`.

CPU only. Usage: python3 build_covariates.py
"""
from __future__ import annotations

import csv
import gzip
import json
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
POP = REPO / "datasets" / "creative-writing" / "royalroad_community_cell" / "rr_community_population.jsonl.gz"
OUT = HERE / "rr_community_covariates.csv"

csv.field_size_limit(10 ** 9)


def to_epoch(s: str):
    if not s:
        return None
    try:
        return datetime.fromisoformat(s).timestamp()
    except ValueError:
        return None


def main():
    rows = []
    n_scanned, n_hit = 0, 0
    with gzip.open(POP, "rt") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            n_scanned += 1
            r = json.loads(line)
            ep = to_epoch(r.get("date_created"))
            if ep is not None:
                n_hit += 1
            rows.append((r["row_id"], ep))

    with open(OUT, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["row_id", "created_utc"])
        for rid, ep in rows:
            w.writerow([rid, ep if ep is not None else ""])

    rep = {
        "population_rows": n_scanned,
        "matched": n_hit,
        "match_rate": n_hit / n_scanned if n_scanned else None,
        "columns_carried": ["created_utc (POSIX epoch, converted from date_created)"],
        "columns_deliberately_omitted": [
            "followers (defines y)", "views", "rating_pct"],
        "join": "NONE -- date_created is a native population column on every row "
                "(unlike jokes_community's 86.1%-matched external sha1 join)",
        "source_field": "date_created (ISO 8601, population)",
    }
    (HERE / "rr_community_covariates.report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
