#!/usr/bin/env python3
"""CHECK 2 orchestration: runs check2_gov_stats extraction over the whole
population, looks up BLS reference values from the ALREADY-FETCHED, cached
responses (see notes/2026-09-11__vexec_press_deep.md for the exact 3
queries issued: 2 general-purpose year-range pulls for the 4 national
series + 1 CPI-specific annual-average pull -- 3/25 of the daily cap),
compares (rounding/revision-tolerant), and returns per-release features +
audit rows. NEVER issues a new network call itself -- see
fetch_bls_reference_data() below, which raises if a needed cache entry is
missing rather than silently querying (a deliberate guard so re-running
this module can never accidentally burn additional daily-cap queries).
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bls_client  # noqa: E402
import check2_gov_stats as c2  # noqa: E402

BLS_CACHE_KEYS = [
    ("natl_4series_2011_2023", False),
    ("natl_4series_2021_2023", False),
    ("cpi_annualavg_2015_2018", True),
]

# tolerances, each picked from the actual BLS revision behavior observed
# for this population's specific claimed periods (see notes) -- BLS
# republishes employment/CPI data in subsequent months, so "the CURRENT
# (queried today) vintage" and "the vintage the release quoted at press
# time" are not always the identical number even for a perfectly accurate
# release; a tight tolerance would mislabel ordinary revisions as errors.
TOL_UNRATE_ABS = 0.15          # percentage points
TOL_AHE_ABS = 0.05             # dollars/hour
TOL_CPI_YOY_ABS = 0.3          # percentage points
TOL_PAYROLL_REL = 0.20         # relative; payroll levels get revised the most


def fetch_bls_reference_data():
    merged = {}
    for cache_key, annual_avg in BLS_CACHE_KEYS:
        cached = bls_client._client.get_cached(cache_key)  # noqa: SLF001 -- read-only, never fetches
        if cached is None:
            raise RuntimeError(
                f"expected BLS cache entry {cache_key!r} not found -- run the queries documented in "
                f"notes/2026-09-11__vexec_press_deep.md first (this module never queries the network itself)."
            )
        vm = bls_client.series_value_map(cached)
        for sid, d in vm.items():
            merged.setdefault(sid, {}).update(d)
    return merged


def _bls_value(series_map, series_id, year, month=None, period_code=None):
    code = period_code or f"M{month:02d}"
    return series_map.get(series_id, {}).get((year, code))


def _payroll_reference(series_map, year, month):
    cur = _bls_value(series_map, "CES0000000001", year, month)
    pm, py = (month - 1, year) if month > 1 else (12, year - 1)
    prev = _bls_value(series_map, "CES0000000001", py, pm)
    if cur is None or prev is None:
        return None
    return (cur - prev) * 1000.0  # CES levels are in thousands of jobs


def compute_features(pop, date_map):
    series_map = fetch_bls_reference_data()
    rows = []
    audit_rows = []
    for _, r in pop.iterrows():
        rid, grp, text = r["id"], r["group"], (r["text"] if isinstance(r["text"], str) else "")
        claims, headline_period = c2.extract_all_claims(text)
        n_claims = len(claims)
        n_checkable = 0
        n_match = 0
        for cl in claims:
            p = cl["period"]
            ref = None
            checkable = False
            tol = None
            if cl["stat_type"] == "unemployment_rate" and p.get("month"):
                ref = _bls_value(series_map, "LNS14000000", p["year"], p["month"])
                tol = TOL_UNRATE_ABS
                checkable = ref is not None
            elif cl["stat_type"] == "payroll_change" and p.get("month"):
                ref = _payroll_reference(series_map, p["year"], p["month"])
                checkable = ref is not None
            elif cl["stat_type"] == "avg_hourly_earnings" and p.get("month"):
                ref = _bls_value(series_map, "CES0500000003", p["year"], p["month"])
                tol = TOL_AHE_ABS
                checkable = ref is not None
            elif cl["stat_type"] == "cpi_yoy":
                # only the annual bare-year construction found in this
                # population (see notes) -- computed as annual-average
                # (M13) year-over-year percent change.
                y = p["year"]
                v_cur = _bls_value(series_map, "CUUR0000SA0", y, period_code="M13")
                v_prev = _bls_value(series_map, "CUUR0000SA0", y - 1, period_code="M13")
                if v_cur is not None and v_prev is not None and v_prev != 0:
                    ref = (v_cur - v_prev) / v_prev * 100.0
                tol = TOL_CPI_YOY_ABS
                checkable = ref is not None
            else:
                checkable = False  # unemployment_rate_state / census_* / non-monthly periods: see caveats

            if not checkable:
                cl["verdict"] = "not_checkable"
                continue
            n_checkable += 1
            if cl["stat_type"] == "payroll_change":
                diff_ok = abs(ref - cl["value"]) <= max(TOL_PAYROLL_REL * abs(ref), 20000)
            else:
                diff_ok = abs(ref - cl["value"]) <= tol
            cl["reference_value"] = ref
            cl["verdict"] = "match" if diff_ok else "mismatch"
            if diff_ok:
                n_match += 1
            else:
                audit_rows.append({
                    "release_id": rid, "group": grp, "stat_type": cl["stat_type"],
                    "claim": cl["raw"], "claimed_value": cl["value"],
                    "period": str(cl["period"]), "period_source": cl["period_source"],
                    "reference_value": ref, "verdict": "mismatch",
                })
        rows.append({
            "id": rid,
            "n_gov_stat_claims": n_claims,
            "n_gov_stat_checkable": n_checkable,
            "share_gov_stats_match": (n_match / n_checkable) if n_checkable > 0 else float("nan"),
        })
    return pd.DataFrame(rows), audit_rows
