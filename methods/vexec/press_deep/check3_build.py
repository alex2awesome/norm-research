#!/usr/bin/env python3
"""CHECK 3 orchestration: extract event claims (check3_event_dates.py),
resolve each against event_calendar.py, and test the release's OWN
release_date (press_release_dates.csv, joined by id -- NEVER any
outcome-side date) falls within +/-3 days of the event window.
"""
import sys
from datetime import date as date_cls
from pathlib import Path

import pandas as pd
from dateutil import parser as dtparser

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check3_event_dates as c3  # noqa: E402
import event_calendar as ec  # noqa: E402


def _days_from_window(d, start, end):
    if d < start:
        return (start - d).days
    if d > end:
        return (d - end).days
    return 0


def compute_features(pop, date_map):
    rows = []
    audit_rows = []
    for _, r in pop.iterrows():
        rid, grp, text = r["id"], r["group"], (r["text"] if isinstance(r["text"], str) else "")
        dstr = date_map.get(rid)
        release_date = None
        release_year = None
        if dstr:
            try:
                release_date = dtparser.isoparse(dstr).date()
                release_year = release_date.year
            except (ValueError, TypeError):
                pass
        claims = c3.extract_event_claims(text, release_year)
        n_claims = len(claims)
        n_checkable = 0
        n_consistent = 0
        for cl in claims:
            resolved = ec.resolve_window(cl["event"], cl["target_year"])
            if resolved is None or release_date is None:
                cl["verdict"] = "not_checkable"
                continue
            start, end, confidence, source = resolved
            n_checkable += 1
            days_off = _days_from_window(release_date, start, end)
            consistent = days_off <= 3
            cl["verdict"] = "consistent" if consistent else "inconsistent"
            cl["days_off"] = days_off
            cl["window"] = f"{start.isoformat()}..{end.isoformat()}"
            cl["confidence"] = confidence
            if consistent:
                n_consistent += 1
            else:
                audit_rows.append({
                    "release_id": rid, "group": grp, "event": cl["event"],
                    "target_year": cl["target_year"], "trigger": cl["trigger"],
                    "claim": cl["raw"], "release_date": dstr, "event_window": cl["window"],
                    "days_off": days_off, "calendar_confidence": confidence,
                    "verdict": "inconsistent",
                })
        rows.append({
            "id": rid,
            "n_event_claims": n_claims,
            "n_event_claims_checkable": n_checkable,
            "share_event_dates_consistent": (n_consistent / n_checkable) if n_checkable > 0 else float("nan"),
        })
    return pd.DataFrame(rows), audit_rows
