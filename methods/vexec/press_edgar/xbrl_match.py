#!/usr/bin/env python3
"""Match a (concept, period) extracted from a press release's own text
against the issuing company's own XBRL companyfacts (EDGAR), and compare
the stated value with tolerance.

This is the EXTERNAL certification step: the release states a number about
itself; this module checks that number against the SAME company's own
regulatory filings (a source the release's author does not control at
press-release-drafting time in the sense that XBRL facts are filed,
audited/reviewed, and dated independently) -- a true V-exec (executable,
against-external-ground-truth) check, not a self-consistency check.
"""
import calendar
from datetime import date as date_cls, timedelta

from dateutil.relativedelta import relativedelta

from figure_grammar import CONCEPTS

ANNUAL_DUR_RANGE = (300, 400)
QUARTER_DUR_RANGE = (60, 100)
END_DATE_TOL_DAYS = 5
FISCAL_DERIVED_TOL_DAYS = 12  # wider: derived quarter-end is a month-arithmetic APPROXIMATION

INSTANT_CONCEPTS = {"cash"}  # balance-sheet-style: point-in-time, no start date


def _month_end_clip(year, month, day):
    last = calendar.monthrange(year, month)[1]
    return date_cls(year, month, min(day, last))


def fiscal_period_end_dates(fiscal_year_end_mmdd, fy_label_year):
    """Given a filer's fiscal-year-end 'MMDD' (from SEC submissions'
    `fiscalYearEnd`, e.g. '0131' for NVIDIA) and a fiscal-year LABEL year
    (US convention: a fiscal year is labeled by the calendar year in which
    it ENDS, e.g. NVIDIA's "fiscal 2017" ends 2017-01-31 and mostly covers
    calendar 2016), returns {1: Q1_end, 2: Q2_end, 3: Q3_end, "FY": FY_end}
    -- month-arithmetic approximations of each fiscal quarter's end date.
    Real companies' actual quarter-end dates can drift by a few days (e.g.
    "last Sunday of the month" 52/53-week calendars) -- callers should
    compare with a several-day tolerance, not exact equality."""
    month, day = int(fiscal_year_end_mmdd[:2]), int(fiscal_year_end_mmdd[2:])
    fy_end = _month_end_clip(fy_label_year, month, day)
    fy_start = fy_end - relativedelta(years=1) + relativedelta(days=1)
    ends = {q: fy_start + relativedelta(months=3 * q) - relativedelta(days=1) for q in (1, 2, 3)}
    ends["FY"] = fy_end
    return ends


def _dur_days(f):
    if "start" not in f or "end" not in f:
        return None
    try:
        s = date_cls.fromisoformat(f["start"])
        e = date_cls.fromisoformat(f["end"])
        return (e - s).days
    except (ValueError, TypeError):
        return None


def _frame_for(period, concept, tag_is_instant):
    """Best-effort SEC 'frame' string for a (period, concept). SEC computes
    frames for the calendar-normalized period regardless of a filer's own
    (possibly non-calendar) fiscal year, tolerant of several days'
    end-date drift -- this makes frame matching usable even for
    non-calendar-fiscal-year filers, not just calendar-year ones."""
    y = period["year"]
    suffix = "I" if tag_is_instant else ""
    if period["type"] == "annual":
        if tag_is_instant:
            return f"CY{y}Q4I"
        return f"CY{y}"
    if period["type"] == "quarter" and period.get("quarter"):
        return f"CY{y}Q{period['quarter']}{suffix}"
    return None


def _pick_best(candidates, release_date_iso):
    """Among several facts that all match the requested period, pick the one
    whose FILED date is closest to (preferring on/after) the release's own
    date -- i.e. the filing most likely to carry the value AS reported at
    press-release time, least likely to reflect a later restatement."""
    if not candidates:
        return None
    if len(candidates) == 1 or not release_date_iso:
        return sorted(candidates, key=lambda f: f.get("filed", ""))[0]
    try:
        rd = date_cls.fromisoformat(release_date_iso)
    except (ValueError, TypeError):
        return sorted(candidates, key=lambda f: f.get("filed", ""))[0]

    def key(f):
        try:
            fd = date_cls.fromisoformat(f.get("filed", ""))
        except (ValueError, TypeError):
            return (1, timedelta(days=99999))
        delta = fd - rd
        # prefer filed on/after the release (delta >= 0), smallest gap;
        # filings before the release (rare -- would mean the release is
        # merely restating an already-filed number) come after, by gap size
        return (0, delta) if delta.days >= 0 else (1, -delta)

    return sorted(candidates, key=key)[0]


def _match_by_end_date(facts, target_end, period_type, is_instant, tol_days, release_date_iso):
    dur_lo, dur_hi = ANNUAL_DUR_RANGE if period_type == "annual" else QUARTER_DUR_RANGE
    cands = []
    for f in facts:
        try:
            fend = date_cls.fromisoformat(f["end"])
        except (KeyError, ValueError, TypeError):
            continue
        if abs((fend - target_end).days) > tol_days:
            continue
        if is_instant:
            cands.append(f)
        else:
            dd = _dur_days(f)
            if dd is not None and dur_lo <= dd <= dur_hi:
                cands.append(f)
    return _pick_best(cands, release_date_iso)


def find_fact(companyfacts, concept_key, period, release_date_iso=None, fiscal_year_end=None):
    """Returns dict(status, tag_used, fact, candidates_seen) where status in
    {"matched", "no_fact_found", "no_period", "no_tags_on_file"}.

    `fiscal_year_end` is the filer's own "MMDD" (from SEC submissions'
    `fiscalYearEnd`). Whenever this filer's fiscal year does NOT end in
    December and the period has no explicit stated end date, SEC's `frame`
    field (a strict CALENDAR-quarter bucket) would silently match the WRONG
    quarter -- e.g. NVIDIA's own "fiscal 2017" Q3 (ended 2016-10-30) is
    calendar-tagged `frame: "CY2016Q3"`, not "CY2017Q3"; a retailer like
    Kroger writes "second quarter 2020" with NO explicit "fiscal" word at
    all, yet still means its own fiscal Q2 (year ending late January), not
    calendar Q2. Rather than gate on the literal word "fiscal" appearing in
    the release's own text (unreliable -- many non-calendar-fiscal-year
    filers never say it), this function ALWAYS derives the filer's OWN
    fiscal quarter-end date via `fiscal_period_end_dates` and matches by end
    date (wider FISCAL_DERIVED_TOL_DAYS tolerance, since it is a
    month-arithmetic approximation) whenever `fiscal_year_end` is known and
    is not December 31. Only filers with a plain calendar fiscal year (the
    majority) use the exact `frame` field for quarter/year-numbered
    (non-explicit-date) periods."""
    if companyfacts is None:
        return {"status": "no_fact_found", "tag_used": None, "fact": None, "reason": "no_companyfacts_on_file"}
    if period is None or period.get("year") is None:
        return {"status": "no_period", "tag_used": None, "fact": None, "reason": "period_not_parsed"}

    spec = CONCEPTS[concept_key]
    is_instant = concept_key in INSTANT_CONCEPTS
    usgaap = companyfacts.get("facts", {}).get("us-gaap", {})

    use_fiscal_calendar = (
        not period.get("end_date")
        and fiscal_year_end
        and fiscal_year_end != "1231"
    )
    derived_end = None
    if use_fiscal_calendar:
        try:
            ends = fiscal_period_end_dates(fiscal_year_end, period["year"])
            derived_end = ends[period["quarter"]] if period["type"] == "quarter" else ends["FY"]
        except (ValueError, KeyError, TypeError):
            derived_end = None

    for tag in spec["tags"]:
        node = usgaap.get(tag)
        if not node:
            continue
        units = node.get("units", {})
        facts = units.get(spec["unit"], [])
        if not facts:
            continue

        if period.get("end_date"):
            target_end = date_cls.fromisoformat(period["end_date"])
            best = _match_by_end_date(facts, target_end, period["type"], is_instant, END_DATE_TOL_DAYS, release_date_iso)
            if best is not None:
                return {"status": "matched", "tag_used": tag, "fact": best, "match_method": "end_date"}
            continue  # try next tag

        if derived_end is not None:
            best = _match_by_end_date(facts, derived_end, period["type"], is_instant, FISCAL_DERIVED_TOL_DAYS, release_date_iso)
            if best is not None:
                return {"status": "matched", "tag_used": tag, "fact": best,
                        "match_method": f"fiscal_calendar_derived:{derived_end.isoformat()}"}
            continue  # try next tag -- do NOT also try the (known-wrong-quarter) frame for a fiscal-labeled period

        frame = _frame_for(period, concept_key, is_instant)
        if frame is None:
            continue
        cands = [f for f in facts if f.get("frame") == frame]
        best = _pick_best(cands, release_date_iso)
        if best is not None:
            return {"status": "matched", "tag_used": tag, "fact": best, "match_method": "frame:" + frame}

    if not usgaap:
        return {"status": "no_fact_found", "tag_used": None, "fact": None, "reason": "no_us_gaap_facts_on_file"}
    return {"status": "no_fact_found", "tag_used": None, "fact": None, "reason": "no_matching_period_or_tag"}


def compare_value(stated, decimals, unit_mult, xbrl_val, amount_kind):
    """Tolerance per the task spec: rounding to the stated precision, plus
    1% relative for dollar amounts / $0.01 flat for EPS."""
    rounding_tol = 0.5 * (10 ** (-decimals)) * unit_mult
    if amount_kind == "eps":
        tol = rounding_tol + 0.01
    else:
        tol = rounding_tol + 0.01 * abs(xbrl_val)
    diff = abs(stated - xbrl_val)
    return diff <= tol, diff, tol
