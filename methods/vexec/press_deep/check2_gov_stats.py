#!/usr/bin/env python3
"""CHECK 2 -- government-statistic linking (EXEC, external).

Extracts, from a release's OWN text, claims that cite a BLS national
statistic (unemployment rate, CPI/inflation, payroll jobs change, average
hourly earnings) or a BLS state unemployment rate, each tied to a stated
period (an explicit inline "in <Month> <Year>" / "<Quarter> <Year>", or --
for the BLS-authored releases carried verbatim in this corpus, see
notes/2026-09-11__vexec_press_deep.md -- the release's own ALL-CAPS
headline period, e.g. "THE EMPLOYMENT SITUATION -- JULY 2012"). Reference
values are looked up separately (bls_client.py / census_client.py) and
compared in build_features.py, rounding-tolerant.

Census population / median-household-income claims are extracted too, but
(per exploration of this corpus, documented in the notes) essentially never
occur in a checkable form -- most "population of N" mentions in this
population are NOT sourced to the Census Bureau with a stated period (an
IoT device count, a hospital's patient catchment, a registered-patient
count). The extractor is still implemented, in case a future population
draw has more.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from us_states import STATE_FIPS, STATE_NAMES  # noqa: E402

_MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
}
_MONTH_RE = "|".join(_MONTHS.keys())
_QWORD = {"first": 1, "second": 2, "third": 3, "fourth": 4}

# --------------------------------------------------------------------------
# headline period (BLS's own releases restate their reference month/quarter
# in an ALL-CAPS title near the very start of the text)
# --------------------------------------------------------------------------

_HEADLINE_MONTH_YEAR_RE = re.compile(rf"\b({_MONTH_RE})\s+(\d{{4}})\b", re.I)
_HEADLINE_QUARTER_YEAR_RE = re.compile(r"\b(first|second|third|fourth)\s+quarter\s+(\d{4})\b", re.I)
_HEADLINE_BARE_YEAR_RE = re.compile(r"[-–—]{1,2}\s*(\d{4})\b")


def extract_headline_period(text):
    head = text[:300]
    m_q = _HEADLINE_QUARTER_YEAR_RE.search(head)
    m_my = _HEADLINE_MONTH_YEAR_RE.search(head)
    # prefer whichever appears first in the header
    candidates = []
    if m_q:
        candidates.append((m_q.start(), {"year": int(m_q.group(2)), "month": None,
                                          "quarter": _QWORD[m_q.group(1).lower()], "raw": m_q.group(0)}))
    if m_my:
        candidates.append((m_my.start(), {"year": int(m_my.group(2)), "month": _MONTHS[m_my.group(1).lower()],
                                           "quarter": None, "raw": m_my.group(0)}))
    if candidates:
        candidates.sort(key=lambda c: c[0])
        return candidates[0][1]
    # last resort: a bare "TITLE--YYYY" headline (e.g. "CONSUMER EXPENDITURES--2018"),
    # used only for annual-figure claim types (cpi_yoy) -- see build_features.py.
    m_y = _HEADLINE_BARE_YEAR_RE.search(head)
    if m_y:
        return {"year": int(m_y.group(1)), "month": None, "quarter": None, "raw": m_y.group(0)}
    return None


# --------------------------------------------------------------------------
# inline period near a claim
# --------------------------------------------------------------------------

_INLINE_MONTH_YEAR_RE = re.compile(rf"\bin\s+({_MONTH_RE})\s+(\d{{4}})\b", re.I)
_INLINE_BARE_MONTH_YEAR_RE = re.compile(rf"\b({_MONTH_RE})\s+(\d{{4}})\b", re.I)


def _find_inline_period(window):
    m = _INLINE_MONTH_YEAR_RE.search(window)
    if m:
        return {"year": int(m.group(2)), "month": _MONTHS[m.group(1).lower()], "quarter": None, "raw": m.group(0)}
    m = _INLINE_BARE_MONTH_YEAR_RE.search(window)
    if m:
        return {"year": int(m.group(2)), "month": _MONTHS[m.group(1).lower()], "quarter": None, "raw": m.group(0)}
    return None


def _period_for_claim(text, span, headline_period, search_radius=90):
    """Priority: inline_backward (a period stated immediately before the
    claim, in the same clause -- reliable) > the release's own headline
    period (reliable for the BLS-authored releases in this corpus) >
    inline_forward (LEAST reliable -- verified against a real false
    positive during development: "The national unemployment rate remained
    at 3.6 percent but was 2.2 percentage points lower than in May 2021"
    is the MAY-2022-headlined release's own 3.6% national figure, but a
    naive forward scan grabs "May 2021" from the unrelated comparison
    clause that follows)."""
    bwd = text[max(0, span[0] - search_radius):span[0]]
    p = _find_inline_period(bwd)
    if p:
        return p, "inline_backward"
    if headline_period is not None:
        return headline_period, "headline"
    fwd = text[span[1]:span[1] + search_radius]
    p = _find_inline_period(fwd)
    if p:
        return p, "inline_forward"
    return None, None


# --------------------------------------------------------------------------
# claim type 1: unemployment rate (national or state)
# --------------------------------------------------------------------------

_STATE_ALT = "|".join(s.title() for s in STATE_NAMES)
_STATE_BEFORE_RE = re.compile(rf"\b({_STATE_ALT})['’]s\s+(?:seasonally\s+adjusted\s+)?unemployment\s+rate", re.I)
_UNRATE_ANCHOR_RE = re.compile(r"unemployment\s+rates?\b", re.I)
_PCT_RE = re.compile(r"(\d{1,2}\.\d)\s*(?:percent(?!\w)|%)", re.I)
# a demographic/industry-group breakout ("unemployment rate for Hispanics
# (10.3 percent)", "...for teenagers declined to...", "...for adult men
# (3.8 percent)") is a DIFFERENT BLS series than the single headline
# national rate (LNS14000000) -- comparing it to the national series would
# be a category error, not a real mismatch, so these are excluded here
# rather than mis-checked against the wrong reference.
_DEMOGRAPHIC_QUALIFIER_RE = re.compile(
    r"^\s*(?:for|among)\s+(?:the\s+)?(?:teenagers|adult\s+men|adult\s+women|whites|blacks|"
    r"asians|hispanics|african\s+americans|black|white|men|women|youth)\b", re.I,
)
_RANGE_QUALIFIER_RE = re.compile(r"^\s*(?:has\s+)?ranged\s+from\b", re.I)
_NATIONAL_QUALIFIER_RE = re.compile(r"\b(?:national|U\.?S\.?|the\s+nation'?s?)\s*$", re.I)


_MULTI_STATE_RELEASE_RE = re.compile(r"STATE\s+EMPLOYMENT\s+AND\s+UNEMPLOYMENT", re.I)


def extract_unemployment_rate_claims(text, headline_period):
    out = []
    is_multi_state_release = bool(_MULTI_STATE_RELEASE_RE.search(text[:80]))
    for m in _UNRATE_ANCHOR_RE.finditer(text):
        state = None
        sm = _STATE_BEFORE_RE.search(text[max(0, m.start() - 40):m.end()])
        if sm:
            state = sm.group(1).lower()
        window_fwd = text[m.end():m.end() + 70]
        if _DEMOGRAPHIC_QUALIFIER_RE.search(window_fwd) or _RANGE_QUALIFIER_RE.search(window_fwd):
            continue  # a demographic-group breakout (a DIFFERENT BLS series) or a
            # multi-month "ranged from X to Y" claim -- neither is a single
            # period's LEVEL, so neither is checkable against one series/period.
        pm = _PCT_RE.search(window_fwd)
        if pm is None:
            continue
        if state is None and is_multi_state_release:
            # In a "STATE EMPLOYMENT AND UNEMPLOYMENT" release a bare
            # "unemployment rate, 5.4 percent" can be a NAMED STATE's rate
            # (e.g. "Nevada had the highest rate, 5.4 percent") stated in a
            # phrasing our state-possessive pattern does not catch --
            # verified against a real false positive during development
            # (Nevada's 5.4% got read as the June-2023 NATIONAL rate). Only
            # in THIS release type, require an explicit "national"/"U.S."
            # qualifier immediately before the anchor for the NATIONAL
            # bucket -- "THE EMPLOYMENT SITUATION" releases use a bare
            # "the unemployment rate was..." for the national figure by
            # BLS's own consistent style and must NOT be excluded here.
            if not _NATIONAL_QUALIFIER_RE.search(text[max(0, m.start() - 20):m.start()]):
                continue
        period, source = _period_for_claim(text, m.span(), headline_period)
        if period is None:
            continue
        out.append({
            "stat_type": "unemployment_rate_state" if state else "unemployment_rate",
            "state": state, "value": float(pm.group(1)), "period": period, "period_source": source,
            "raw": text[m.start():m.end() + pm.end()], "span": m.span(),
        })
    return out


# --------------------------------------------------------------------------
# claim type 2: nonfarm payroll employment CHANGE
# --------------------------------------------------------------------------

_PAYROLL_ANCHOR_RE = re.compile(
    r"(?:total\s+)?nonfarm\s+payroll\s+employment\s+"
    r"(rose|increased|added|grew|fell|declined|decreased)\s+by\s+([\d,]+)", re.I,
)
_NEG_VERBS = {"fell", "declined", "decreased"}


def extract_payroll_change_claims(text, headline_period):
    out = []
    for m in _PAYROLL_ANCHOR_RE.finditer(text):
        verb, num_raw = m.groups()
        val = float(num_raw.replace(",", ""))
        if verb.lower() in _NEG_VERBS:
            val = -val
        period, source = _period_for_claim(text, m.span(), headline_period)
        if period is None or period.get("month") is None:
            continue  # month-over-month change needs a specific month, not just a year/quarter
        out.append({
            "stat_type": "payroll_change", "value": val, "period": period, "period_source": source,
            "raw": m.group(0), "span": m.span(),
        })
    return out


# --------------------------------------------------------------------------
# claim type 3: average hourly earnings (LEVEL, "... to $23.52")
# --------------------------------------------------------------------------

_AHE_ANCHOR_RE = re.compile(
    r"average\s+hourly\s+earnings\s+for\s+all\s+employees[^.$]{0,60}?\bto\s+\$(\d+\.\d{2})\b", re.I,
)


def extract_avg_hourly_earnings_claims(text, headline_period):
    out = []
    for m in _AHE_ANCHOR_RE.finditer(text):
        period, source = _period_for_claim(text, m.span(), headline_period)
        if period is None or period.get("month") is None:
            continue
        out.append({
            "stat_type": "avg_hourly_earnings", "value": float(m.group(1)), "period": period,
            "period_source": source, "raw": m.group(0), "span": m.span(),
        })
    return out


# --------------------------------------------------------------------------
# claim type 4: CPI-U year-over-year percent change
# --------------------------------------------------------------------------

_CPI_ANCHOR_RE = re.compile(
    r"Consumer\s+Price\s+Index(?:\s+for\s+All\s+Urban\s+Consumers)?\s*(?:\(CPI-?U\))?", re.I,
)
_CPI_PCT_FWD_RE = re.compile(
    r"[^.]{0,50}?(rose|increased|gained|climbed|fell|declined|decreased)\s+([\d]+\.\d)\s*percent(?!\w)", re.I,
)


def extract_cpi_yoy_claims(text, headline_period):
    out = []
    for m in _CPI_ANCHOR_RE.finditer(text):
        window_fwd = text[m.end():m.end() + 60]
        pm = _CPI_PCT_FWD_RE.match(window_fwd)
        if pm is None:
            continue
        verb, num_raw = pm.groups()
        val = float(num_raw)
        if verb.lower() in _NEG_VERBS:
            val = -val
        period, source = _period_for_claim(text, m.span(), headline_period)
        if period is None:
            continue  # month, quarter, OR a bare year (annual) are all usable -- see xref lookup
        out.append({
            "stat_type": "cpi_yoy", "value": val, "period": period, "period_source": source,
            "raw": (m.group(0) + window_fwd[:pm.end()]).strip(), "span": m.span(),
        })
    return out


# --------------------------------------------------------------------------
# claim type 5: Census population / median household income
# --------------------------------------------------------------------------

_CENSUS_POP_RE = re.compile(
    r"(?:U\.?S\.?\s+)?Census\s+Bureau[^.]{0,120}?population\s+of\s+(?:approximately\s+|about\s+)?([\d][\d,]*\.?\d*)\s*(million)?",
    re.I,
)
_CENSUS_MHI_RE = re.compile(
    r"median\s+household\s+income[^.]{0,60}?\$([\d][\d,]*)", re.I,
)


def extract_census_claims(text, headline_period):
    out = []
    for m in _CENSUS_POP_RE.finditer(text):
        mult = 1e6 if m.group(2) else 1.0
        val = float(m.group(1).replace(",", "")) * mult
        period, source = _period_for_claim(text, m.span(), headline_period, search_radius=140)
        out.append({
            "stat_type": "census_population", "value": val, "period": period, "period_source": source,
            "raw": m.group(0), "span": m.span(),
        })
    for m in _CENSUS_MHI_RE.finditer(text):
        val = float(m.group(1).replace(",", ""))
        period, source = _period_for_claim(text, m.span(), headline_period, search_radius=140)
        out.append({
            "stat_type": "census_median_household_income", "value": val, "period": period,
            "period_source": source, "raw": m.group(0), "span": m.span(),
        })
    return out


def extract_all_claims(text):
    headline_period = extract_headline_period(text)
    claims = []
    claims += extract_unemployment_rate_claims(text, headline_period)
    claims += extract_payroll_change_claims(text, headline_period)
    claims += extract_avg_hourly_earnings_claims(text, headline_period)
    claims += extract_cpi_yoy_claims(text, headline_period)
    claims += extract_census_claims(text, headline_period)
    return claims, headline_period
