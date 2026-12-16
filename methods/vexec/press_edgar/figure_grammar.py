#!/usr/bin/env python3
"""Deterministic grammar: extract stated financial figures + their fiscal
period (+ any stated comparison figure/period) from a press release's OWN
text. No article-side text, no pickup labels -- text in, structured claims
out.

A "figure" dict has:
  concept        one of CONCEPTS keys below
  qualifier      "gaap" | "non-gaap" | None (best-effort GAAP/non-GAAP tag
                 detection from the words immediately preceding the concept
                 mention -- non-GAAP/adjusted/pro-forma/core figures are
                 extracted (SURFACE) but excluded from XBRL comparison,
                 since they are by construction not what the us-gaap
                 taxonomy concept tags)
  value          signed float, in dollars (or dollars/share for EPS)
  raw_text       the matched span, for the audit CSV
  period         dict from `parse_period` or None
  period_relative  True if period was only stated as "a year earlier" etc.
                    (no explicit year token in the PRIMARY figure's own
                    clause -- primary figures always have an explicit period
                    if a period is found; this flag is for comparison
                    figures only)
  is_comparison  True if this is the "compared to $X in ..." half of a claim
  comparison_of  index into the returned list of the figure this one is
                 compared against (primary figures only set is_comparison
                 False and pair_idx points to their own comparison entry,
                 if any)
"""
import re
from datetime import date as date_cls

from dateutil.relativedelta import relativedelta

# --------------------------------------------------------------------------
# amount grammar
# --------------------------------------------------------------------------

UNIT_MULT = {"thousand": 1e3, "million": 1e6, "billion": 1e9}

# three sub-forms of a signed dollar amount:
#   (a) "($84.8) million"      -- whole magnitude in parens, unit outside
#   (b) "$(84.8) million"      -- minus sign inside parens, right after $
#   (c) "$84.8 million" / "$84.8"  -- plain
_AMOUNT_RE = re.compile(
    r"\(\s*\$\s*(?P<a_num>[\d][\d,]*\.?\d*)\s*\)\s*(?P<a_unit>billion|million|thousand)?"
    r"|\$\s*\(\s*(?P<b_num>[\d][\d,]*\.?\d*)\s*\)\s*(?P<b_unit>billion|million|thousand)?"
    r"|\$\s*(?P<c_num>[\d][\d,]*\.?\d*)\s*(?P<c_unit>billion|million|thousand)?",
    re.I,
)
_CENTS_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*cents\b", re.I)


def _decimals(raw):
    raw = raw.strip()
    return len(raw.split(".")[-1]) if "." in raw else 0


def _amount_from_dollar_match(m):
    if m.group("a_num") is not None:
        num, unit, negative = m.group("a_num"), m.group("a_unit"), True
    elif m.group("b_num") is not None:
        num, unit, negative = m.group("b_num"), m.group("b_unit"), True
    else:
        num, unit, negative = m.group("c_num"), m.group("c_unit"), False
    mult = UNIT_MULT.get((unit or "").lower(), 1.0)
    val = float(num.replace(",", "")) * mult
    return {
        "value": -val if negative else val, "raw": m.group(0).strip(),
        "unit": unit, "decimals": _decimals(num), "unit_mult": mult,
        "negative_paren": negative, "span": m.span(),
    }


def find_first_amount(segment, allow_cents=False, require_unit=False):
    """First signed dollar amount in `segment` (searched left to right),
    or None. Returns dict(value, raw, unit, decimals, negative_paren).

    require_unit=True skips any bare "$N,NNN" dollar match with NO
    billion/million/thousand unit word attached, and keeps scanning for the
    next candidate instead. This exists because financial-summary TABLES
    dumped into plain text (e.g. "Revenue $2,004 $2,232 ...") state figures
    in an implied unit (usually "$ in millions") declared once in a table
    HEADER well outside any given cell's own local text window -- a bare
    "$2,004" next to a revenue/net-income/operating-income/cash label is
    genuinely ambiguous between literal dollars and thousands/millions, and
    reading it as literal dollars produces a spurious ~1000x-scale
    "mismatch" against XBRL. Prose sentences in this corpus (as opposed to
    tables) essentially always spell the unit out ("$2.00 billion"), so this
    restriction costs little real recall for the amount-type concepts it is
    applied to, and is NOT applied to EPS (an EPS figure is unitless-dollars
    by convention, never "in millions")."""
    if not require_unit:
        m = _AMOUNT_RE.search(segment)
        cm = _CENTS_RE.search(segment) if allow_cents else None
        if m and (not cm or m.start() <= cm.start()):
            return _amount_from_dollar_match(m)
        if cm:
            val = float(cm.group(1)) / 100.0
            return {
                "value": val, "raw": cm.group(0), "unit": "cents",
                "decimals": _decimals(cm.group(1)) + 2, "unit_mult": 0.01,
                "negative_paren": False, "span": cm.span(),
            }
        return None

    for m in _AMOUNT_RE.finditer(segment):
        unit = m.group("a_unit") or m.group("b_unit") or m.group("c_unit")
        if unit is not None:
            return _amount_from_dollar_match(m)
    return None


# --------------------------------------------------------------------------
# period grammar
# --------------------------------------------------------------------------

_QWORD = {"first": 1, "second": 2, "third": 3, "fourth": 4}
_MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
    "august": 8, "aug": 8, "september": 9, "sept": 9, "sep": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
}
_DATE_RE = r"(?P<mon>[A-Za-z]+)\.?\s+(?P<day>\d{1,2}),?\s+(?P<year>\d{4})"

_QTR_ENDED_WORD_RE = re.compile(
    rf"(?P<qw>first|second|third|fourth)[\s-]+quarter\s+ended\s+{_DATE_RE}", re.I
)
_QTR_ENDED_ABBR_RE = re.compile(rf"Q(?P<qn>[1-4])\s+ended\s+{_DATE_RE}", re.I)
_QTR_ENDED_BARE_RE = re.compile(rf"quarter\s+ended\s+{_DATE_RE}", re.I)
_YEAR_ENDED_RE = re.compile(rf"(?:fiscal\s+year|full[\s-]?year|year)\s+ended\s+{_DATE_RE}", re.I)

_QTR_OF_YEAR_WORD_RE = re.compile(
    r"(?P<qw>first|second|third|fourth)[\s-]+quarter(?:\s+of)?\s+(?:fiscal\s+(?:year\s+)?)?(?P<year>\d{4})", re.I
)
_QTR_OF_YEAR_ABBR_RE = re.compile(r"\bQ(?P<qn>[1-4])[\s,]+(?:of\s+)?(?:FY\s*)?(?P<year>\d{4})\b", re.I)
_FULL_YEAR_RE = re.compile(r"(?:full[\s-]?year|fiscal\s+year|full-year)\s+(?:results\s+for\s+)?(?P<year>\d{4})", re.I)
_FOR_ALL_OF_RE = re.compile(r"for\s+all\s+of\s+(?P<year>\d{4})", re.I)

_RELATIVE_RE = re.compile(
    r"a\s+year\s+(?:earlier|ago)|year-ago|prior[\s-]year\s+period|prior\s+year(?!\W*\d)|same\s+period\s+(?:last|a)\s+year",
    re.I,
)


def _parse_date(mon_raw, day_raw, year_raw):
    mon = _MONTHS.get(mon_raw.rstrip(".").lower())
    if mon is None:
        return None
    try:
        return date_cls(int(year_raw), mon, int(day_raw))
    except ValueError:
        return None


def parse_period(segment):
    """Best-effort parse of ONE fiscal period expression in `segment`.
    Tries explicit-end-date forms first (most reliable / most externally
    checkable), then quarter+year, then full-year. Returns None if nothing
    matches a recognized deterministic form."""
    for pat, has_q in ((_QTR_ENDED_WORD_RE, "word"), (_QTR_ENDED_ABBR_RE, "abbr")):
        m = pat.search(segment)
        if m:
            d = _parse_date(m.group("mon"), m.group("day"), m.group("year"))
            if d is not None:
                q = _QWORD[m.group("qw").lower()] if has_q == "word" else int(m.group("qn"))
                return {"type": "quarter", "quarter": q, "year": d.year, "end_date": d.isoformat(),
                        "raw": m.group(0), "span": m.span()}
    m = _YEAR_ENDED_RE.search(segment)
    if m:
        d = _parse_date(m.group("mon"), m.group("day"), m.group("year"))
        if d is not None:
            return {"type": "annual", "quarter": None, "year": d.year, "end_date": d.isoformat(),
                    "raw": m.group(0), "span": m.span()}
    m = _QTR_ENDED_BARE_RE.search(segment)
    if m:
        d = _parse_date(m.group("mon"), m.group("day"), m.group("year"))
        if d is not None:
            return {"type": "quarter", "quarter": None, "year": d.year, "end_date": d.isoformat(),
                    "raw": m.group(0), "span": m.span()}
    m = _QTR_OF_YEAR_WORD_RE.search(segment)
    if m:
        return {"type": "quarter", "quarter": _QWORD[m.group("qw").lower()], "year": int(m.group("year")),
                "end_date": None, "raw": m.group(0), "span": m.span()}
    m = _QTR_OF_YEAR_ABBR_RE.search(segment)
    if m:
        return {"type": "quarter", "quarter": int(m.group("qn")), "year": int(m.group("year")),
                "end_date": None, "raw": m.group(0), "span": m.span()}
    for pat in (_FULL_YEAR_RE, _FOR_ALL_OF_RE):
        m = pat.search(segment)
        if m:
            return {"type": "annual", "quarter": None, "year": int(m.group("year")),
                    "end_date": None, "raw": m.group(0), "span": m.span()}
    return None


def parse_relative_marker(segment):
    m = _RELATIVE_RE.search(segment)
    return m.group(0) if m else None


def relative_period(primary_period):
    """"a year earlier"/"prior-year period" etc, with no explicit year token
    of its own.

    When the PRIMARY had an explicit stated end date ("quarter ended
    October 30, 2016"), the comparison end date is computed directly as
    (primary end date - 1 year) -- exact, and sidesteps a real ambiguity:
    a quarter's END DATE's calendar year is NOT the same thing as a
    non-calendar-fiscal-year filer's OWN fiscal-year LABEL (NVIDIA's
    "third quarter ended October 30, 2016" is labeled "fiscal 2017" by
    NVIDIA itself, i.e. calendar-year-of-end-date = fiscal-label - 1 for
    any quarter that isn't the fiscal-year-end quarter). Deriving the
    comparison via "primary_period['year'] - 1" would silently reuse
    whichever of those two DIFFERENT year conventions the primary happened
    to carry, which is only consistent for headline/frame-derived periods
    (where 'year' is always the AS-STATED label) -- not for explicit-end-
    date periods (where 'year' is the end date's calendar year). Computing
    from the actual end date avoids the ambiguity entirely.

    Otherwise (no explicit end date -- 'year' is consistently the AS-STATED
    label, whichever convention that was), same period TYPE and quarter,
    year - 1."""
    if primary_period is None:
        return None
    if primary_period.get("end_date"):
        prim_end = date_cls.fromisoformat(primary_period["end_date"])
        comp_end = prim_end - relativedelta(years=1)
        return {"type": primary_period["type"], "quarter": primary_period["quarter"],
                "year": comp_end.year, "end_date": comp_end.isoformat(),
                "raw": "(relative, derived from primary end date)", "span": None}
    return {"type": primary_period["type"], "quarter": primary_period["quarter"],
            "year": primary_period["year"] - 1, "end_date": None,
            "raw": "(relative)", "span": None}


# --------------------------------------------------------------------------
# concept grammar
# --------------------------------------------------------------------------

CONCEPTS = {
    "revenue": {
        "pattern": re.compile(r"(?<!internal )(?:total\s+)?(?:net\s+)?(?:revenues?|net\s+sales)\b", re.I),
        "tags": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet"],
        "unit": "USD", "amount_kind": "amount",
    },
    "net_income": {
        "pattern": re.compile(r"net\s+(?:income|loss)\b(?!\s+per\s+(?:diluted\s+|basic\s+)?share)", re.I),
        "tags": ["NetIncomeLoss"], "unit": "USD", "amount_kind": "amount",
    },
    "operating_income": {
        "pattern": re.compile(r"operating\s+(?:income|loss)\b", re.I),
        "tags": ["OperatingIncomeLoss"], "unit": "USD", "amount_kind": "amount",
    },
    "eps_diluted": {
        "pattern": re.compile(
            r"(?:diluted\s+earnings?\s+per\s+share|earnings?\s+per\s+diluted\s+share|"
            r"per\s+diluted\s+share|diluted\s+eps|net\s+(?:income|loss)\s+per\s+diluted\s+share)", re.I
        ),
        "tags": ["EarningsPerShareDiluted"], "unit": "USD/shares", "amount_kind": "eps",
    },
    "eps_basic": {
        "pattern": re.compile(
            r"(?:basic\s+earnings?\s+per\s+share|earnings?\s+per\s+basic\s+share|"
            r"per\s+basic\s+share|basic\s+eps|net\s+(?:income|loss)\s+per\s+basic\s+share)", re.I
        ),
        "tags": ["EarningsPerShareBasic"], "unit": "USD/shares", "amount_kind": "eps",
    },
    "eps_unspecified": {
        # "net loss per share"/"earnings per share"/bare "EPS" with NO stated
        # basis -- common when diluted==basic (e.g. a net loss makes
        # potentially-dilutive securities anti-dilutive, so many issuers just
        # say "loss per share"). Tries the diluted tag, falls back to basic.
        "pattern": re.compile(
            r"(?<!diluted )(?<!basic )(?:net\s+(?:income|loss)\s+per\s+share\b|earnings?\s+per\s+share\b|\beps\b)",
            re.I,
        ),
        "tags": ["EarningsPerShareDiluted", "EarningsPerShareBasic"], "unit": "USD/shares", "amount_kind": "eps",
    },
    "cash": {
        "pattern": re.compile(r"cash\s+and\s+(?:cash\s+)?equivalents\b", re.I),
        "tags": ["CashAndCashEquivalentsAtCarryingValue"], "unit": "USD", "amount_kind": "amount",
    },
}

_QUALIFIER_RE = re.compile(r"\b(non-gaap|non gaap|adjusted|pro\s*forma|core)\b", re.I)
_GAAP_RE = re.compile(r"\bgaap\b", re.I)
_FORWARD_LOOKING_RE = re.compile(
    r"\b(outlook|guidance|expect(?:s|ed|ation)?|anticipat(?:es?|ed|ion)|project(?:s|ed|ion)?|"
    r"forecast(?:s|ed)?|targets?|is\s+expected\s+to|are\s+expected\s+to|plans?\s+to)\b", re.I
)
FORWARD_LOOKING_LOOKBACK = 55
_COMPARISON_MARKER_RE = re.compile(
    r"compared\s+(?:with|to)|versus|\bvs\.?\b|"
    r"(?:up|down|increased?|decreased?|rose|fell|grew|declined|jumped|dropped)\s+[\d.,]+\s*(?:percent|%)\s+from",
    re.I,
)

PRIMARY_WINDOW = 220
COMPARISON_WINDOW = 220
QUALIFIER_LOOKBACK = 40
BACKWARD_PERIOD_WINDOW = 90
HEADLINE_WINDOW = 600
EARNINGS_CONTEXT_WINDOW = 800

_EARNINGS_RELEASE_HALLMARK_RE = re.compile(
    r"\breports?\b[^.]{0,80}\b(results|earnings|sales and earnings)\b|"
    r"\bfinancial results\b|\bquarterly results\b|"
    r"\bannounces?\b[^.]{0,80}\b(financial\s+results|quarterly\s+results)\b|"
    r"\b(results|earnings)\s+for\s+the\s+(first|second|third|fourth)\s+quarter\b",
    re.I,
)


def is_earnings_release_context(text):
    """True if the release's own headline/lead (first EARNINGS_CONTEXT_WINDOW
    chars) reads as an actual financial-results announcement ("X Reports
    First Quarter ... Results", "X Announces Financial Results for ...").
    Used as a release-level gate on XBRL comparison: a company's ticker can
    appear in a press release that is NOT about its own reported financial
    performance at all (a product/partnership announcement, a regulatory
    consent-order notice, ...), in which case a bare "revenue"/"net income"
    mention nearby is very often describing something else entirely (a
    market-size stat, a settlement amount, another company's figures) and
    comparing it against this company's OWN XBRL facts produces a spurious
    'mismatch' rather than a real verifiability finding. Figures in a
    release that fails this gate are still counted as SURFACE
    (n_stated_figures) but are excluded from XBRL comparison."""
    if not isinstance(text, str):
        return False
    return bool(_EARNINGS_RELEASE_HALLMARK_RE.search(text[:EARNINGS_CONTEXT_WINDOW]))


def _qualifier_for(text, concept_start):
    before = text[max(0, concept_start - QUALIFIER_LOOKBACK):concept_start]
    if _QUALIFIER_RE.search(before):
        return "non-gaap"
    if _GAAP_RE.search(before):
        return "gaap"
    return None


def _is_forward_looking(text, concept_start, between_concept_and_amount):
    """True if this figure looks like FORWARD guidance/a forecast rather
    than a reported actual (e.g. "NVIDIA's outlook for the fourth quarter
    ... Revenue is expected to be $2.10 billion") -- checked (a) in a
    lookback window before the concept mention (catches an "outlook"/
    "guidance" header preceding the sentence) and (b) in the clause between
    the concept word and its amount (catches "is expected to be $X" inline).
    Comparing a forecast against the ACTUAL subsequently-filed XBRL result
    is not a verifiability check (they are legitimately different numbers
    by construction), so guidance figures are extracted (SURFACE) but
    excluded from XBRL comparison."""
    before = text[max(0, concept_start - FORWARD_LOOKING_LOOKBACK):concept_start]
    return bool(_FORWARD_LOOKING_RE.search(before) or _FORWARD_LOOKING_RE.search(between_concept_and_amount))


def extract_figures(text):
    """Returns a list of figure dicts (see module docstring). Deterministic,
    reads ONLY `text` (the release's own body).

    Period resolution for a given concept mention, in priority order:
      1. forward-scan within the mention's own primary clause (up to the
         first comparison marker, or PRIMARY_WINDOW chars)
      2. backward-scan the BACKWARD_PERIOD_WINDOW chars immediately before
         the mention (covers "the fourth-quarter 2022 GAAP operating loss
         was ...", where the period precedes the concept word)
      3. release "headline" period -- parse_period applied to the first
         HEADLINE_WINDOW chars of the release (most releases open with
         "... Reports Fourth Quarter and Full Year 2022 Results" or similar)
         used as a last-resort default ONLY when (1)+(2) found nothing, on
         the (documented, imperfect) assumption that a release stating a
         figure with no local period is describing the period announced in
         its own headline.
    A concept mention whose OWN local search (1)+(2) already produced a
    period is never overridden by the headline default; the headline is
    used only to fill genuine gaps.

    Overlap handling: a "compared to $Y in <period>" comparison clause
    trailing one concept mention often itself contains the SAME wording the
    next `pattern.finditer` occurrence of that concept would independently
    re-anchor on (e.g. "... operating loss was ($84.8) million, compared
    with ... operating loss of ($44.9) million in Q4 2021" -- "operating
    loss" appears twice, the second time INSIDE the first mention's own
    comparison clause). `consumed_until` tracks the character offset through
    which a concept's finditer results are already accounted for, per
    concept, so the second occurrence is skipped rather than double-counted
    as a fresh primary figure.
    """
    if not isinstance(text, str) or not text:
        return []
    headline_period = parse_period(text[:HEADLINE_WINDOW])
    figures = []
    for concept, spec in CONCEPTS.items():
        allow_cents = spec["amount_kind"] == "eps"
        require_unit = spec["amount_kind"] == "amount"
        eps_max_plausible = 100.0
        consumed_until = -1
        for cm in spec["pattern"].finditer(text):
            if cm.start() < consumed_until:
                continue
            window = text[cm.end(): cm.end() + PRIMARY_WINDOW + COMPARISON_WINDOW]
            marker = _COMPARISON_MARKER_RE.search(window)
            primary_seg = window[: marker.start()] if marker else window[:PRIMARY_WINDOW]
            amt = find_first_amount(primary_seg, allow_cents=allow_cents, require_unit=require_unit)
            if amt is not None and not require_unit and abs(amt["value"]) > eps_max_plausible:
                amt = None  # implausible EPS magnitude -- almost always a table-row bleed-through
            if amt is None:
                consumed_until = max(consumed_until, cm.end())
                continue

            period = parse_period(primary_seg)
            period_source = "local_forward" if period else None
            if period is None:
                backward_seg = text[max(0, cm.start() - BACKWARD_PERIOD_WINDOW): cm.start()]
                period = parse_period(backward_seg)
                period_source = "local_backward" if period else None
            if period is None and headline_period is not None:
                period = dict(headline_period)
                period_source = "headline_default"

            qualifier = _qualifier_for(text, cm.start())
            is_forward = _is_forward_looking(text, cm.start(), primary_seg[: amt["span"][0]])
            is_loss = bool(re.search(r"loss", cm.group(0), re.I))
            value = -abs(amt["value"]) if is_loss else amt["value"]
            fig = {
                "concept": concept, "qualifier": qualifier, "is_guidance": is_forward,
                "value": value, "raw_text": (cm.group(0) + " ... " + amt["raw"]).strip(),
                "decimals": amt["decimals"], "unit_mult": amt["unit_mult"],
                "period": period, "period_source": period_source, "is_comparison": False,
                "context_start": cm.start(),
            }
            figures.append(fig)
            consumed_until = max(consumed_until, cm.end() + amt["span"][1])

            if marker is not None:
                comp_seg = window[marker.end(): marker.end() + COMPARISON_WINDOW]
                comp_amt = find_first_amount(comp_seg, allow_cents=allow_cents, require_unit=require_unit)
                if comp_amt is not None and not require_unit and abs(comp_amt["value"]) > eps_max_plausible:
                    comp_amt = None
                if comp_amt is not None:
                    comp_period = parse_period(comp_seg)
                    comp_period_source = "local_forward" if comp_period else None
                    relative_marker = None
                    if comp_period is None:
                        relative_marker = parse_relative_marker(comp_seg) or parse_relative_marker(marker.group(0))
                        if relative_marker:
                            comp_period = relative_period(period)
                            comp_period_source = "relative_to_primary"
                    # Sign of the COMPARISON figure: read its OWN local clause
                    # first ("compared with first-quarter 2015 EARNINGS of
                    # $272 million" -- a swing from loss to profit between
                    # periods is common and must not just inherit the
                    # primary's sign). Only fall back to the primary's sign
                    # when the comparison clause states neither word.
                    comp_clause = comp_seg[:comp_amt["span"][0]]
                    if re.search(r"\b(loss|deficit|decline)\b", comp_clause, re.I):
                        is_loss_c = True
                    elif re.search(r"\b(income|earnings|profit|gain)\b", comp_clause, re.I):
                        is_loss_c = False
                    else:
                        is_loss_c = is_loss
                    comp_value = -abs(comp_amt["value"]) if is_loss_c else comp_amt["value"]
                    is_forward_c = is_forward or bool(_FORWARD_LOOKING_RE.search(comp_seg[:comp_amt["span"][0]]))
                    figures.append({
                        "concept": concept, "qualifier": qualifier, "is_guidance": is_forward_c,
                        "value": comp_value, "raw_text": ("(cmp) " + marker.group(0) + " ... " + comp_amt["raw"]).strip(),
                        "decimals": comp_amt["decimals"], "unit_mult": comp_amt["unit_mult"],
                        "period": comp_period, "period_source": comp_period_source, "is_comparison": True,
                        "period_relative": relative_marker is not None,
                        "context_start": cm.start(),
                    })
                    consumed_until = max(consumed_until, cm.end() + marker.end() + comp_amt["span"][1])
    return figures
