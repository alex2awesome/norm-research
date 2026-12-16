#!/usr/bin/env python3
"""Deterministic V-exec checks for the press-release ("press_verdict" /
editorial-pickup) cell.

Every function here looks ONLY at a single release's own text plus its own
metadata (release date, issuing-organization/group tag). Nothing here ever
touches the news articles that covered a release, pickup counts, or the
judgement/label column -- using article-side information would be label
leakage for a cell whose label IS whether the release got picked up.

Per the reviewers' definition, a V-exec (executable) check is a deterministic
PROCEDURE that certifies a stated property of the release; a text statistic
(length, structure, readability, regex-presence-only) is SURFACE, not EXEC.
Below, every extraction step that only counts matches is SURFACE; every step
that runs an arithmetic/date/format identity check on the extracted content
is EXEC. Each function returns a dict of per-release outputs plus a
`claims` list (for debugging/inspection) that is not itself saved to the
features parquet.
"""
import re
from datetime import date as date_cls

from dateutil import parser as dtparser

# --------------------------------------------------------------------------
# shared helpers
# --------------------------------------------------------------------------

def _num(s):
    return float(s.replace(",", ""))


def _decimals(s):
    s = s.strip()
    if "." in s:
        return len(s.split(".")[-1])
    return 0


UNIT_MULT = {None: 1.0, "": 1.0, "thousand": 1e3, "million": 1e6, "billion": 1e9}


def _unit_mult(u):
    if u is None:
        return 1.0
    return UNIT_MULT.get(u.lower(), 1.0)


def _is_bare_year(raw):
    """True if `raw` (the exact matched digit string) looks like a bare
    4-digit calendar year with no thousands separator/decimal -- used to
    guard against reading 'grew 58% from 2007 to 2018' as if 2007->2018
    were a value pair (it is a time span, not a checkable value change)."""
    s = raw.strip().rstrip(",")
    return bool(re.fullmatch(r"(19|20)\d{2}", s))


# --------------------------------------------------------------------------
# (a) arithmetic_consistency
# --------------------------------------------------------------------------

_OF_PCT_PAREN = re.compile(
    r"\b([\d][\d,]*\.?\d*)\s+(?:out\s+)?of\s+(?:the\s+)?([\d][\d,]*\.?\d*)\s*\(\s*([\d]+\.?\d*)\s*%\s*\)"
)
_OF_PCT_OR = re.compile(
    r"\b([\d][\d,]*\.?\d*)\s+(?:out\s+)?of\s+(?:the\s+)?([\d][\d,]*\.?\d*)\s*,\s*or\s+([\d]+\.?\d*)\s*(?:%|percent)",
    re.I,
)
_FROM_TO_PCT = re.compile(
    r"from\s+\$?([\d][\d,]*\.?\d*)\s*(million|billion|thousand)?\s+to\s+\$?([\d][\d,]*\.?\d*)\s*(million|billion|thousand)?"
    r",?\s+an?\s+([\d][\d,]*\.?\d*)\s*%\s+(increase|decrease|decline|drop|rise|gain|growth)",
    re.I,
)
_VERB_PCT_FROM_TO = re.compile(
    r"\b(up|down|rose|fell|grew|declined|increased|decreased|jumped|surged|dropped|climbed)\s+"
    r"([\d][\d,]*\.?\d*)\s*%\s+from\s+\$?([\d][\d,]*\.?\d*)\s*(million|billion|thousand)?\s+to\s+"
    r"\$?([\d][\d,]*\.?\d*)\s*(million|billion|thousand)?",
    re.I,
)
_POS_VERBS = {"up", "rose", "grew", "increased", "jumped", "surged", "climbed", "increase", "rise", "gain", "growth"}
_NEG_VERBS = {"down", "fell", "declined", "decreased", "dropped", "decrease", "decline", "drop"}

_VERB_PCT_TO_FROM = re.compile(
    r"\b(increased|decreased|rose|fell|grew|declined|jumped|dropped|climbed|surged)\s+"
    r"([\d][\d,]*\.?\d*)\s*%\s+to\s+\$?([\d][\d,]*\.?\d*)\s*(million|billion|thousand)?\s+from\s+"
    r"\$?([\d][\d,]*\.?\d*)\s*(million|billion|thousand)?",
    re.I,
)

_TOTAL_ANCHOR = re.compile(r"(totaling|totalling)\s+\$?([\d][\d,]*\.?\d*)\s*(million|billion|thousand)?", re.I)
_TRAILING_NUM = re.compile(r"\$?([\d][\d,]*\.?\d*)\s*(million|billion|thousand)?\s*$", re.I)


def _of_pct_claims(text):
    claims = []
    for pat in (_OF_PCT_PAREN, _OF_PCT_OR):
        for m in pat.finditer(text):
            x, y, z = _num(m.group(1)), _num(m.group(2)), float(m.group(3))
            if y == 0:
                continue
            computed = x / y * 100.0
            tol = 0.5 * 10 ** (-_decimals(m.group(3))) + 0.15
            claims.append({
                "type": "x_of_y_pct", "text": m.group(0),
                "computed": computed, "stated": z, "tol": tol,
                "consistent": abs(computed - z) <= tol,
            })
    return claims


def _from_to_pct_claims(text):
    claims = []
    for m in _FROM_TO_PCT.finditer(text):
        a_raw, a_unit, b_raw, b_unit, n_raw, verb = m.groups()
        if a_unit is None and b_unit is None and _is_bare_year(a_raw) and _is_bare_year(b_raw):
            continue  # "grew X% from 2018 to 2023" -- a time span, not a value pair
        unit = a_unit or b_unit
        mult = _unit_mult(unit)
        if a_unit and b_unit and a_unit.lower() != b_unit.lower():
            continue  # mixed units stated explicitly -- ambiguous, do not guess
        a_val, b_val = _num(a_raw) * mult, _num(b_raw) * mult
        if a_val == 0:
            continue
        computed = (b_val - a_val) / a_val * 100.0
        n = float(n_raw)
        expect_pos = verb.lower() in ("increase", "rise", "gain", "growth")
        tol = 0.5 * 10 ** (-_decimals(n_raw)) + max(0.15, 0.02 * abs(n))
        sign_ok = (computed >= 0) == expect_pos
        claims.append({
            "type": "from_to_pct", "text": m.group(0),
            "computed": computed, "stated": n if expect_pos else -n, "tol": tol,
            "consistent": sign_ok and abs(abs(computed) - n) <= tol,
        })
    return claims


def _verb_pct_from_to_claims(text):
    claims = []
    for m in _VERB_PCT_FROM_TO.finditer(text):
        verb, n_raw, a_raw, a_unit, b_raw, b_unit = m.groups()
        if a_unit is None and b_unit is None and _is_bare_year(a_raw) and _is_bare_year(b_raw):
            continue
        if a_unit and b_unit and a_unit.lower() != b_unit.lower():
            continue
        unit = a_unit or b_unit
        mult = _unit_mult(unit)
        a_val, b_val = _num(a_raw) * mult, _num(b_raw) * mult
        if a_val == 0:
            continue
        computed = (b_val - a_val) / a_val * 100.0
        n = float(n_raw)
        vlow = verb.lower()
        if vlow not in _POS_VERBS and vlow not in _NEG_VERBS:
            continue
        expect_pos = vlow in _POS_VERBS
        sign_ok = (computed >= 0) == expect_pos
        tol = 0.5 * 10 ** (-_decimals(n_raw)) + max(0.15, 0.02 * abs(n))
        claims.append({
            "type": "verb_pct_from_to", "text": m.group(0),
            "computed": computed, "stated": n if expect_pos else -n, "tol": tol,
            "consistent": sign_ok and abs(abs(computed) - n) <= tol,
        })
    return claims


def _verb_pct_to_from_claims(text):
    """'decreased 69.9% to $1.35 billion from $4.48 billion' order variant of
    _verb_pct_from_to_claims (B and A swapped in surface order)."""
    claims = []
    for m in _VERB_PCT_TO_FROM.finditer(text):
        verb, n_raw, b_raw, b_unit, a_raw, a_unit = m.groups()
        if a_unit is None and b_unit is None and _is_bare_year(a_raw) and _is_bare_year(b_raw):
            continue
        if a_unit and b_unit and a_unit.lower() != b_unit.lower():
            continue
        unit = a_unit or b_unit
        mult = _unit_mult(unit)
        a_val, b_val = _num(a_raw) * mult, _num(b_raw) * mult
        if a_val == 0:
            continue
        computed = (b_val - a_val) / a_val * 100.0
        n = float(n_raw)
        vlow = verb.lower()
        expect_pos = vlow in _POS_VERBS
        sign_ok = (computed >= 0) == expect_pos
        tol = 0.5 * 10 ** (-_decimals(n_raw)) + max(0.15, 0.02 * abs(n))
        claims.append({
            "type": "verb_pct_to_from", "text": m.group(0),
            "computed": computed, "stated": n if expect_pos else -n, "tol": tol,
            "consistent": sign_ok and abs(abs(computed) - n) <= tol,
        })
    return claims


def _list_totaling_claims(text):
    """Procedural (non-catastrophic-regex) backward scan for
    'A, B and C, totaling T' style claims: anchor on totaling/totalling,
    then walk backward token-by-token collecting a comma/'and'-joined list
    of number tokens immediately preceding it."""
    claims = []
    for m in _TOTAL_ANCHOR.finditer(text):
        total_val = _num(m.group(2)) * _unit_mult(m.group(3))
        window = text[max(0, m.start() - 250): m.start()].rstrip()
        if window.endswith(","):
            window = window[:-1].rstrip()
        parts = []
        remaining = window
        while True:
            mm = _TRAILING_NUM.search(remaining)
            if not mm:
                break
            parts.insert(0, (mm.group(1), mm.group(2)))
            remaining = remaining[: mm.start()].rstrip()
            if remaining.endswith(","):
                remaining = remaining[:-1].rstrip()
            elif re.search(r"\band$", remaining, re.I):
                remaining = remaining[: -len("and")].rstrip()
            else:
                break
        if len(parts) < 2:
            continue
        explicit_units = {u.lower() for _, u in parts if u}
        assumed_unit = next(iter(explicit_units)) if len(explicit_units) == 1 else None
        part_sum = 0.0
        ok_units = True
        for val_raw, u in parts:
            eff_u = u if u else assumed_unit
            if u and assumed_unit and u.lower() != assumed_unit and len(explicit_units) > 1:
                ok_units = False
            part_sum += _num(val_raw) * _unit_mult(eff_u)
        if not ok_units:
            continue
        tol = 0.5 * 10 ** (-_decimals(m.group(2))) * _unit_mult(m.group(3)) + 0.01 * abs(total_val)
        claims.append({
            "type": "list_totaling", "text": window[-80:] + " ... " + m.group(0),
            "computed": part_sum, "stated": total_val, "tol": tol,
            "consistent": abs(part_sum - total_val) <= tol,
            "n_parts": len(parts),
        })
    return claims


def arithmetic_consistency(text):
    claims = (
        _of_pct_claims(text)
        + _from_to_pct_claims(text)
        + _verb_pct_from_to_claims(text)
        + _verb_pct_to_from_claims(text)
        + _list_totaling_claims(text)
    )
    n = len(claims)
    if n == 0:
        return {"n_checkable_claims": 0, "share_claims_consistent": float("nan"),
                "any_inconsistent": float("nan"), "claims": claims}
    n_ok = sum(1 for c in claims if c["consistent"])
    return {
        "n_checkable_claims": n,
        "share_claims_consistent": n_ok / n,
        "any_inconsistent": float(n_ok < n),
        "claims": claims,
    }


# --------------------------------------------------------------------------
# (b) url_resolution -- extraction only; resolution comes from url_cache.json
# built by build_url_cache.py (network access done offline/ahead of time).
# --------------------------------------------------------------------------

_URL_RE = re.compile(r"(?:https?://|www\.)[^\s()\[\]\"'<>,;]+")


def extract_urls(text):
    if not isinstance(text, str):
        return []
    out = []
    for u in _URL_RE.findall(text):
        u2 = u.rstrip(".,;:!?)\"'")
        if u2:
            out.append(u2)
    return out


# --------------------------------------------------------------------------
# (c) date_validity
# --------------------------------------------------------------------------

_WEEKDAYS = {
    "monday": "monday", "mon": "monday",
    "tuesday": "tuesday", "tues": "tuesday", "tue": "tuesday",
    "wednesday": "wednesday", "wed": "wednesday",
    "thursday": "thursday", "thu": "thursday", "thurs": "thursday",
    "friday": "friday", "fri": "friday",
    "saturday": "saturday", "sat": "saturday",
    "sunday": "sunday", "sun": "sunday",
}
_MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
    "august": 8, "aug": 8, "september": 9, "sept": 9, "sep": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
}
_DATE_RE = re.compile(
    r"\b(?:(Monday|Mon\.|Tuesday|Tues\.|Tue\.|Wednesday|Wed\.|Thursday|Thu\.|Thurs\.|"
    r"Friday|Fri\.|Saturday|Sat\.|Sunday|Sun\.),?\s+)?"
    r"(January|Jan\.|February|Feb\.|March|Mar\.|April|Apr\.|May|June|Jun\.|July|Jul\.|"
    r"August|Aug\.|September|Sept\.|Sep\.|October|Oct\.|November|Nov\.|December|Dec\.)\s+"
    r"(\d{1,2}),?\s+(\d{4})\b"
)


def date_validity(text, release_date_iso=None):
    n = 0
    n_valid = 0
    n_weekday_stated = 0
    n_weekday_mismatch = 0
    release_date = None
    if release_date_iso:
        try:
            release_date = dtparser.isoparse(release_date_iso).date()
        except (ValueError, TypeError):
            release_date = None
    claims = []
    for m in _DATE_RE.finditer(text):
        weekday_raw, month_raw, day_raw, year_raw = m.groups()
        n += 1
        month_key = month_raw.rstrip(".").lower()
        month = _MONTHS.get(month_key)
        try:
            parsed = dtparser.parse(f"{month_raw} {day_raw}, {year_raw}").date()
            parse_ok = True
        except (ValueError, OverflowError):
            parsed = None
            parse_ok = False
        future_ok = True
        if parse_ok and release_date is not None:
            future_ok = parsed <= release_date
        valid = parse_ok and future_ok
        if valid:
            n_valid += 1
        mismatch = None
        if parse_ok and weekday_raw:
            n_weekday_stated += 1
            stated = _WEEKDAYS.get(weekday_raw.rstrip(".").lower())
            actual = parsed.strftime("%A").lower()
            mismatch = stated != actual
            if mismatch:
                n_weekday_mismatch += 1
        claims.append({
            "text": m.group(0), "parsed": str(parsed) if parsed else None,
            "parse_ok": parse_ok, "future_ok": future_ok, "weekday_mismatch": mismatch,
        })
    return {
        "n_dates": n,
        "share_dates_valid": (n_valid / n) if n else float("nan"),
        "n_weekday_stated": n_weekday_stated,
        "weekday_mismatch": (float(n_weekday_mismatch > 0) if n_weekday_stated else float("nan")),
        "claims": claims,
    }


# --------------------------------------------------------------------------
# (d) ticker_validity -- format only (no offline exchange listing found in
# repo), so per the reviewers' rule this stays a SURFACE check.
# --------------------------------------------------------------------------

_TICKER_RE = re.compile(
    r"\((NASDAQ|NYSE American|NYSE|NYSEAMERICAN|OTC ?QB|OTC ?QX|OTC|TSX|TSXV|LSE|ASX)\s*:\s*([A-Za-z][A-Za-z0-9\.\-]{0,6})\)"
)
_TICKER_FORMAT_RE = re.compile(r"^[A-Z]{1,5}(\.[A-Z])?$")


def ticker_validity(text):
    n = 0
    n_fmt_ok = 0
    claims = []
    for m in _TICKER_RE.finditer(text):
        exch, sym = m.groups()
        n += 1
        ok = bool(_TICKER_FORMAT_RE.match(sym.upper()))
        if ok:
            n_fmt_ok += 1
        claims.append({"text": m.group(0), "exchange": exch, "symbol": sym, "format_valid": ok})
    return {
        "n_tickers": n,
        "ticker_format_valid_share": (n_fmt_ok / n) if n else float("nan"),
        "claims": claims,
    }


# --------------------------------------------------------------------------
# (e) unit_consistency -- currency-magnitude restatement identity only
# ("$3 million (US$3,000,000)"-style). Percentage-range bounds are NOT
# implemented as a standalone column per the task spec ("EXEC when it is an
# identity check, else skip") since a bare "N%" with no paired restatement
# is not an identity check.
# --------------------------------------------------------------------------

_CUR_RESTATE_A = re.compile(
    r"\$[\d,]+\.?\d*\s*(million|billion|thousand)\s*\(\s*(?:approximately\s+|approx\.?\s+|or\s+)?(?:US)?\$([\d,]+\.?\d*)\s*\)",
    re.I,
)
_CUR_RESTATE_A_FULL = re.compile(
    r"\$([\d,]+\.?\d*)\s*(million|billion|thousand)\s*\(\s*(?:approximately\s+|approx\.?\s+|or\s+)?(?:US)?\$([\d,]+\.?\d*)\s*\)",
    re.I,
)
_CUR_RESTATE_B = re.compile(
    r"\$([\d,]{4,}\.?\d*)\s*\(\s*(?:approximately\s+|approx\.?\s+|or\s+)?\$([\d,]+\.?\d*)\s*(million|billion|thousand)\s*\)",
    re.I,
)


def unit_consistency(text):
    claims = []
    for m in _CUR_RESTATE_A_FULL.finditer(text):
        big_raw, unit, small_raw = m.groups()
        big_val = _num(big_raw) * _unit_mult(unit)
        small_val = _num(small_raw)
        tol = 0.5 * 10 ** (-_decimals(small_raw)) + 0.005 * big_val
        claims.append({"type": "cur_restate_a", "text": m.group(0),
                        "computed": big_val, "stated": small_val, "tol": tol,
                        "consistent": abs(big_val - small_val) <= tol})
    for m in _CUR_RESTATE_B.finditer(text):
        big_raw, small_raw, unit = m.groups()
        big_val = _num(big_raw)
        small_val = _num(small_raw) * _unit_mult(unit)
        tol = 0.5 * 10 ** (-_decimals(big_raw)) + 0.005 * small_val
        claims.append({"type": "cur_restate_b", "text": m.group(0),
                        "computed": small_val, "stated": big_val, "tol": tol,
                        "consistent": abs(big_val - small_val) <= tol})
    n = len(claims)
    if n == 0:
        return {"n_unit_claims": 0, "share_unit_consistent": float("nan"), "claims": claims}
    n_ok = sum(1 for c in claims if c["consistent"])
    return {"n_unit_claims": n, "share_unit_consistent": n_ok / n, "claims": claims}
