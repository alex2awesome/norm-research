#!/usr/bin/env python3
"""CHECK 4 -- percent/ratio identities BEYOND the previous pass
(methods/vexec/press/checks.py::arithmetic_consistency, which covered
"X of Y (Z%)", "from A to B, an N% change", and "P1+P2+...=T" totaling
claims). Four NEW constructions, each internal to the release's own text:

  (i)   "Z% of Y" with a separately restated resulting COUNT (the reverse
        surface order of the prior pass's "X of Y (Z%)" -- here the
        percent comes FIRST and a parenthetical/appositive count follows).
  (ii)  "one in N" ratio phrasing vs. a nearby stated percentage.
  (iii) a year-over-year change where BOTH sides carry their OWN explicit
        year tag ("$A in 2019 ... $B in 2020") and a percent change is
        also stated nearby -- distinct from the prior pass's bare
        "from A to B" (no per-side year), which is a different surface
        grammar and does not overlap this one.
  (iv)  "doubled/tripled/quadrupled/quintupled" (optionally "more than" /
        "nearly" qualified) vs. two stated figures.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "press"))
from checks import _num, _decimals, UNIT_MULT, _unit_mult, _is_bare_year  # noqa: E402

# --------------------------------------------------------------------------
# (i) percent-first-then-count: "43% of the 1,200 respondents (516)" /
#     "43% of the 1,200 respondents, or 516,"
# --------------------------------------------------------------------------

_PCT_OF_COUNT_PAREN_RE = re.compile(
    r"\b([\d]+(?:\.\d+)?)\s*%\s+of\s+(?:the\s+)?([\d][\d,]*(?:\.\d+)?)\s*"
    r"[\w\s]{0,25}?\(\s*(?:approximately\s+|about\s+|roughly\s+)?([\d][\d,]*(?:\.\d+)?)\s*\)",
)
_PCT_OF_COUNT_OR_RE = re.compile(
    r"\b([\d]+(?:\.\d+)?)\s*%\s+of\s+(?:the\s+)?([\d][\d,]*(?:\.\d+)?)\s*[\w\s]{0,25}?,\s*or\s+"
    r"(?:approximately\s+|about\s+|roughly\s+)?([\d][\d,]*(?:\.\d+)?)\b",
)


def _pct_of_count_claims(text):
    claims = []
    for pat in (_PCT_OF_COUNT_PAREN_RE, _PCT_OF_COUNT_OR_RE):
        for m in pat.finditer(text):
            pct_raw, y_raw, x_raw = m.groups()
            if _is_bare_year(x_raw) or _is_bare_year(y_raw):
                continue
            pct, y, x = float(pct_raw), _num(y_raw), _num(x_raw)
            if y == 0:
                continue
            computed = pct / 100.0 * y
            tol = 0.5 * 10 ** (-_decimals(x_raw)) + max(1.0, 0.02 * x)
            claims.append({
                "type": "pct_of_count", "text": m.group(0),
                "computed": computed, "stated": x, "tol": tol,
                "consistent": abs(computed - x) <= tol,
            })
    return claims


# --------------------------------------------------------------------------
# (ii) "one in N" vs a nearby stated percentage
# --------------------------------------------------------------------------

_WORD_NUM = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15,
    "twenty": 20, "twenty-five": 25, "fifty": 50, "hundred": 100,
}
_ONE_IN_N_NUM = r"(\d+|" + "|".join(_WORD_NUM.keys()) + r")"
# Deliberately requires the percent to be IMMEDIATELY adjacent (a
# parenthetical right after the noun phrase, or an explicit "or X%") --
# NOT a generic forward scan. Verified against a real false positive
# during development: "...serves one in three U.S. households and more
# than 10% of small businesses..." states TWO UNRELATED statistics a
# generic 40-char forward scan wrongly paired as if the 10% restated the
# one-in-three ratio.
_ONE_IN_N_PAREN_RE = re.compile(
    rf"\bone\s+in\s+{_ONE_IN_N_NUM}\b(?:\s+\S+){{0,4}}\s*\(\s*(\d+(?:\.\d+)?)\s*%\s*\)", re.I,
)
_ONE_IN_N_OR_RE = re.compile(
    rf"\bone\s+in\s+{_ONE_IN_N_NUM}\b\s*,?\s*or\s+(\d+(?:\.\d+)?)\s*%", re.I,
)


def _one_in_n_claims(text):
    claims = []
    for pat in (_ONE_IN_N_PAREN_RE, _ONE_IN_N_OR_RE):
        for m in pat.finditer(text):
            n_raw, pct_raw = m.groups()
            n = int(n_raw) if n_raw.isdigit() else _WORD_NUM.get(n_raw.lower())
            if not n:
                continue
            pct = float(pct_raw)
            computed = 100.0 / n
            tol = 0.5 * 10 ** (-_decimals(pct_raw)) + max(0.5, 0.03 * computed)
            claims.append({
                "type": "one_in_n", "text": m.group(0),
                "computed": computed, "stated": pct, "tol": tol,
                "consistent": abs(computed - pct) <= tol,
            })
    return claims


# --------------------------------------------------------------------------
# (iii) year-tagged pair + a stated percent change nearby (each side has
# its OWN explicit year, unlike the prior pass's bare "from A to B")
# --------------------------------------------------------------------------

_YEAR_TAGGED_PAIR_RE = re.compile(
    r"\$?([\d][\d,]*(?:\.\d+)?)\s*(million|billion|thousand)?\s+in\s+((?:19|20)\d{2})"
    r"[^.]{0,60}?\$?([\d][\d,]*(?:\.\d+)?)\s*(million|billion|thousand)?\s+in\s+((?:19|20)\d{2})",
)
_NEARBY_SIGNED_PCT_RE = re.compile(
    r"\b(up|down|rose|fell|grew|declined|increased|decreased|jumped|surged|dropped|climbed|gain|growth|"
    r"increase|decrease|decline|drop)\b[^.\d]{0,15}?(\d+(?:\.\d+)?)\s*%|(\d+(?:\.\d+)?)\s*%\s*(increase|decrease|decline|drop|gain|growth)",
    re.I,
)
_POS_WORDS = {"up", "rose", "grew", "increased", "jumped", "surged", "climbed", "gain", "growth", "increase"}


def _year_tagged_pair_claims(text):
    claims = []
    for m in _YEAR_TAGGED_PAIR_RE.finditer(text):
        a_raw, a_unit, a_year, b_raw, b_unit, b_year = m.groups()
        if a_year == b_year:
            continue  # not a year-over-year pair
        unit = a_unit or b_unit
        if a_unit and b_unit and a_unit.lower() != b_unit.lower():
            continue
        mult = _unit_mult(unit)
        a_val, b_val = _num(a_raw) * mult, _num(b_raw) * mult
        if a_val == 0:
            continue
        # earlier year is the base for a % change computation
        if int(a_year) < int(b_year):
            base, new = a_val, b_val
        else:
            base, new = b_val, a_val
        if base == 0:
            continue
        computed = (new - base) / base * 100.0
        window = text[m.start():m.end() + 60]
        pm = _NEARBY_SIGNED_PCT_RE.search(window)
        if not pm:
            continue
        verb = pm.group(1) or pm.group(4)
        n_raw = pm.group(2) or pm.group(3)
        n = float(n_raw)
        expect_pos = verb.lower() in _POS_WORDS
        sign_ok = (computed >= 0) == expect_pos
        tol = 0.5 * 10 ** (-_decimals(n_raw)) + max(0.3, 0.03 * abs(n))
        claims.append({
            "type": "year_tagged_pair", "text": m.group(0)[:90] + " ... " + pm.group(0),
            "computed": computed, "stated": n if expect_pos else -n, "tol": tol,
            "consistent": sign_ok and abs(abs(computed) - n) <= tol,
        })
    return claims


# --------------------------------------------------------------------------
# (iv) "doubled/tripled/..." vs two stated figures
# --------------------------------------------------------------------------

_MULTIPLIER_WORDS = {"doubled": 2, "tripled": 3, "quadrupled": 4, "quintupled": 5}
_MULT_ANCHOR_RE = re.compile(
    r"\b(more\s+than\s+|nearly\s+|almost\s+)?(doubled|tripled|quadrupled|quintupled)\b", re.I,
)
_TWO_FIGURE_NEAR_RE = re.compile(
    r"(?:from\s+)?\$?([\d][\d,]*(?:\.\d+)?)\s*(million|billion|thousand)?\s+"
    r"(?:to|from)\s+\$?([\d][\d,]*(?:\.\d+)?)\s*(million|billion|thousand)?",
)


def _multiplier_claims(text):
    claims = []
    for m in _MULT_ANCHOR_RE.finditer(text):
        qualifier = (m.group(1) or "").strip().lower()
        word = m.group(2).lower()
        base_mult = _MULTIPLIER_WORDS[word]
        window = text[m.end():m.end() + 80]
        if re.search(r"\b(every|each)\s+year\b|\bannually\b", window, re.I):
            continue  # "doubled every year since 2010, to $12 billion in 2014" is REPEATED
            # (compounding) annual doubling, not a single before/after pair -- the
            # "since <year>" clause is a start-year reference, not one side of a value pair.
        fm = _TWO_FIGURE_NEAR_RE.search(window)
        if not fm:
            continue
        a_raw, a_unit, b_raw, b_unit = fm.groups()
        if a_unit is None and b_unit is None and _is_bare_year(a_raw) and _is_bare_year(b_raw):
            continue  # "doubled ... from 2018 to 2019" -- a time span, not a value pair
        unit = a_unit or b_unit
        if a_unit and b_unit and a_unit.lower() != b_unit.lower():
            continue
        mult = _unit_mult(unit)
        a_val, b_val = _num(a_raw) * mult, _num(b_raw) * mult
        lo, hi = sorted((a_val, b_val))
        if lo == 0:
            continue
        ratio = hi / lo
        if qualifier.startswith("more than"):
            consistent = ratio > base_mult * 0.98
        elif qualifier.startswith("nearly") or qualifier.startswith("almost"):
            consistent = base_mult * 0.80 <= ratio <= base_mult * 1.02
        else:
            consistent = abs(ratio - base_mult) <= max(0.15, 0.05 * base_mult)
        claims.append({
            "type": "multiplier_word", "text": m.group(0) + " ... " + fm.group(0),
            "computed": ratio, "stated": base_mult, "tol": None,
            "consistent": consistent,
        })
    return claims


def ratio_identity_claims(text):
    claims = (
        _pct_of_count_claims(text)
        + _one_in_n_claims(text)
        + _year_tagged_pair_claims(text)
        + _multiplier_claims(text)
    )
    n = len(claims)
    if n == 0:
        return {"n_ratio_identities": 0, "share_ratio_identities_hold": float("nan"), "claims": claims}
    n_ok = sum(1 for c in claims if c["consistent"])
    return {"n_ratio_identities": n, "share_ratio_identities_hold": n_ok / n, "claims": claims}
