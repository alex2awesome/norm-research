#!/usr/bin/env python3
"""CHECK 5 -- named-entity existence (EXEC-weak, external).

Extracts (entity, attribute) claims of 3 kinds:
  founded_year     "<Entity>, founded in YYYY" / "Founded in YYYY, <Entity>"
                    / "<Entity> was founded in YYYY" -- checked against the
                    resolved Wikidata item's P571 (inception).
  exchange_listed  "(EXCHANGE: SYMBOL)" ticker mentions (same extraction
                    grammar as methods/vexec/press/checks.py::ticker_validity,
                    reused here for the ENTITY, not the symbol format) --
                    checked against the resolved item's P414 (stock
                    exchange).
  fortune500       "<Entity>, a Fortune 500 company" / "<Entity> Ranks on
                    Fortune 500" -- NOT independently verifiable: no
                    Wikidata property reliably encodes "current Fortune 500
                    member" (checked -- see notes). Reported as EXISTENCE
                    ONLY (does the named entity resolve to a real
                    organization on Wikidata at all), explicitly the
                    weakest of the three, exactly as the task anticipates
                    ("report but label as weak").

No claim here is gated to the release's OWN issuer (unlike check1) --
check 5 is about whether a NAMED entity's stated attribute holds, whoever
that entity is.
"""
import re

_ENTITY = r"[A-Z][\w&\.\-\']*(?:\s+(?:of\s+|and\s+)?[A-Z][\w&\.\-\']*){0,4}"
_GENERIC_LEAD = {"the", "a", "an", "our", "this", "these", "those", "it", "we"}
_GENERIC_ENTITY_BLOCKLIST = {
    "inc.", "inc", "corp.", "corp", "l.p.", "l.p", "llc", "organization",
    "company", "the company", "group", "corporation", "co.", "co", "ltd", "ltd.",
}

_FOUND_ENTITY_BEFORE_RE = re.compile(
    rf"\b({_ENTITY}),?\s+(?:was\s+|is\s+)?founded\s+in\s+((?:19|20)\d{{2}})\b",
)
_FOUND_ENTITY_AFTER_RE = re.compile(
    rf"\bFounded\s+in\s+((?:19|20)\d{{2}}),\s+({_ENTITY})\b",
)
_FOUND_ENTITY_VERB_RE = re.compile(
    rf"\bfounded\s+({_ENTITY})\s+in\s+((?:19|20)\d{{2}})\b",
)

_FORTUNE500_AFTER_RE = re.compile(
    rf"\b({_ENTITY}),?\s+(?:is\s+|remains\s+|has\s+been\s+)?(?:again\s+)?(?:ranked\s+(?:as\s+|on\s+)?)?a\s+"
    rf"FORTUNE\s+500\(?r?\)?\s+[Cc]ompany\b", re.I,
)
_FORTUNE500_RANKS_RE = re.compile(
    rf"\b({_ENTITY})\s+[Rr]anks?\s+on\s+(?:the\s+)?(?:annual\s+)?Fortune\s+500\b",
)
# forward variant: "A Fortune 500(r) Company ..., <Entity>'s ..." /
# "... <Entity> is headquartered" -- the boilerplate "About X" lead-in
# often states the Fortune-500 claim BEFORE naming the entity, not after.
_FORTUNE500_BEFORE_RE = re.compile(
    rf"\bFORTUNE\s+500\(?r?\)?\s+[Cc]ompany\b[^.]{{0,90}}?({_ENTITY})['’]s\b", re.I,
)

# (exchange, symbol) extraction ONLY -- deliberately does NOT try to also
# capture a clean entity-name string (an earlier version tried grabbing the
# text immediately before the ticker parenthetical and got noisy results,
# e.g. "About Aon Aon Corporation" / bare "Company", from boilerplate
# repeating the name or a possessive-only lead-in). The ticker SYMBOL
# itself is a far more reliable Wikidata resolution key (P249, "ticker
# symbol") than a fuzzy company-name string search would be, so entity
# resolution for this sub-check happens by symbol in check5_build.py, not
# by name here.
_TICKER_RE = re.compile(
    r"\((NASDAQ|NYSE American|NYSE|NYSEAMERICAN|OTC ?QB|OTC ?QX|OTC|TSX|TSXV|LSE|ASX)\s*:\s*([A-Za-z][A-Za-z0-9\.\-]{0,6})\)"
)


def _clean_entity(raw):
    raw = raw.strip().rstrip(",")
    raw = re.sub(r"['’]s$", "", raw)  # possessive: "Baidu's" -> "Baidu"
    words = raw.split()
    if not words:
        return None
    # "About Lyft Lyft" / "About UBER Uber" -- boilerplate duplicates the
    # name right after "About X"; collapse to the LAST word when the first
    # (post-"About") word's lowercase form repeats later in the phrase.
    if words[0].lower() == "about" and len(words) >= 3 and words[1].lower() == words[-1].lower():
        words = [words[-1]]
        raw = words[0]
    first_word = words[0].lower()
    if first_word in _GENERIC_LEAD:
        return None
    if raw.lower() in _GENERIC_ENTITY_BLOCKLIST:
        return None
    return raw


def extract_founded_claims(text):
    out = []
    for m in _FOUND_ENTITY_BEFORE_RE.finditer(text):
        ent = _clean_entity(m.group(1))
        if ent:
            out.append({"attribute": "founded_year", "entity": ent, "value": int(m.group(2)),
                        "raw": m.group(0), "span": m.span()})
    for m in _FOUND_ENTITY_AFTER_RE.finditer(text):
        ent = _clean_entity(m.group(2))
        if ent:
            out.append({"attribute": "founded_year", "entity": ent, "value": int(m.group(1)),
                        "raw": m.group(0), "span": m.span()})
    for m in _FOUND_ENTITY_VERB_RE.finditer(text):
        ent = _clean_entity(m.group(1))
        if ent:
            out.append({"attribute": "founded_year", "entity": ent, "value": int(m.group(2)),
                        "raw": m.group(0), "span": m.span()})
    return out


def extract_exchange_claims(text):
    out = []
    for m in _TICKER_RE.finditer(text):
        exch, sym = m.groups()
        out.append({"attribute": "exchange_listed", "entity": sym.upper(), "value": exch,
                    "raw": m.group(0), "span": m.span()})
    return out


def extract_fortune500_claims(text):
    out = []
    for pat in (_FORTUNE500_RANKS_RE, _FORTUNE500_BEFORE_RE):
        for m in pat.finditer(text):
            ent = _clean_entity(m.group(1))
            if ent:
                out.append({"attribute": "fortune500", "entity": ent, "value": True,
                            "raw": m.group(0), "span": m.span()})
    return out


def extract_all_claims(text):
    return extract_founded_claims(text) + extract_exchange_claims(text) + extract_fortune500_claims(text)
