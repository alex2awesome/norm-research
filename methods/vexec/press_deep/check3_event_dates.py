#!/usr/bin/env python3
"""CHECK 3 -- event-date verification (EXEC, external-lite).

Extracts claims tying a release to a recurring named event ("today at
CES", "live from Dreamforce", "CES 2016", "Google I/O 2021") and resolves
a TARGET YEAR for the claim: the year stated with the event name if
present, else the release's own release_date year. Reference event
windows come from event_calendar.py (a hand-built table for the
conference-style events, cross-checked against Wikidata where an item
exists, plus 4 CALENDAR-RULE events computed deterministically: Black
Friday, Cyber Monday, Earth Day, Tax Day -- see that module).

Comparison (in build_features.py): |release_date - nearest day of the
event's [start,end] window| <= 3 days.
"""
import re

EVENT_PATTERNS = {
    "CES": re.compile(r"\bCES\b(?!\s*Show)|\bConsumer Electronics Show\b", re.I),
    "SXSW": re.compile(r"\bSXSW\b|\bSouth by Southwest\b", re.I),
    "E3": re.compile(r"\bE3\b(?!\w)"),
    "WWDC": re.compile(r"\bWWDC\b|\bWorldwide Developers Conference\b", re.I),
    "Google I/O": re.compile(r"Google\s+I\s*/\s*O\b", re.I),
    "MWC": re.compile(r"\bMWC\b|\bMobile World Congress\b", re.I),
    "NAB Show": re.compile(r"\bNAB\s+Show\b", re.I),
    "Super Bowl": re.compile(r"\bSuper\s+Bowl\b", re.I),
    "Olympics": re.compile(r"\b(?:Summer|Winter)?\s*Olympic[s]?\s*(?:Games)?\b", re.I),
    "Comic-Con": re.compile(r"\bComic-?Con\b(?:\s+International)?", re.I),
    "re:Invent": re.compile(r"\bre:Invent\b", re.I),
    "Dreamforce": re.compile(r"\bDreamforce\b", re.I),
    "Black Friday": re.compile(r"\bBlack\s+Friday\b", re.I),
    "Cyber Monday": re.compile(r"\bCyber\s+Monday\b", re.I),
    "Earth Day": re.compile(r"\bEarth\s+Day\b", re.I),
    "Tax Day": re.compile(r"\bTax\s+Day\b", re.I),
}

_YEAR_NEAR_RE = re.compile(r"\b(20[0-2]\d)\b")

# Trigger phrases signaling "we are AT this event right now" (the task's
# own examples: "today at <event>" / "live from <event>"), extended with a
# few equally-immediate equivalents observed in this corpus during
# development (e.g. "here at CES", "CES -- Company today announced").
_IMMEDIACY_RE = re.compile(
    r"\b(?:today|this\s+week|here|live|now)\b[^.]{0,25}\bat\b|"
    r"\blive\s+from\b|\bis\s+(?:live|underway|taking\s+place)\b|"
    r"\btaking\s+place\s+(?:this\s+week|now|today)\b",
    re.I,
)
# "kicks off" deliberately excluded from the immediacy set -- verified
# against a real false positive during development ("The partnership will
# KICK OFF with a commercial during the February 2 Super Bowl that will
# feature U2..." is a future-tense campaign announcement, not a "we are
# live at the venue now" claim; "kick off" is ambiguous between the two
# senses and this corpus's actual usage skews toward the former).

# retrospective/future distancing that should NOT count as a "we are here
# now" claim even if an immediacy word appears nearby ("last year at CES",
# "will be at CES next year", "the partnership WILL kick off during...").
_DISTANCING_RE = re.compile(
    r"\blast\s+year|next\s+year|previous(?:ly)?|\bwill\b|plans?\s+to\s+attend", re.I)


def extract_event_claims(text, release_year):
    out = []
    for event, pat in EVENT_PATTERNS.items():
        for m in pat.finditer(text):
            window_before = text[max(0, m.start() - 60):m.start()]
            window_after = text[m.end():m.end() + 40]
            year_m = _YEAR_NEAR_RE.search(text[m.end():m.end() + 8])  # "CES 2016" -- year immediately follows
            explicit_year = int(year_m.group(1)) if year_m else None
            has_immediacy = bool(_IMMEDIACY_RE.search(window_before)) or bool(_IMMEDIACY_RE.match(window_after))
            distanced = bool(_DISTANCING_RE.search(window_before))
            if distanced:
                continue
            if explicit_year is None and not has_immediacy:
                continue  # neither a stated edition-year nor an immediacy trigger -- not a datable claim
            target_year = explicit_year if explicit_year is not None else release_year
            if target_year is None:
                continue
            out.append({
                "event": event, "target_year": target_year,
                "explicit_year": explicit_year, "trigger": "explicit_year" if explicit_year else "immediacy",
                "raw": text[max(0, m.start() - 20):m.end() + 12], "span": m.span(),
            })
    return out
