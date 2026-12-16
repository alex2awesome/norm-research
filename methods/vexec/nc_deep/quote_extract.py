#!/usr/bin/env python3
"""Extraction of quote-shaped spans from a COMMENT's own text (check 1's
grammar): quotation marks, "the proposed rule states/provides", "§ X reads" /
"reads as follows", and length-only "block quotes >= 12 words" (any of the
above spans that happens to be long also satisfies this trigger -- it is not
a separate extraction path, per the task's own phrasing grouping all four
under one check). Extraction only -- SURFACE. Verbatim/fuzzy verification
against the docket's NPRM text lives in checks.py.
"""
from __future__ import annotations

import re

_STRAIGHT_Q_RE = re.compile(r'"([^"\n]{15,4000})"')
_CURLY_Q_RE = re.compile(r'“([^”\n]{15,4000})”')

_TRIGGER_RE = re.compile(
    r"(?:the\s+)?proposed\s+rule\s+(?:states|provides|reads)"
    r"|§\s*[\d.]+[a-zA-Z]?\s+reads"
    r"|reads?\s+(?:in\s+(?:relevant\s+)?part\s+)?as\s+follows",
    re.I,
)
_SENT_END_RE = re.compile(r"(.{15,600}?[.!?])(?:\s|$)", re.S)

MIN_WORDS = 4
BLOCK_QUOTE_MIN_WORDS = 12


def _wc(s: str) -> int:
    return len(s.split())


def _overlaps(span, claimed):
    s, e = span
    return any(s < e2 and s2 < e for s2, e2 in claimed)


def extract_quotes(text: str) -> list[dict]:
    """Returns a list of {span:(start,end), text:str, trigger:str, n_words:int,
    is_block_quote:bool}. quote_marks spans are extracted first and always
    kept; trigger_phrase spans are only added when they do not overlap an
    already-claimed quote_marks span (a trigger phrase immediately followed
    by a quoted string -- "the proposed rule states: \"...\"" -- is precisely
    delimited by the quote marks, so the quote-mark span is authoritative and
    the cruder sentence-boundary trigger capture, which would otherwise also
    swallow the leading ": \"" and any trailing clause after the closing
    quote mark, is dropped)."""
    if not text:
        return []
    quote_mark_spans = []
    for pat in (_STRAIGHT_Q_RE, _CURLY_Q_RE):
        for m in pat.finditer(text):
            span_text = m.group(1)
            wc = _wc(span_text)
            if wc >= MIN_WORDS:
                quote_mark_spans.append({"span": m.span(1), "text": span_text,
                                          "trigger": "quote_marks", "n_words": wc})
    claimed = [q["span"] for q in quote_mark_spans]

    trigger_spans = []
    for m in _TRIGGER_RE.finditer(text):
        start = m.end()
        window = text[start:start + 700]
        lead = re.match(r'[\s:,\-–—]*', window)
        stripped = window[lead.end():]
        if stripped[:1] in ('"', "“"):
            continue  # immediately quote-marked -- covered by quote_mark_spans above
        m2 = _SENT_END_RE.match(window)
        span_text = (m2.group(1) if m2 else window).strip()
        wc = _wc(span_text)
        if wc < MIN_WORDS:
            continue
        off = window.index(span_text) if span_text in window else 0
        span = (start + off, start + off + len(span_text))
        if _overlaps(span, claimed):
            continue
        trigger_spans.append({"span": span, "text": span_text,
                               "trigger": "trigger_phrase", "n_words": wc})

    quotes = sorted(quote_mark_spans + trigger_spans, key=lambda q: q["span"][0])
    for q in quotes:
        q["is_block_quote"] = q["n_words"] >= BLOCK_QUOTE_MIN_WORDS
    return quotes
