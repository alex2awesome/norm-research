#!/usr/bin/env python3
"""Ticker mention extraction (release's OWN text) + ticker -> CIK resolution
via SEC's company_tickers.json (cached, see edgar_client.py).

The ticker-mention regex is reused verbatim from the prior V-exec pass's
`methods/vexec/press/checks.py::_TICKER_RE` / `ticker_validity` (that pass
found no offline exchange-listing file existed in the repo, so it could only
score ticker FORMAT; this pass adds the missing piece -- an external CIK
resolution -- via the network-allowed SEC endpoint).
"""
import re

from edgar_client import get_company_tickers

TICKER_RE = re.compile(
    r"\((NASDAQ|NYSE American|NYSE|NYSEAMERICAN|OTC ?QB|OTC ?QX|OTC|TSX|TSXV|LSE|ASX)\s*:\s*([A-Za-z][A-Za-z0-9\.\-]{0,6})\)"
)


def extract_tickers(text):
    """Returns a list of {"exchange": ..., "symbol": ...} dicts, symbols
    upper-cased, from the release's own text."""
    if not isinstance(text, str):
        return []
    out = []
    for m in TICKER_RE.finditer(text):
        exch, sym = m.groups()
        out.append({"exchange": exch, "symbol": sym.upper(), "span": m.span()})
    return out


_MAP_CACHE = {}


def build_ticker_cik_map():
    """symbol (upper) -> {"cik": int, "title": str}. SEC's file has one entry
    per (ticker, exchange-listing) combination; a symbol appearing more than
    once (rare, class-share tickers) keeps the first occurrence."""
    if _MAP_CACHE:
        return _MAP_CACHE
    raw = get_company_tickers()
    for _, row in raw.items():
        sym = str(row["ticker"]).upper()
        if sym not in _MAP_CACHE:
            _MAP_CACHE[sym] = {"cik": int(row["cik_str"]), "title": row["title"]}
    return _MAP_CACHE


def resolve_symbol(symbol):
    m = build_ticker_cik_map()
    return m.get(symbol.upper())
