#!/usr/bin/env python3
"""Rate-limited, on-disk-cached HTTP client for the SEC EDGAR public API.

Per the task's network rule: network access is allowed ONLY to
https://data.sec.gov and https://www.sec.gov/files/company_tickers.json,
with a descriptive User-Agent naming a contact email, at <=5 requests/sec,
and every response is cached on disk under outputs/vexec/press_edgar/cache/
so a re-run never re-hits the network for a URL it has already fetched.

This module makes no other outbound calls anywhere else in this package.
"""
import json
import time
import urllib.parse
from pathlib import Path

import requests

REPO_ROOT = Path(__file__).resolve().parents[3]
CACHE_DIR = REPO_ROOT / "outputs/vexec/press_edgar/cache"
COMPANYFACTS_DIR = CACHE_DIR / "companyfacts"
SUBMISSIONS_DIR = CACHE_DIR / "submissions"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
COMPANYFACTS_DIR.mkdir(parents=True, exist_ok=True)
SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)

USER_AGENT = "norm-research vexec audit contact@example.org"
ALLOWED_HOSTS = {"data.sec.gov", "www.sec.gov"}
MAX_REQ_PER_SEC = 5.0
MIN_INTERVAL = 1.0 / MAX_REQ_PER_SEC

_last_request_ts = [0.0]


def _throttle():
    now = time.monotonic()
    elapsed = now - _last_request_ts[0]
    if elapsed < MIN_INTERVAL:
        time.sleep(MIN_INTERVAL - elapsed)
    _last_request_ts[0] = time.monotonic()


def _cache_path_for_url(url):
    parsed = urllib.parse.urlparse(url)
    # data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json -> cache/companyfacts/CIK0000320193.json
    if "companyfacts" in parsed.path:
        fname = Path(parsed.path).name
        return COMPANYFACTS_DIR / fname
    # data.sec.gov/submissions/CIK0000320193.json -> cache/submissions/CIK0000320193.json
    if "submissions" in parsed.path:
        fname = Path(parsed.path).name
        return SUBMISSIONS_DIR / fname
    if parsed.path.endswith("company_tickers.json"):
        return CACHE_DIR / "company_tickers.json"
    # generic fallback (not expected to be hit given the two endpoints used)
    safe = parsed.path.strip("/").replace("/", "__") or "root"
    return CACHE_DIR / f"{safe}.json"


def get_json(url, force_refresh=False, timeout=30):
    """GET a JSON resource from an allowed EDGAR host, using an on-disk cache.

    Raises ValueError if `url` is not on the allowed-host list -- this is a
    hard guard so no code path in this package can accidentally reach any
    other network destination.
    """
    host = urllib.parse.urlparse(url).netloc
    if host not in ALLOWED_HOSTS:
        raise ValueError(f"refusing to fetch non-allowlisted host: {host!r} ({url})")

    cache_path = _cache_path_for_url(url)
    if cache_path.exists() and not force_refresh:
        try:
            return json.loads(cache_path.read_text())
        except (json.JSONDecodeError, OSError):
            pass  # fall through and re-fetch a corrupt/partial cache entry

    _throttle()
    resp = requests.get(url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "gzip, deflate"}, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    cache_path.write_text(json.dumps(data))
    return data


def companyfacts_url(cik):
    return f"https://data.sec.gov/api/xbrl/companyfacts/CIK{int(cik):010d}.json"


COMPANY_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"


def get_company_tickers():
    return get_json(COMPANY_TICKERS_URL)


def submissions_url(cik):
    return f"https://data.sec.gov/submissions/CIK{int(cik):010d}.json"


def get_submissions(cik):
    """Returns the filer's `submissions` record (name, tickers, exchanges,
    fiscalYearEnd "MMDD", recent filings, ...), used ONLY to read
    `fiscalYearEnd` -- needed to correctly map a press release's own
    "<quarter> of fiscal <year>"-style period onto the right CALENDAR dates
    for filers whose fiscal year does not end December 31 (NVIDIA, Apple,
    Oracle, Microsoft, ...), where SEC's calendar-quarter `frame` field
    would otherwise silently pick the wrong quarter. Returns None on 404."""
    url = submissions_url(cik)
    cache_path = _cache_path_for_url(url)
    if cache_path.exists():
        try:
            return json.loads(cache_path.read_text())
        except (json.JSONDecodeError, OSError):
            pass
    _throttle()
    resp = requests.get(url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "gzip, deflate"}, timeout=30)
    if resp.status_code == 404:
        cache_path.write_text(json.dumps({"_no_submissions": True}))
        return None
    resp.raise_for_status()
    data = resp.json()
    cache_path.write_text(json.dumps(data))
    return data


def get_companyfacts(cik):
    """Returns None (rather than raising) on a 404 -- some resolved CIKs have
    no XBRL facts on file (e.g. foreign private issuers filing 20-F/40-F,
    which are exempt from Inline XBRL under Reg S-T in the years covered)."""
    url = companyfacts_url(cik)
    cache_path = _cache_path_for_url(url)
    if cache_path.exists():
        try:
            return json.loads(cache_path.read_text())
        except (json.JSONDecodeError, OSError):
            pass
    _throttle()
    resp = requests.get(url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "gzip, deflate"}, timeout=30)
    if resp.status_code == 404:
        cache_path.write_text(json.dumps({"_no_facts": True}))
        return None
    resp.raise_for_status()
    data = resp.json()
    cache_path.write_text(json.dumps(data))
    return data
