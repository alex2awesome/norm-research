#!/usr/bin/env python3
"""Shared plumbing for the peer-review V-exec program.

- Paths (repo root, output/cache dirs)
- A polite, cached, rate-limited HTTP client (one host-level throttle; sequential;
  retries with exponential backoff; on-disk cache under outputs/vexec/peer_deep/cache/)
- Title normalisation identical to datasets/peer-review/vat_3y/build_vat_3y.py `norm`
- ICLR calendar (submission deadline / decision notification per year) used to pick a
  PRE-DECISION arXiv version.  Dates are the public deadlines as announced on
  iclr.cc; treated as approximate (a few days either way does not matter because
  arXiv versions cluster at the deadline and after camera-ready).

No outcome-side information anywhere in this module.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from datetime import date, datetime
from pathlib import Path

import requests

ROOT = Path("/Users/spangher/Projects/stanford-research/norm-research")
PEER = ROOT / "datasets" / "peer-review"
VAT3Y = PEER / "vat_3y"
OUT = ROOT / "outputs" / "vexec" / "peer_deep"
CACHE = OUT / "cache"
HTTP_CACHE = CACHE / "http"
PDF_CACHE = CACHE / "pdf"
TEXT_CACHE = CACHE / "text"
AUDIT = OUT / "audit"
LOGS = OUT / "logs"
for _d in (OUT, CACHE, HTTP_CACHE, PDF_CACHE, TEXT_CACHE, AUDIT, LOGS):
    _d.mkdir(parents=True, exist_ok=True)

PY = "/Users/spangher/miniconda3/bin/python3"
USER_AGENT = ("norm-research-vexec-peer-deep/0.1 (academic research, Stanford; "
              "mailto:contact@example.org)")

# ---------------------------------------------------------------- ICLR calendar
# (deadline, notification) per conference year.  Notification = the day authors
# learned the decision; any arXiv version dated strictly before it is pre-decision.
ICLR_DATES: dict[int, tuple[date, date]] = {
    2013: (date(2013, 1, 15), date(2013, 3, 15)),   # approximate (pre-OpenReview era)
    2014: (date(2013, 12, 20), date(2014, 2, 17)),  # approximate
    2015: (date(2014, 12, 19), date(2015, 3, 2)),   # approximate
    2016: (date(2015, 11, 12), date(2016, 2, 5)),   # approximate
    2017: (date(2016, 11, 4), date(2017, 2, 6)),
    2018: (date(2017, 10, 27), date(2018, 1, 29)),
    2019: (date(2018, 9, 27), date(2018, 12, 21)),
    2020: (date(2019, 9, 25), date(2019, 12, 19)),
    2021: (date(2020, 10, 2), date(2021, 1, 12)),
    2022: (date(2021, 10, 5), date(2022, 1, 24)),
    2023: (date(2022, 9, 28), date(2023, 1, 20)),
    2024: (date(2023, 9, 28), date(2024, 1, 15)),
    2025: (date(2024, 10, 1), date(2025, 1, 22)),
}


def norm_title(s: str) -> str:
    """Same normalisation as vat_3y/build_vat_3y.py::norm (lower, alnum+space, squeeze)."""
    s = str(s).lower()
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


# ---------------------------------------------------------------- HTTP client
class PoliteClient:
    """Sequential, cached, rate-limited GET client.

    min_interval: seconds between requests to the same host (arXiv asks for 3 s;
    Crossref/GitHub 1 s; GitHub unauthenticated is additionally capped at 60/h, which
    the caller handles by using min_interval=61).
    """

    def __init__(self, host_intervals: dict[str, float] | None = None, timeout: float = 60.0):
        self.s = requests.Session()
        self.s.headers.update({"User-Agent": USER_AGENT})
        self.intervals = {"export.arxiv.org": 3.0, "api.crossref.org": 1.0,
                          "api.github.com": 61.0, "api.openreview.net": 1.0,
                          "api2.openreview.net": 1.0}
        if host_intervals:
            self.intervals.update(host_intervals)
        self.last: dict[str, float] = {}
        self.timeout = timeout
        self.n_network = 0
        self.n_cached = 0

    @staticmethod
    def _key(url: str, params: dict | None) -> str:
        raw = url + "?" + json.dumps(params or {}, sort_keys=True)
        return hashlib.sha1(raw.encode()).hexdigest()

    def _throttle(self, host: str):
        iv = self.intervals.get(host, 1.0)
        t = self.last.get(host, 0.0)
        wait = iv - (time.time() - t)
        if wait > 0:
            time.sleep(wait)

    def get(self, url: str, params: dict | None = None, binary: bool = False,
            max_retries: int = 4, cache: bool = True, accept: str | None = None) -> dict:
        """Returns {'status', 'headers', 'text'|'path', 'from_cache'}.

        Cached on disk keyed by (url, params). Binary responses are written to
        cache/http/<host>/<key>.bin and the record carries their path.
        """
        host = re.sub(r"^https?://([^/]+).*$", r"\1", url)
        hdir = HTTP_CACHE / host
        hdir.mkdir(exist_ok=True)
        key = self._key(url, params)
        meta_p = hdir / f"{key}.json"
        if cache and meta_p.exists():
            rec = json.loads(meta_p.read_text())
            rec["from_cache"] = True
            self.n_cached += 1
            return rec
        headers = {"Accept": accept} if accept else None
        delay = 5.0
        last_err = None
        for attempt in range(max_retries + 1):
            self._throttle(host)
            self.last[host] = time.time()
            try:
                r = self.s.get(url, params=params, timeout=self.timeout, headers=headers)
                self.n_network += 1
                if r.status_code in (429, 500, 502, 503, 504) and attempt < max_retries:
                    ra = r.headers.get("Retry-After")
                    try:
                        sl = max(delay, float(ra)) if ra else delay
                    except ValueError:
                        sl = delay
                    time.sleep(sl)
                    delay *= 3
                    continue
                rec = {"status": r.status_code, "url": r.url,
                       "headers": {k.lower(): v for k, v in r.headers.items()
                                   if k.lower() in ("content-type", "content-length", "x-ratelimit-remaining",
                                                    "x-ratelimit-reset", "retry-after", "date")},
                       "fetched_utc": datetime.utcnow().isoformat(timespec="seconds"),
                       "from_cache": False}
                if binary:
                    bp = hdir / f"{key}.bin"
                    bp.write_bytes(r.content)
                    rec["path"] = str(bp)
                    rec["n_bytes"] = len(r.content)
                else:
                    rec["text"] = r.text
                if cache:
                    meta_p.write_text(json.dumps(rec))
                return rec
            except (requests.ConnectionError, requests.Timeout) as e:
                last_err = repr(e)
                if attempt < max_retries:
                    time.sleep(delay)
                    delay *= 3
                    continue
        rec = {"status": -1, "error": last_err, "url": url, "from_cache": False,
               "fetched_utc": datetime.utcnow().isoformat(timespec="seconds")}
        return rec


def jsonl_read(p: Path) -> list[dict]:
    if not Path(p).exists():
        return []
    return [json.loads(l) for l in open(p) if l.strip()]


def jsonl_append(p: Path, rec: dict):
    with open(p, "a") as f:
        f.write(json.dumps(rec) + "\n")


def load_cells() -> dict[str, list[dict]]:
    return {n: jsonl_read(VAT3Y / f"{n}.jsonl") for n in ("verdict", "curation", "revealed")}
