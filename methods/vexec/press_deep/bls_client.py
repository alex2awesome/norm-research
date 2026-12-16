#!/usr/bin/env python3
"""BLS public API v2 client (unregistered / no key -- none found anywhere in
this repo or its sibling dirs; searched `grep -r "BLS_API_KEY\\|api.bls.gov"`
before writing this, per the task's "register a key only if a sibling repo
already holds one" rule). Unregistered v2 access is capped at 25 queries/day
per IP; this client enforces that cap ITSELF (not just by convention) via an
on-disk daily counter, so no combination of re-runs in one day can exceed it.

One POST to /timeseries/data/ can carry up to 25 series ids and up to a
~20-year span; batching every needed series into as few requests as possible
is the caller's job (see check2_gov_stats.py) -- this client just meters and
caches.
"""
import datetime as dt
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from http_cache import CachedClient  # noqa: E402

ALLOWED_HOSTS = {"api.bls.gov"}
DATA_URL = "https://api.bls.gov/publicAPI/v2/timeseries/data/"
DAILY_LIMIT = 25

_client = CachedClient("bls", ALLOWED_HOSTS)
_COUNTER_PATH = _client.cache_dir / "_daily_query_count.json"


def _today():
    return dt.date.today().isoformat()


def _load_counter():
    if _COUNTER_PATH.exists():
        try:
            d = json.loads(_COUNTER_PATH.read_text())
        except (json.JSONDecodeError, OSError):
            d = {}
    else:
        d = {}
    return d


def _bump_counter():
    d = _load_counter()
    today = _today()
    d[today] = d.get(today, 0) + 1
    _COUNTER_PATH.write_text(json.dumps(d))
    return d[today]


def queries_used_today():
    return _load_counter().get(_today(), 0)


def fetch_series(series_ids, start_year, end_year, cache_key, annual_average=False):
    """One POST for up to 25 series ids / ~20yr span. Cached by `cache_key`
    (caller picks something stable, e.g. 'natl_4series_2005_2015') so a
    re-run of the pipeline NEVER re-queries the network for a request
    already answered -- only a genuinely new (series-set, year-range)
    combination consumes a query. Raises RuntimeError before making an
    HTTP call that would exceed the 25/day cap; returns the cached response
    (if any) or None without incrementing anything for a fresh request the
    cap would refuse."""
    cached = _client.get_cached(cache_key)
    if cached is not None:
        return cached
    used = queries_used_today()
    if used >= DAILY_LIMIT:
        raise RuntimeError(
            f"BLS daily query cap reached ({used}/{DAILY_LIMIT}); refusing new request "
            f"for cache_key={cache_key!r}. Re-run tomorrow or reduce the series/year plan."
        )
    payload = {
        "seriesid": list(series_ids),
        "startyear": str(start_year),
        "endyear": str(end_year),
    }
    if annual_average:
        payload["annualaverage"] = True
    data = _client.post_json(DATA_URL, cache_key, payload)
    _bump_counter()
    return data


def series_value_map(response):
    """response -> {series_id: {(year:int, period:str e.g. 'M07'/'M13'): value:float}}
    'M13' periods (annual averages) and 'M01'..'M12' are both kept as-is;
    caller matches on the exact period code it needs."""
    out = {}
    for s in response.get("Results", {}).get("series", []):
        sid = s["seriesID"]
        vals = {}
        for row in s.get("data", []):
            try:
                vals[(int(row["year"]), row["period"])] = float(row["value"])
            except (KeyError, ValueError, TypeError):
                continue
        out[sid] = vals
    return out
