#!/usr/bin/env python3
"""Census Bureau public API client (api.census.gov). No key required for
the public data endpoints used here (ACS 5-year detailed tables). Cached,
throttled (shared 1 req/s budget via http_cache), host-locked to
api.census.gov only.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from http_cache import CachedClient  # noqa: E402

ALLOWED_HOSTS = {"api.census.gov"}
_client = CachedClient("census", ALLOWED_HOSTS)

# ACS 5-year estimates: B01003_001E = total population, B19013_001E = median
# household income (inflation-adjusted dollars, past 12 months).
ACS5_VARS = {"population": "B01003_001E", "median_household_income": "B19013_001E"}


def acs5_place(year, state_fips, place_fips, variable):
    """One ACS 5-year-estimate cell for a Census "place" (city/CDP), e.g.
    year=2019 (5yr window ending 2019), state_fips="06" (CA),
    place_fips="66000" (San Jose city). Returns float or None."""
    var = ACS5_VARS[variable]
    url = f"https://api.census.gov/data/{year}/acs/acs5"
    cache_key = f"acs5_place_{year}_{state_fips}_{place_fips}_{var}"
    data = _client.get_json(
        url, cache_key=cache_key,
        params={"get": var, "for": f"place:{place_fips}", "in": f"state:{state_fips}"},
    )
    if not data or len(data) < 2:
        return None
    header, row = data[0], data[1]
    try:
        idx = header.index(var)
        val = float(row[idx])
    except (ValueError, IndexError):
        return None
    return val if val >= 0 else None  # Census uses negative sentinels for missing


def acs5_state(year, state_fips, variable):
    var = ACS5_VARS[variable]
    url = f"https://api.census.gov/data/{year}/acs/acs5"
    cache_key = f"acs5_state_{year}_{state_fips}_{var}"
    data = _client.get_json(url, cache_key=cache_key, params={"get": var, "for": f"state:{state_fips}"})
    if not data or len(data) < 2:
        return None
    header, row = data[0], data[1]
    try:
        idx = header.index(var)
        val = float(row[idx])
    except (ValueError, IndexError):
        return None
    return val if val >= 0 else None
