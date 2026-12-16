#!/usr/bin/env python3
"""Generic rate-limited, on-disk-cached HTTP client with a hard host
allowlist, shared by bls_client.py / census_client.py / wikidata_client.py.

Mirrors the pattern in methods/vexec/press_edgar/edgar_client.py (host
allowlist enforced IN CODE, not just by convention; cache keyed by a
caller-supplied cache key so repeated runs never re-hit the network for a
request already answered). Per the task's network rule: descriptive
User-Agent, <=1 request/second across ALL clients built on this module
(module-level throttle, shared process-wide), cache under
outputs/vexec/press_deep/cache/<client_name>/.
"""
import json
import time
import urllib.parse
from pathlib import Path

import requests

REPO_ROOT = Path(__file__).resolve().parents[3]
CACHE_ROOT = REPO_ROOT / "outputs/vexec/press_deep/cache"
CACHE_ROOT.mkdir(parents=True, exist_ok=True)

USER_AGENT = "norm-research vexec-press-deep audit contact@example.org"
MIN_INTERVAL = 1.0  # <=1 request/second, shared across every client using this module

_last_request_ts = [0.0]


def _throttle():
    now = time.monotonic()
    elapsed = now - _last_request_ts[0]
    if elapsed < MIN_INTERVAL:
        time.sleep(MIN_INTERVAL - elapsed)
    _last_request_ts[0] = time.monotonic()


class CachedClient:
    """host-allowlisted, cached, throttled client.

    name          subdirectory under outputs/vexec/press_deep/cache/
    allowed_hosts set of hostnames this instance may ever contact
    """

    def __init__(self, name, allowed_hosts):
        self.name = name
        self.allowed_hosts = set(allowed_hosts)
        self.cache_dir = CACHE_ROOT / name
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _check_host(self, url):
        host = urllib.parse.urlparse(url).netloc
        if host not in self.allowed_hosts:
            raise ValueError(f"[{self.name}] refusing to fetch non-allowlisted host: {host!r} ({url})")

    def _cache_path(self, cache_key):
        safe = cache_key.replace("/", "__").replace(":", "_")
        return self.cache_dir / f"{safe}.json"

    def get_cached(self, cache_key):
        p = self._cache_path(cache_key)
        if p.exists():
            try:
                return json.loads(p.read_text())
            except (json.JSONDecodeError, OSError):
                return None
        return None

    def put_cached(self, cache_key, data):
        self._cache_path(cache_key).write_text(json.dumps(data))

    def get_json(self, url, cache_key=None, params=None, force_refresh=False, timeout=30):
        self._check_host(url)
        cache_key = cache_key or url
        if not force_refresh:
            cached = self.get_cached(cache_key)
            if cached is not None:
                return cached
        _throttle()
        resp = requests.get(url, params=params, headers={"User-Agent": USER_AGENT}, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        self.put_cached(cache_key, data)
        return data

    def post_json(self, url, cache_key, payload, force_refresh=False, timeout=30):
        self._check_host(url)
        if not force_refresh:
            cached = self.get_cached(cache_key)
            if cached is not None:
                return cached
        _throttle()
        resp = requests.post(url, json=payload,
                              headers={"User-Agent": USER_AGENT, "Content-Type": "application/json"},
                              timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        self.put_cached(cache_key, data)
        return data
