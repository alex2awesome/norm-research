#!/usr/bin/env python3
"""Generic rate-limited, on-disk-cached HTTP client with a hard host
allowlist. Mirrors methods/vexec/press_deep/http_cache.py (same pattern,
same task rule: descriptive User-Agent, <=1 request/second, cache under
outputs/vexec/fiction_humor/<cell>/cache/<client_name>/).
"""
import hashlib
import json
import time
import urllib.parse
from pathlib import Path

import requests

# NOTE (bug found + fixed 2026-09-09, after ~2,710 cache entries had already
# been written): this file lives one level deeper than common.py
# (methods/vexec/fiction_humor/hashtagwars/http_cache.py vs
# methods/vexec/fiction_humor/common.py), so it needs parents[4] to reach
# the repo root, not parents[3] -- the off-by-one previously pointed
# CACHE_ROOT at methods/outputs/... (a stray directory under methods/)
# instead of outputs/vexec/fiction_humor/hashtagwars_curated/cache/. The
# already-written cache tree was moved to the correct location by hand;
# this fix only prevents new writes from going to the wrong place.
REPO_ROOT = Path(__file__).resolve().parents[4]
CACHE_ROOT = REPO_ROOT / "outputs/vexec/fiction_humor/hashtagwars_curated/cache"
CACHE_ROOT.mkdir(parents=True, exist_ok=True)

USER_AGENT = "norm-research vexec-fiction-humor hashtagwars-entity-check contact@example.org"
MIN_INTERVAL = 1.0  # <=1 request/second, shared across every client using this module

_last_request_ts = [0.0]


def _throttle():
    now = time.monotonic()
    elapsed = now - _last_request_ts[0]
    if elapsed < MIN_INTERVAL:
        time.sleep(MIN_INTERVAL - elapsed)
    _last_request_ts[0] = time.monotonic()


class CachedClient:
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
        # bug found + fixed 2026-09-09: a candidate string packed with many
        # multi-byte emoji, once percent-encoded by the caller, produced a
        # cache_key long enough to exceed the filesystem's ~255-byte
        # filename limit and crashed the run (OSError: File name too long).
        # Kept the original naive replace() scheme for normal-length keys
        # (so the ~2,710 entries already on disk under it stay cache HITS,
        # not wasted network calls) and only hash-fallback when it would be
        # unsafe -- a pure length fix, not a scheme change.
        safe = cache_key.replace("/", "__").replace(":", "_")
        if len(safe.encode("utf-8")) > 180:
            safe = hashlib.sha1(cache_key.encode("utf-8")).hexdigest()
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
