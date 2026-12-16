#!/usr/bin/env python3
"""Wikidata entity-search client, host-locked to www.wikidata.org, cached,
throttled to <=1 req/s. Used by build_features.py (check #32,
referenced-entity existence).
"""
import sys
import urllib.parse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from http_cache import CachedClient  # noqa: E402

ALLOWED_HOSTS = {"www.wikidata.org"}
_client = CachedClient("wikidata", ALLOWED_HOSTS)

SEARCH_URL = "https://www.wikidata.org/w/api.php"


def search_entities(label: str, limit: int = 5):
    """wbsearchentities lookup by label -> list of {id, label, description}."""
    cache_key = f"search_{urllib.parse.quote(label.lower())}_{limit}"
    data = _client.get_json(
        SEARCH_URL, cache_key=cache_key,
        params={"action": "wbsearchentities", "search": label, "language": "en",
                "format": "json", "type": "item", "limit": limit},
    )
    return data.get("search", [])
