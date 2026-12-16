#!/usr/bin/env python3
"""Wikidata entity-search + SPARQL client, host-locked to
www.wikidata.org (entity search API) and query.wikidata.org (SPARQL
endpoint), cached, throttled (shared 1 req/s budget). Used by
check3_event_dates.py (cross-checking a hand-built event calendar) and
check5_named_entity.py (organization attribute claims -- EXEC-weak).
"""
import sys
import urllib.parse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from http_cache import CachedClient  # noqa: E402

ALLOWED_HOSTS = {"www.wikidata.org", "query.wikidata.org"}
_client = CachedClient("wikidata", ALLOWED_HOSTS)

SEARCH_URL = "https://www.wikidata.org/w/api.php"
SPARQL_URL = "https://query.wikidata.org/sparql"


def search_entities(label, limit=5):
    """wbsearchentities lookup by label -> list of {id, label, description}."""
    cache_key = f"search_{urllib.parse.quote(label.lower())}"
    data = _client.get_json(
        SEARCH_URL, cache_key=cache_key,
        params={"action": "wbsearchentities", "search": label, "language": "en",
                "format": "json", "type": "item", "limit": limit},
    )
    return data.get("search", [])


def sparql(query, cache_key):
    """Runs one SPARQL query against query.wikidata.org, cached by
    `cache_key` (caller picks a stable name per distinct query)."""
    return _client.get_json(SPARQL_URL, cache_key=cache_key,
                             params={"query": query, "format": "json"})
