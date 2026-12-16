#!/usr/bin/env python3
"""Rate-limited, disk-cached client for the Federal Register API, used by the
"deep" N&C V-exec pass (checks 1 and 2: quoted-rule-text verbatim, requested-
change-in-scope) to fetch the docket's own Notice of Proposed Rulemaking (NPRM)
text and metadata.

Per the task's network allowance: ONLY https://www.federalregister.gov/api/v1/...
(documents by docket id / RIN / citation) plus the document text URLs the API
itself returns (`raw_text_url` / `body_html_url`, hosted at
federalregister.gov/documents/...) -- nothing else. Descriptive User-Agent,
<=1 request/second, on-disk cache under outputs/vexec/nc_deep/cache/ so a
resumed run never re-fetches a docket/document it already has.

Every function here is read-only network I/O + caching -- no feature logic.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from urllib.parse import urlencode

import requests

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
CACHE = REPO / "outputs" / "vexec" / "nc_deep" / "cache"

USER_AGENT = ("norm-research-vexec-nc-deep/1.0 "
              "(academic research; contact: contact@example.org)")

MIN_INTERVAL_S = 1.05  # >= 1 request/second discipline
_last_request_t = [0.0]

API_BASE = "https://www.federalregister.gov/api/v1"


def _sanitize(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(name))


def _throttle():
    now = time.time()
    dt = now - _last_request_t[0]
    if dt < MIN_INTERVAL_S:
        time.sleep(MIN_INTERVAL_S - dt)
    _last_request_t[0] = time.time()


def _get_json(url: str, cache_path: Path, params: dict | None = None, retries: int = 3):
    """GET url (with params) as JSON, cached at cache_path. Returns the parsed
    JSON dict, or {"__error__": str} on a durable failure (still cached, so a
    resumed run doesn't hammer a dead lookup)."""
    if cache_path.exists():
        try:
            with open(cache_path) as fh:
                return json.load(fh)
        except Exception:
            pass  # corrupt cache entry -- refetch
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    last_err = None
    for attempt in range(retries):
        _throttle()
        try:
            r = requests.get(url, params=params, headers={"User-Agent": USER_AGENT}, timeout=30)
            if r.status_code == 404:
                data = {"__error__": "404", "__status__": 404}
                with open(cache_path, "w") as fh:
                    json.dump(data, fh)
                return data
            r.raise_for_status()
            data = r.json()
            with open(cache_path, "w") as fh:
                json.dump(data, fh)
            return data
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep(2.0 * (attempt + 1))
    data = {"__error__": str(last_err), "__status__": None}
    with open(cache_path, "w") as fh:
        json.dump(data, fh)
    return data


DOC_FIELDS = [
    "document_number", "title", "type", "publication_date", "docket_ids",
    "regulation_id_number_info", "cfr_references", "raw_text_url",
    "body_html_url", "comments_close_on", "action",
    "abstract", "agencies", "citation", "start_page", "end_page", "volume",
]


def search_by_docket_id(docket: str, doc_type: str | None = None, order: str = "oldest"):
    """conditions[docket_id]=<docket> [&conditions[type][]=<doc_type>]."""
    tag = f"{_sanitize(docket)}__{doc_type or 'ANY'}"
    subdir = "fr_docket_search" if doc_type else "fr_docket_search_notype"
    cache_path = CACHE / subdir / f"{tag}.json"
    params = [("conditions[docket_id]", docket), ("per_page", "50"), ("order", order)]
    if doc_type:
        params.append(("conditions[type][]", doc_type))
    for f in DOC_FIELDS:
        params.append(("fields[]", f))
    url = f"{API_BASE}/documents.json?{urlencode(params)}"
    return _get_json(url, cache_path)


def search_by_rin(rin: str, doc_type: str | None = None, order: str = "oldest"):
    tag = f"{_sanitize(rin)}__{doc_type or 'ANY'}"
    cache_path = CACHE / "fr_rin_search" / f"{tag}.json"
    params = [("conditions[regulation_id_number]", rin), ("per_page", "50"), ("order", order)]
    if doc_type:
        params.append(("conditions[type][]", doc_type))
    for f in DOC_FIELDS:
        params.append(("fields[]", f))
    url = f"{API_BASE}/documents.json?{urlencode(params)}"
    return _get_json(url, cache_path)


def get_document(document_number: str):
    """Direct GET /api/v1/documents/<document_number>.json -- the "citation /
    document id" lookup case explicitly allowed by the task."""
    cache_path = CACHE / "fr_doc" / f"{_sanitize(document_number)}.json"
    params = [(f, "") for f in []]  # noop, kept for symmetry
    field_qs = urlencode([("fields[]", f) for f in DOC_FIELDS])
    url = f"{API_BASE}/documents/{document_number}.json?{field_qs}"
    return _get_json(url, cache_path)


def fetch_text(document_number: str, raw_text_url: str | None, body_html_url: str | None) -> str | None:
    """Fetch + cache the FULL TEXT of an FR document, preferring raw_text_url
    (plain text) and falling back to stripping tags from body_html_url. Both
    URLs are the ones the API itself returned for this document (the task's
    explicit "full text via body_html_url or raw_text_url" allowance) --
    hosted under federalregister.gov/documents/..., not /api/v1/. Returns None
    if neither URL is available or fetch durably fails."""
    txt_cache = CACHE / "nprm_text" / f"{_sanitize(document_number)}.txt"
    if txt_cache.exists():
        content = txt_cache.read_text(encoding="utf-8", errors="replace")
        return content if content else None
    text = None
    if raw_text_url:
        text = _fetch_plain(raw_text_url)
        if text:
            text = _unwrap_raw_text(text)
    if not text and body_html_url:
        html = _fetch_plain(body_html_url)
        if html:
            text = _strip_html(html)
    txt_cache.parent.mkdir(parents=True, exist_ok=True)
    txt_cache.write_text(text or "", encoding="utf-8")
    return text if text else None


def _fetch_plain(url: str, retries: int = 3) -> str | None:
    last_err = None
    for attempt in range(retries):
        _throttle()
        try:
            r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=45)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.text
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep(2.0 * (attempt + 1))
    return None


def _strip_html(html: str) -> str:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    return soup.get_text("\n")


_PRE_RE = re.compile(r"<pre>(.*)</pre>", re.S | re.I)


def _unwrap_raw_text(text: str) -> str:
    """federalregister.gov's raw_text_url endpoint does NOT return plain text
    (verified 2026-09-09) -- it returns an <html><head><title>...</title>
    </head><body><pre>ACTUAL_TEXT</pre></body></html> wrapper around the
    genuine plain-text document, which itself uses pseudo-tag placeholders
    like "<bullet>" for real bullet characters (NOT real HTML markup) -- so a
    generic HTML-tag-stripping pass (_strip_html, used for body_html_url)
    would corrupt those placeholders. Instead: pull out just the <pre>...
    </pre> interior via regex and HTML-unescape entities inside it. If the
    text does not look like this wrapper at all (defensive -- format could
    change), it is returned unchanged."""
    m = _PRE_RE.search(text)
    if not m:
        return text
    import html as _html
    return _html.unescape(m.group(1))
