#!/usr/bin/env python3
"""V-exec press-release check (b): url_resolution.

Extracts URL-like strings from each release's OWN text (never from the news
articles that covered it -- no outcome-side information touches this script)
and resolves each *unique* URL sequentially against the live network (HEAD,
falling back to GET on failure), 10s timeout, small sleep between requests,
caching every result to outputs/vexec/press/url_cache.json so the pass is
resumable and future feature-rebuilds never re-hit the network for a URL
already checked.

"Resolves" = final HTTP status code (after following redirects, <=10s total)
is < 400. Any exception (DNS failure, connection refused, timeout, etc.)
counts as not-resolved. This is a live-network check made in 2026; the release
dates in this population run 2013-2024ish, so a "not resolved" result may
reflect ordinary link rot rather than anything about the release itself --
the release year is carried alongside every feature row for exactly this
reason (see manifest.json note on n_urls/share_urls_resolve).
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parents[3]
POP_PATH = REPO_ROOT / "methods/taste_decomposition/closure/press_verdict/press_verdict_population.csv"
CACHE_PATH = REPO_ROOT / "outputs/vexec/press/url_cache.json"

URL_RE = re.compile(r"(?:https?://|www\.)[^\s()\[\]\"'<>,;]+")
UA = "Mozilla/5.0 (compatible; VExecLinkChecker/1.0; +research use, sequential, rate-limited)"


def extract_urls(text: str) -> list:
    if not isinstance(text, str):
        return []
    found = URL_RE.findall(text)
    # strip common trailing punctuation left over from sentence boundaries
    cleaned = []
    for u in found:
        u2 = u.rstrip(".,;:!?)\"'")
        if u2:
            cleaned.append(u2)
    return cleaned


def to_requestable(u: str) -> str:
    if u.startswith("http://") or u.startswith("https://"):
        return u
    return "http://" + u


def check_one(url: str, timeout: float = 10.0) -> dict:
    req_url = to_requestable(url)
    headers = {"User-Agent": UA}
    for method in ("HEAD", "GET"):
        try:
            resp = requests.request(
                method, req_url, headers=headers, timeout=timeout,
                allow_redirects=True, stream=(method == "GET"),
            )
            status = resp.status_code
            resp.close()
            if method == "HEAD" and (status >= 400 or status == 405):
                # some servers reject HEAD; try GET before giving up
                continue
            return {"method": method, "status": status, "resolves": bool(status < 400), "error": None}
        except requests.exceptions.RequestException as e:
            if method == "GET":
                return {"method": method, "status": None, "resolves": False, "error": type(e).__name__}
            continue
    return {"method": "GET", "status": None, "resolves": False, "error": "unresolved"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sleep", type=float, default=0.25)
    ap.add_argument("--limit", type=int, default=None, help="cap on number of NEW urls to check this run")
    ap.add_argument("--save-every", type=int, default=15)
    args = ap.parse_args()

    pop = pd.read_csv(POP_PATH, dtype={"id": str})
    all_urls = set()
    for t in pop["text"]:
        all_urls.update(extract_urls(t))
    all_urls = sorted(all_urls)
    print(f"[build_url_cache] population releases={len(pop)} unique urls={len(all_urls)}", flush=True)

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    if CACHE_PATH.exists():
        cache = json.loads(CACHE_PATH.read_text())
    else:
        cache = {}

    todo = [u for u in all_urls if u not in cache]
    print(f"[build_url_cache] already cached={len(cache)} remaining={len(todo)}", flush=True)
    if args.limit is not None:
        todo = todo[: args.limit]

    n_done_this_run = 0
    t0 = time.time()
    for i, u in enumerate(todo):
        result = check_one(u)
        result["checked_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        cache[u] = result
        n_done_this_run += 1
        if (i + 1) % args.save_every == 0:
            CACHE_PATH.write_text(json.dumps(cache, indent=1, sort_keys=True))
            elapsed = time.time() - t0
            print(f"[build_url_cache] {i+1}/{len(todo)} done, elapsed={elapsed:.0f}s", flush=True)
        time.sleep(args.sleep)

    CACHE_PATH.write_text(json.dumps(cache, indent=1, sort_keys=True))
    n_resolved = sum(1 for v in cache.values() if v.get("resolves"))
    print(f"[build_url_cache] FINAL cache size={len(cache)} resolved={n_resolved} "
          f"({n_resolved/max(1,len(cache)):.3f}) this_run_checked={n_done_this_run}", flush=True)


if __name__ == "__main__":
    main()
