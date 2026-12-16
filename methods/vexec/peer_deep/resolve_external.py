#!/usr/bin/env python3
"""STEP 3 (external lookups) -- resolve identifiers the papers themselves point to.

  * DOIs      -> api.crossref.org  (batched: works?filter=doi:a,doi:b&rows=50; DOIs with
                 characters that break the filter go one-by-one to works/{doi}).  A DOI that
                 Crossref does not return is DEAD only if its prefix is a Crossref prefix
                 (GET /prefixes/{prefix} -> 200); other registration agencies (DataCite,
                 e.g. Zenodo 10.5281) are recorded as `unchecked` (Crossref is the only DOI
                 API allowed for this job).
  * arXiv ids -> export.arxiv.org/api/query?id_list=a,b,... (50 per call, 3 s apart)
  * GitHub    -> api.github.com/repos/{owner}/{repo}, unauthenticated => 60 requests/hour,
                 so one request per 61 s in a seeded random order over the repos seen so far.

Caches (append-only jsonl under outputs/vexec/peer_deep/cache/):
  crossref_dois.jsonl  {doi, exists, year, agency_checked, status}
  arxiv_ids.jsonl      {arxiv_id, exists, year}
  github_repos.jsonl   {repo, status, exists, size_kb, pushed_at, full_name}
All three are re-read by build_features.py.  Never uses outcome-side information.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET

import numpy as np

from checks import extract_references, extract_repos, full_text
from common import CACHE, OUT, TEXT_CACHE, PoliteClient, jsonl_append, jsonl_read

CR_CACHE = CACHE / "crossref_dois.jsonl"
CR_PREFIX_CACHE = CACHE / "crossref_prefixes.jsonl"
AX_CACHE = CACHE / "arxiv_ids.jsonl"
GH_CACHE = CACHE / "github_repos.jsonl"
IDS_FILE = OUT / "identifiers_extracted.jsonl"   # pid -> ids (rebuilt each pass)
ATOM = "{http://www.w3.org/2005/Atom}"


def collect_identifiers() -> dict:
    """Scan all parsed papers; returns {'dois': set, 'arxiv': set, 'repos': set}; writes IDS_FILE."""
    dois, arx, repos = set(), set(), set()
    recs = []
    for p in sorted(glob.glob(str(TEXT_CACHE / "*.v2.json.gz"))):
        try:
            d = json.load(gzip.open(p, "rt"))
        except Exception:
            continue
        full = full_text(d.get("pages", []))
        refs = extract_references(full)
        rp = extract_repos(full)
        pd_, pa_ = set(), set()
        for e in refs["entries"]:
            pd_.update(e["dois"]); pd_.update(e.get("dois_alt", [])); pa_.update(e["arxiv"])
        dois |= pd_; arx |= pa_; repos |= set(rp["repos"])
        recs.append({"pid": d.get("pid"), "dois": sorted(pd_), "arxiv": sorted(pa_), "repos": rp["repos"]})
    with open(IDS_FILE, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    return {"dois": dois, "arxiv": arx, "repos": repos}


# ----------------------------------------------------------------------------- Crossref
FILTER_SAFE = re.compile(r"^[A-Za-z0-9./_\-:()]+$")


def _year_of(item: dict) -> int | None:
    for k in ("issued", "published-print", "published-online", "created"):
        dp = (item.get(k) or {}).get("date-parts") or []
        if dp and dp[0] and dp[0][0]:
            return int(dp[0][0])
    return None


def resolve_dois(client: PoliteClient, dois: set[str], max_new: int = 0):
    done = {r["doi"] for r in jsonl_read(CR_CACHE)}
    todo = sorted(d for d in dois if d not in done)
    if max_new:
        todo = todo[:max_new]
    prefixes = {r["prefix"]: r["is_crossref"] for r in jsonl_read(CR_PREFIX_CACHE)}
    batch_ok = [d for d in todo if FILTER_SAFE.match(d) and "," not in d]
    single = [d for d in todo if d not in set(batch_ok)]
    print(f"[crossref] {len(todo)} new DOIs ({len(batch_ok)} batchable, {len(single)} single)", flush=True)

    def prefix_is_crossref(doi: str) -> bool | None:
        pre = doi.split("/")[0]
        if pre in prefixes:
            return prefixes[pre]
        r = client.get(f"https://api.crossref.org/prefixes/{pre}")
        val = True if r["status"] == 200 else (False if r["status"] == 404 else None)
        prefixes[pre] = val
        jsonl_append(CR_PREFIX_CACHE, {"prefix": pre, "is_crossref": val, "status": r["status"]})
        return val

    for i in range(0, len(batch_ok), 50):
        chunk = batch_ok[i: i + 50]
        r = client.get("https://api.crossref.org/works",
                       {"filter": ",".join(f"doi:{d}" for d in chunk), "rows": len(chunk),
                        "select": "DOI,issued,created,published-print,published-online"})
        found = {}
        if r["status"] == 200:
            try:
                for it in json.loads(r["text"])["message"]["items"]:
                    found[it["DOI"].lower()] = _year_of(it)
            except Exception:
                pass
        elif r["status"] != 400:
            print(f"[crossref] batch status {r['status']} -- skipping chunk", flush=True)
            continue
        for d in chunk:
            if d in found:
                jsonl_append(CR_CACHE, {"doi": d, "exists": True, "year": found[d], "agency_checked": True, "status": 200})
            else:
                if r["status"] == 400:   # filter rejected -> single lookups below
                    single.append(d)
                    continue
                isc = prefix_is_crossref(d)
                jsonl_append(CR_CACHE, {"doi": d, "exists": (False if isc else None), "year": None,
                                        "agency_checked": bool(isc), "status": 404 if isc else -2})
    for d in single:
        r = client.get("https://api.crossref.org/works/" + urllib.parse.quote(d, safe=""))
        if r["status"] == 200:
            try:
                y = _year_of(json.loads(r["text"])["message"])
            except Exception:
                y = None
            jsonl_append(CR_CACHE, {"doi": d, "exists": True, "year": y, "agency_checked": True, "status": 200})
        elif r["status"] == 404:
            isc = prefix_is_crossref(d)
            jsonl_append(CR_CACHE, {"doi": d, "exists": (False if isc else None), "year": None,
                                    "agency_checked": bool(isc), "status": 404 if isc else -2})
        else:
            jsonl_append(CR_CACHE, {"doi": d, "exists": None, "year": None, "agency_checked": False, "status": r["status"]})


# ----------------------------------------------------------------------------- arXiv
def resolve_arxiv(client: PoliteClient, ids: set[str], max_new: int = 0):
    done = {r["arxiv_id"] for r in jsonl_read(AX_CACHE)}
    todo = sorted(a for a in ids if a not in done and re.fullmatch(r"(\d{4}\.\d{4,5}|[a-z\-]+(?:\.[a-z]{2})?/\d{7})", a))
    if max_new:
        todo = todo[:max_new]
    print(f"[arxiv] {len(todo)} new ids", flush=True)
    for i in range(0, len(todo), 50):
        chunk = todo[i: i + 50]
        r = client.get("https://export.arxiv.org/api/query", {"id_list": ",".join(chunk), "max_results": len(chunk)})
        found = {}
        if r["status"] == 200:
            try:
                root = ET.fromstring(r["text"])
                for e in root.findall(f"{ATOM}entry"):
                    i_ = (e.findtext(f"{ATOM}id") or "").strip()
                    m = re.search(r"arxiv\.org/abs/(.+?)v\d+$", i_)
                    if not m:
                        continue
                    pub = (e.findtext(f"{ATOM}published") or "")[:4]
                    found[m.group(1).lower()] = int(pub) if pub.isdigit() else None
            except ET.ParseError:
                pass
        else:
            print(f"[arxiv] status {r['status']} -- skipping chunk", flush=True)
            continue
        for a in chunk:
            if a in found:
                jsonl_append(AX_CACHE, {"arxiv_id": a, "exists": True, "year": found[a]})
            else:
                jsonl_append(AX_CACHE, {"arxiv_id": a, "exists": False, "year": None})


# ----------------------------------------------------------------------------- GitHub
def resolve_github(client: PoliteClient, repos: set[str], max_new: int = 0, seed: int = 20260911):
    done = {r["repo"] for r in jsonl_read(GH_CACHE)}
    todo = sorted(r for r in repos if r not in done)
    rng = np.random.default_rng(seed)
    rng.shuffle(todo)
    if max_new:
        todo = todo[:max_new]
    print(f"[github] {len(todo)} new repos (60/h budget)", flush=True)
    for repo in todo:
        r = client.get(f"https://api.github.com/repos/{repo}", accept="application/vnd.github+json")
        st = r["status"]
        rec = {"repo": repo, "status": st, "exists": None, "size_kb": None, "pushed_at": None, "full_name": None}
        if st == 200:
            try:
                j = json.loads(r["text"])
                rec.update({"exists": bool(j.get("size", 0) > 0), "size_kb": j.get("size"),
                            "pushed_at": j.get("pushed_at"), "full_name": j.get("full_name")})
            except Exception:
                rec["exists"] = True
        elif st == 404:
            rec["exists"] = False
        elif st == 403 or st == 429:
            reset = r.get("headers", {}).get("x-ratelimit-reset")
            wait = max(60.0, float(reset) - time.time() + 5) if reset else 900.0
            print(f"[github] rate-limited; sleeping {wait/60:.1f} min", flush=True)
            # do not cache the 403; retry this repo after the reset window
            time.sleep(min(wait, 3900))
            r = client.get(f"https://api.github.com/repos/{repo}", accept="application/vnd.github+json", cache=False)
            st = r["status"]
            rec["status"] = st
            if st == 200:
                j = json.loads(r["text"])
                rec.update({"exists": bool(j.get("size", 0) > 0), "size_kb": j.get("size"),
                            "pushed_at": j.get("pushed_at"), "full_name": j.get("full_name")})
            elif st == 404:
                rec["exists"] = False
        jsonl_append(GH_CACHE, rec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", default="crossref,arxiv,github")
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--max-new", type=int, default=0)
    a = ap.parse_args()
    what = set(a.what.split(","))
    client = PoliteClient()
    while True:
        ids = collect_identifiers()
        print(f"[ids] dois={len(ids['dois'])} arxiv={len(ids['arxiv'])} repos={len(ids['repos'])}", flush=True)
        if "crossref" in what:
            resolve_dois(client, ids["dois"], a.max_new)
        if "arxiv" in what:
            resolve_arxiv(client, ids["arxiv"], a.max_new)
        if "github" in what:
            resolve_github(client, ids["repos"], a.max_new)
        if not a.loop:
            break
        log = (OUT / "logs" / "parse_pdf.log")
        if log.exists() and "[parse] DONE" in log.read_text()[-500:]:
            # one final pass already happened above; exit
            break
        time.sleep(120)
    print("[resolve] DONE", flush=True)


if __name__ == "__main__":
    main()
