#!/usr/bin/env python3
"""STEP 1c -- acquire PRE-DECISION full texts from arXiv (export.arxiv.org only).

Why arXiv and not OpenReview: on 2026-09-09 every OpenReview endpoint that serves
notes / PDFs / attachments (api2, api v1, openreview.net/pdf) answers HTTP 403
`ChallengeRequiredError` to unauthenticated clients and no credentials exist in the
environment, so the documented OpenReview API v2 route is closed.  export.arxiv.org
(the documented programmatic host) answers title search, version-pinned metadata and
version-pinned PDF downloads.

Per paper (sequential; >= 3 s between arXiv calls as arXiv's API terms request):
  1. LOCATE  -- if the OpenAlex DOI is an arXiv DOI (revealed cell) use it; else
     `search_query=ti:"<title>"` and accept an entry whose normalised title equals
     ours; else `ti:w1 AND ti:w2 ...` on the first 10 title words, same acceptance.
  2. VERSION -- choose the LATEST arXiv version dated strictly before the ICLR
     decision-notification date for the paper's ICLR year (common.ICLR_DATES).  If
     only later versions exist, take v1 and flag `post_decision_only`.  This keeps
     camera-ready edits (which exist only for accepted papers) OUT of the text.
  3. PDF     -- GET export.arxiv.org/pdf/<id>v<k> -> cache/pdf/<id>v<k>.pdf.

Resumable: one JSON line per paper in outputs/vexec/peer_deep/acquisition.jsonl;
already-done pids are skipped on restart.  Never overwrites an existing PDF.
"""
from __future__ import annotations

import argparse
import re
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from common import ICLR_DATES, OUT, PDF_CACHE, PoliteClient, jsonl_append, jsonl_read, norm_title

ATOM = "{http://www.w3.org/2005/Atom}"
API = "https://export.arxiv.org/api/query"
ACQ = OUT / "acquisition.jsonl"


def parse_entries(xml_text: str) -> list[dict]:
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []
    out = []
    for e in root.findall(f"{ATOM}entry"):
        t = (e.findtext(f"{ATOM}title") or "").strip()
        i = (e.findtext(f"{ATOM}id") or "").strip()
        if t == "Error" or not i:
            continue
        m = re.search(r"arxiv\.org/abs/(.+?)v(\d+)$", i)
        if not m:
            continue
        out.append({"arxiv_id": m.group(1), "version": int(m.group(2)),
                    "title": re.sub(r"\s+", " ", t),
                    "published": (e.findtext(f"{ATOM}published") or "")[:10],
                    "updated": (e.findtext(f"{ATOM}updated") or "")[:10]})
    return out


def clean_for_query(title: str) -> str:
    t = re.sub(r"[^A-Za-z0-9 ]+", " ", str(title))
    return re.sub(r"\s+", " ", t).strip()


def locate(client: PoliteClient, title: str, arxiv_from_doi: str | None) -> tuple[dict | None, str, int]:
    """Returns (entry, how, n_api_calls)."""
    nt = norm_title(title)
    calls = 0
    if arxiv_from_doi:
        r = client.get(API, {"id_list": arxiv_from_doi, "max_results": 1})
        calls += 1
        ents = parse_entries(r.get("text", "")) if r["status"] == 200 else []
        if ents:
            e = ents[0]
            e["title_match"] = norm_title(e["title"]) == nt
            return e, "doi", calls
    q = clean_for_query(title)
    if not q:
        return None, "none", calls
    r = client.get(API, {"search_query": f'ti:"{q}"', "max_results": 10})
    calls += 1
    ents = parse_entries(r.get("text", "")) if r["status"] == 200 else []
    for e in ents:
        if norm_title(e["title"]) == nt:
            e["title_match"] = True
            return e, "search_phrase", calls
    words = [w for w in q.split() if len(w) > 1][:10]
    # the AND-of-words fallback only pays off when the phrase query itself returned nothing
    # (e.g. punctuation broke the phrase); it never rescued a paper otherwise in the first
    # 160 fetches, so it is skipped to save one 3 s call per miss.
    if words and not ents:
        r = client.get(API, {"search_query": " AND ".join(f"ti:{w}" for w in words), "max_results": 25})
        calls += 1
        ents2 = parse_entries(r.get("text", "")) if r["status"] == 200 else []
        for e in ents2:
            if norm_title(e["title"]) == nt:
                e["title_match"] = True
                return e, "search_and", calls
    return None, "none", calls


def choose_version(client: PoliteClient, e: dict, year: int, max_probes: int = 3) -> tuple[int, str, bool, int]:
    """Latest version dated before the decision date.  Returns (k, date, post_decision_only, n_calls)."""
    # 7-day safety margin before the notification date: the public dates are approximate
    # and a camera-ready can be posted the day decisions go out.
    D = (ICLR_DATES[year][1] - timedelta(days=7)).isoformat()
    n = e["version"]
    calls = 0
    if e["updated"] and e["updated"] < D:
        return n, e["updated"], False, calls
    if e["published"] and e["published"] < D:
        # probe intermediate versions from the top down
        for k in range(n - 1, 1, -1):
            if calls >= max_probes:
                break
            r = client.get(API, {"id_list": f"{e['arxiv_id']}v{k}", "max_results": 1})
            calls += 1
            ents = parse_entries(r.get("text", "")) if r["status"] == 200 else []
            if ents and ents[0]["updated"] and ents[0]["updated"] < D:
                return k, ents[0]["updated"], False, calls
        return 1, e["published"], False, calls
    return 1, e["published"], True, calls


def download_pdf(client: PoliteClient, arxiv_id: str, k: int) -> tuple[bool, int, str]:
    safe = arxiv_id.replace("/", "_")
    p = PDF_CACHE / f"{safe}v{k}.pdf"
    if p.exists() and p.stat().st_size > 1000:
        return True, p.stat().st_size, str(p)
    r = client.get(f"https://export.arxiv.org/pdf/{arxiv_id}v{k}", binary=True, cache=False)
    if r["status"] != 200:
        return False, 0, f"status={r['status']}"
    data = open(r["path"], "rb").read()
    if not data.startswith(b"%PDF"):
        return False, len(data), "not-a-pdf"
    p.write_bytes(data)
    return True, len(data), str(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sources", default="verdict,curation,revealed")
    a = ap.parse_args()
    S = pd.read_parquet(OUT / "sample.parquet")
    order = {s: i for i, s in enumerate(a.sources.split(","))}
    S = S[S.sample_source.isin(order)].copy()
    S["_o"] = S.sample_source.map(order)
    # seeded random order WITHIN source (verdict first): any prefix of the run is then a
    # label-blind, approximately year-stratified random subsample of the sample.
    rng = np.random.default_rng(20260911)
    S["_r"] = rng.random(len(S))
    S = S.sort_values(["_o", "_r"])
    done = {r["pid"] for r in jsonl_read(ACQ)}
    todo = S[~S.pid.isin(done)]
    if a.limit:
        todo = todo.head(a.limit)
    client = PoliteClient()
    t0 = time.time()
    n_ok = 0
    print(f"[fetch] {len(done)} done, {len(todo)} to do", flush=True)
    for i, (_, row) in enumerate(todo.iterrows(), 1):
        rec = {"pid": row.pid, "year": int(row.year), "sample_source": row.sample_source,
               "ts": datetime.utcnow().isoformat(timespec="seconds")}
        try:
            e, how, c1 = locate(client, row.title, row.arxiv_id_from_doi)
            rec.update({"located_by": how, "n_calls_locate": c1})
            if e is None:
                rec.update({"arxiv_id": None, "pdf_ok": False})
            else:
                k, d, post, c2 = choose_version(client, e, int(row.year))
                ok, nb, path = download_pdf(client, e["arxiv_id"], k)
                rec.update({"arxiv_id": e["arxiv_id"], "arxiv_title": e["title"], "title_match": bool(e.get("title_match")),
                            "n_versions": e["version"], "v1_date": e["published"], "latest_date": e["updated"],
                            "chosen_version": k, "chosen_date": d, "post_decision_only": post,
                            "n_calls_version": c2, "pdf_ok": ok, "pdf_bytes": nb, "pdf_path": path if ok else None,
                            "pdf_error": None if ok else path})
                n_ok += int(ok)
        except Exception as ex:  # never lose the loop to one bad row
            rec.update({"error": repr(ex)[:300], "pdf_ok": False})
        jsonl_append(ACQ, rec)
        if i % 25 == 0 or i == len(todo):
            el = time.time() - t0
            print(f"[fetch] {i}/{len(todo)} pdf_ok={n_ok} ({n_ok/i:.2%}) elapsed={el/60:.1f}m "
                  f"rate={el/i:.1f}s/paper net={client.n_network} cached={client.n_cached}", flush=True)
    print("[fetch] DONE", flush=True)


if __name__ == "__main__":
    main()
