#!/usr/bin/env python3
"""STEP 1d -- PDF -> text + geometric word-rows (local, pymupdf), resumable.

For every acquired PDF writes cache/text/<arxiv_id>v<k>.v2.json.gz with
  pages:  list[str]   page texts (pymupdf "text" mode, reading order)
  rows:   list[dict]  {"p": page, "y": baseline, "t": [[x0, x1, word], ...]}  -- words
                      grouped into geometric lines by y-centre (2.5 pt bins) and sorted
                      by x.  ICLR is single-column, so a geometric line == a table row;
                      this is what the table-arithmetic check reads (pymupdf's own
                      find_tables() had poor recall on these PDFs and was dropped).
  n_pages, n_pages_parsed, n_chars, parser
The reference section and the abstract are located downstream (checks.py), not here.
Never overwrites an existing parse (delete the file to re-parse).
"""
from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

import fitz  # pymupdf

from common import OUT, TEXT_CACHE, jsonl_read

ACQ = OUT / "acquisition.jsonl"
ACQ_DEV = OUT / "acquisition_dev.jsonl"


def geometric_rows(page, page_no: int, ybin: float = 2.5) -> list[dict]:
    words = page.get_text("words")  # x0,y0,x1,y1,word,block,line,wordno
    if not words:
        return []
    ws = sorted(words, key=lambda w: ((w[1] + w[3]) / 2.0, w[0]))
    rows, cur, cur_y = [], [], None
    for w in ws:
        yc = (w[1] + w[3]) / 2.0
        if cur_y is None or abs(yc - cur_y) <= ybin:
            cur.append(w)
            cur_y = yc if cur_y is None else (cur_y * (len(cur) - 1) + yc) / len(cur)
        else:
            rows.append((cur_y, cur))
            cur, cur_y = [w], yc
    if cur:
        rows.append((cur_y, cur))
    out = []
    for y, ws_ in rows:
        ws_ = sorted(ws_, key=lambda w: w[0])
        out.append({"p": page_no, "y": round(y, 1), "t": [[round(w[0], 1), round(w[2], 1), w[4]] for w in ws_]})
    return out


def parse_one(pdf_path: Path, max_pages: int = 60) -> dict:
    doc = fitz.open(pdf_path)
    pages, rows = [], []
    n = min(len(doc), max_pages)
    for i in range(n):
        pg = doc[i]
        try:
            pages.append(pg.get_text("text"))
        except Exception:
            pages.append("")
        try:
            rows.extend(geometric_rows(pg, i))
        except Exception:
            pass
    out = {"n_pages": len(doc), "n_pages_parsed": n, "n_chars": sum(len(p) for p in pages),
           "parser": f"pymupdf {fitz.version[0]}", "pages": pages, "rows": rows}
    doc.close()
    return out


def text_path(arxiv_id: str, k: int) -> Path:
    return TEXT_CACHE / f"{arxiv_id.replace('/', '_')}v{k}.v2.json.gz"


def acquired_records() -> list[dict]:
    """All pdf_ok acquisition records (main + dev file), de-duplicated by pid (first wins)."""
    seen, out = set(), []
    for p in (ACQ, ACQ_DEV):
        for r in jsonl_read(p):
            if r.get("pid") in seen:
                continue
            seen.add(r["pid"])
            out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--loop", action="store_true", help="keep polling acquisition.jsonl for new PDFs")
    a = ap.parse_args()
    n_done = 0
    t0 = time.time()
    while True:
        recs = [r for r in acquired_records() if r.get("pdf_ok")]
        todo = [r for r in recs if not text_path(r["arxiv_id"], r["chosen_version"]).exists()]
        if a.limit:
            todo = todo[: a.limit]
        for r in todo:
            p = Path(r["pdf_path"])
            tp = text_path(r["arxiv_id"], r["chosen_version"])
            try:
                d = parse_one(p)
                d["pid"] = r["pid"]
                d["arxiv_id"] = r["arxiv_id"]
                d["version"] = r["chosen_version"]
            except Exception as ex:
                d = {"pid": r["pid"], "arxiv_id": r["arxiv_id"], "version": r["chosen_version"],
                     "error": repr(ex)[:300], "pages": [], "rows": [], "n_pages": 0, "n_chars": 0}
            with gzip.open(tp, "wt") as f:
                json.dump(d, f)
            n_done += 1
            if n_done % 50 == 0:
                print(f"[parse] {n_done} parsed, {(time.time()-t0)/60:.1f}m", flush=True)
        if not a.loop or a.limit:
            break
        log = (OUT / "logs" / "fetch_arxiv.log")
        finished = log.exists() and "[fetch] DONE" in log.read_text()[-2000:]
        if finished and not todo:
            break
        time.sleep(60)
    print(f"[parse] DONE {n_done} new parses", flush=True)


if __name__ == "__main__":
    main()
