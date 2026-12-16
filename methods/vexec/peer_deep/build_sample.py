#!/usr/bin/env python3
"""STEP 1b -- label-blind, year-stratified paper sample for full-text acquisition.

Whole-cell acquisition (28,402 verdict papers at >=6 s/paper on export.arxiv.org)
is outside the budget, so we draw:
  * VERDICT sample: N_V rows of vat_3y/verdict.jsonl, stratified by ICLR year
    (proportional allocation with a floor), sampled WITHOUT looking at `judgement`.
  * CURATION supplement: N_C rows of vat_3y/curation.jsonl not already in the verdict
    sample, stratified by year, label-blind w.r.t. the oral/spotlight label.
    (curation ids are a subset of verdict ids; every curation paper is accepted, so
    the supplement is NEVER used for the verdict readout.)
  * REVEALED supplement: N_R labelled rows of vat_3y/revealed.jsonl not already
    covered through the curation join (ntitle), stratified by year, label-blind.

Output: outputs/vexec/peer_deep/sample.parquet  (one row per paper to fetch)
  pid, title, year, abstract, doi, arxiv_id_from_doi,
  in_verdict_sample, in_curation_sample, in_revealed_sample, sample_source
Labels are NOT written to this file.
"""
from __future__ import annotations

import argparse
import re

import numpy as np
import pandas as pd

from common import OUT, PEER, load_cells, norm_title

SEED = 20260911


def stratified(df: pd.DataFrame, n: int, year_col: str, rng: np.random.Generator, floor: int = 40) -> pd.DataFrame:
    """Proportional-to-size allocation over years with a per-year floor; label-blind."""
    df = df.copy()
    counts = df[year_col].value_counts()
    alloc = {}
    for y, c in counts.items():
        alloc[y] = min(c, max(floor, int(round(n * c / len(df)))))
    # trim to n keeping proportions
    tot = sum(alloc.values())
    if tot > n:
        scale = n / tot
        alloc = {y: max(min(counts[y], floor), int(a * scale)) for y, a in alloc.items()}
    parts = []
    for y, a in alloc.items():
        sub = df[df[year_col] == y]
        idx = rng.choice(sub.index.values, size=min(a, len(sub)), replace=False)
        parts.append(sub.loc[idx])
    return pd.concat(parts).sort_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-verdict", type=int, default=2400)
    ap.add_argument("--n-curation", type=int, default=600)
    ap.add_argument("--n-revealed", type=int, default=500)
    a = ap.parse_args()
    rng = np.random.default_rng(SEED)
    cells = load_cells()

    titles = pd.read_csv(PEER / "unified_papers.csv.gz", usecols=["paper_id", "title", "abstract"])
    t_by_id = dict(zip(titles.paper_id, titles.title))
    abs_by_id = dict(zip(titles.paper_id, titles.abstract))

    # ---------------- verdict
    V = pd.DataFrame([{"pid": r["id"], "year": int(float(r["year"])), "ntitle_v": r["ntitle"]} for r in cells["verdict"]])
    V["title"] = V.pid.map(t_by_id)
    V["abstract"] = V.pid.map(abs_by_id)
    assert V.title.notna().all()
    Vs = stratified(V, a.n_verdict, "year", rng)
    Vs["in_verdict_sample"] = True

    # ---------------- curation (ids subset of verdict ids)
    C = pd.DataFrame([{"pid": r["id"], "year": int(float(r["year"])), "ntitle": r["ntitle"]} for r in cells["curation"]])
    C["title"] = C.pid.map(t_by_id)
    C["abstract"] = C.pid.map(abs_by_id)
    c_in_v = set(C.pid) & set(Vs.pid)
    Cs = stratified(C[~C.pid.isin(c_in_v)], a.n_curation, "year", rng)
    Cs["in_curation_sample"] = True

    # ---------------- revealed (openalex ids; join to curation by ntitle; DOI from v2 csv)
    v2 = pd.read_csv(PEER / "openalex_citations/openalex_citations_v2.csv.gz", usecols=["id", "doi", "title"])
    doi_by_id = dict(zip(v2.id, v2.doi))
    title_by_oaid = dict(zip(v2.id, v2.title))
    ctitle2pid = dict(zip(C.ntitle, C.pid))
    R = []
    for r in cells["revealed"]:
        j = r.get("judgement")
        try:
            ok = int(float(j)) in (0, 1)
        except (TypeError, ValueError):
            ok = False
        if not ok:
            continue  # unlabelled mid-tercile rows are not in the modelled population
        R.append({"oaid": r["id"], "year": int(float(r["year"])), "ntitle": r["ntitle"],
                  "doi": doi_by_id.get(r["id"]), "title": title_by_oaid.get(r["id"]),
                  "cur_pid": ctitle2pid.get(r["ntitle"])})
    R = pd.DataFrame(R)
    R["pid"] = R.cur_pid.fillna(R.oaid)
    covered = set(Vs.pid) | set(Cs.pid)
    R_uncov = R[~R.pid.isin(covered)]
    Rs = stratified(R_uncov, a.n_revealed, "year", rng)
    Rs["in_revealed_sample"] = True

    # ---------------- union
    rows = {}
    for df, src in ((Vs, "verdict"), (Cs, "curation"), (Rs, "revealed")):
        for _, r in df.iterrows():
            rec = rows.setdefault(r.pid, {"pid": r.pid, "title": r.title, "year": int(r.year),
                                          "abstract": r.get("abstract"), "doi": None,
                                          "in_verdict_sample": False, "in_curation_sample": False,
                                          "in_revealed_sample": False, "sample_source": src})
            rec[f"in_{src}_sample"] = True
            if src == "revealed":
                rec["doi"] = r.doi
                if rec["title"] is None or (isinstance(rec["title"], float)):
                    rec["title"] = r.title
    S = pd.DataFrame(list(rows.values()))
    # every curation member of the verdict sample is (label-blind) a curation-cell paper;
    # every revealed-labelled paper in the verdict/curation sample is a revealed-cell paper.
    S.loc[S.pid.isin(set(C.pid)), "in_curation_sample"] = True
    rl = dict(zip(R.pid, R.doi))
    S.loc[S.pid.isin(set(R.pid)), "in_revealed_sample"] = True
    S["doi"] = [d if d is not None and isinstance(d, str) else rl.get(p) for p, d in zip(S.pid, S.doi)]

    def arxiv_from_doi(d):
        if not isinstance(d, str):
            return None
        m = re.search(r"10\.48550/arxiv\.(\d{4}\.\d{4,5}|[a-z\-]+/\d{7})", d, re.I)
        return m.group(1) if m else None
    S["arxiv_id_from_doi"] = S.doi.map(arxiv_from_doi)
    S["ntitle"] = S.title.map(norm_title)
    S = S.sort_values(["sample_source", "year", "pid"]).reset_index(drop=True)
    out = OUT / "sample.parquet"
    S.to_parquet(out, index=False)
    print(f"sample: {len(S)} papers -> {out}")
    print(S.groupby("sample_source").size().to_dict())
    print("in_verdict", int(S.in_verdict_sample.sum()), "in_curation", int(S.in_curation_sample.sum()),
          "in_revealed", int(S.in_revealed_sample.sum()), "arxiv-from-doi", int(S.arxiv_id_from_doi.notna().sum()))
    print(S.groupby("year").size().to_dict())


if __name__ == "__main__":
    main()
