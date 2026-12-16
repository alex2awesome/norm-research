#!/usr/bin/env python3
"""STEP 2-3 driver -- per-paper feature matrix, manifest and audit CSVs.

Reads: sample.parquet, acquisition(.dev).jsonl, cache/text/*.v2.json.gz, the three
external caches (crossref_dois / arxiv_ids / github_repos).  Writes
  outputs/vexec/peer_deep/features.parquet     one row per SAMPLED paper (NaN where no text)
  outputs/vexec/peer_deep/manifest.json        column -> {class, procedure, inputs, coverage}
  outputs/vexec/peer_deep/funnel.json          acquisition + per-check applicability funnel
  outputs/vexec/peer_deep/audit/*.csv          per-instance rows with examples of failures
Labels are NOT read here (readout.py joins them).
"""
from __future__ import annotations

import glob
import gzip
import json
import math
from datetime import date, timedelta

import numpy as np
import pandas as pd

from checks import run_all
from common import CACHE, ICLR_DATES, OUT, AUDIT, TEXT_CACHE, jsonl_read, load_cells
from parse_pdf import acquired_records, text_path


def load_caches():
    cr = {}
    for r in jsonl_read(CACHE / "crossref_dois.jsonl"):
        cr[r["doi"]] = r
    ax = {r["arxiv_id"]: r for r in jsonl_read(CACHE / "arxiv_ids.jsonl")}
    gh = {r["repo"]: r for r in jsonl_read(CACHE / "github_repos.jsonl")}
    return cr, ax, gh


def share(num, den):
    return float(num) / den if den else float("nan")


def main():
    S = pd.read_parquet(OUT / "sample.parquet")
    # abstract fallback for revealed-only rows (OpenAlex pid): the cell text is "TITLE\n\nABSTRACT"
    cells = load_cells()
    rev_abs = {}
    for r in cells["revealed"]:
        t = str(r.get("text") or "")
        rev_abs[r["id"]] = t.split("\n\n", 1)[1] if "\n\n" in t else t
    S["abstract"] = [a if isinstance(a, str) and a.strip() else rev_abs.get(p) for p, a in zip(S.pid, S.abstract)]
    acq = {r["pid"]: r for r in acquired_records()}
    cr, ax, gh = load_caches()
    feats, audits = [], {k: [] for k in ("statcheck", "grim", "pct_identities", "improvement_claims",
                                         "table_identities", "citations", "repos", "abstract_numbers")}
    n_text = 0
    for _, row in S.iterrows():
        pid = row.pid
        f = {"pid": pid, "year": int(row.year), "sample_source": row.sample_source,
             "in_verdict_sample": bool(row.in_verdict_sample), "in_curation_sample": bool(row.in_curation_sample),
             "in_revealed_sample": bool(row.in_revealed_sample)}
        a = acq.get(pid)
        f["acq_attempted"] = a is not None
        f["arxiv_located"] = bool(a and a.get("arxiv_id"))
        f["pdf_ok"] = bool(a and a.get("pdf_ok"))
        f["post_decision_only"] = bool(a and a.get("post_decision_only")) if f["arxiv_located"] else None
        f["chosen_date"] = a.get("chosen_date") if a else None
        f["text_parsed"] = False
        if not f["pdf_ok"]:
            feats.append(f); continue
        tp = text_path(a["arxiv_id"], a["chosen_version"])
        if not tp.exists():
            feats.append(f); continue
        d = json.load(gzip.open(tp, "rt"))
        if d.get("error") or not d.get("pages") or d.get("n_chars", 0) < 2000:
            f["text_parsed"] = False
            feats.append(f); continue
        f["text_parsed"] = True
        n_text += 1
        r = run_all(d["pages"], d["rows"], row.abstract)
        f["header_says_published"] = r["header_says_published"]   # DIAGNOSTIC only
        f["header_under_review"] = r["header_under_review"]       # DIAGNOSTIC only
        margin_ok = True
        try:
            cd = date.fromisoformat(a["chosen_date"])
            margin_ok = cd < (ICLR_DATES[int(row.year)][1] - timedelta(days=7))
        except Exception:
            pass
        f["pre_decision_clean"] = bool(margin_ok and not r["header_says_published"])  # DIAGNOSTIC
        # ---- SURFACE text stats
        f["s_n_pages"] = d["n_pages"]; f["s_n_chars"] = d["n_chars"]
        f["s_n_numeric_tokens"] = r["n_numeric_tokens"]; f["s_n_pvalue_mentions"] = r["n_pvalue_mentions"]
        f["s_n_urls"] = r["repos"]["n_urls"]
        # ---- 1 statcheck
        st = r["statcheck"]
        f["n_stat_tests"] = len(st)
        f["share_p_consistent"] = share(sum(s["consistent"] for s in st), len(st))
        f["any_gross_p_error"] = float(any(s["gross"] for s in st)) if st else float("nan")
        for s in st:
            audits["statcheck"].append({"pid": pid, **{k: (json.dumps(v) if isinstance(v, list) else v) for k, v in s.items()}})
        # ---- 2 GRIM
        g = r["grim"]
        f["n_grim_checkable"] = len(g)
        f["share_grim_consistent"] = share(sum(x["consistent"] for x in g), len(g))
        f["any_grim_failure"] = float(any(not x["consistent"] for x in g)) if g else float("nan")
        for x in g:
            audits["grim"].append({"pid": pid, **x})
        # ---- 3 tables / claims / percent identities
        ti_all = r["table_identities"]
        # only the COLUMN orientation (an Avg/Total header column) is used as a feature; the
        # row orientation ("Average" row over the rows above) mis-segments too often on
        # inspection and is kept in the audit CSV only.
        ti = [t for t in ti_all if t["orient"] == "column"]
        f["n_table_identities"] = len(ti)
        f["share_table_identities_hold"] = share(sum(t["holds"] for t in ti), len(ti))
        f["n_table_identities_row_orient"] = len(ti_all) - len(ti)
        for t in ti_all:
            audits["table_identities"].append({"pid": pid, **t})
        ic = r["improvement_claims"]
        f["n_improvement_claims"] = len(ic)
        f["share_improvement_claims_hold"] = share(sum(c["holds"] for c in ic), len(ic))
        for c in ic:
            audits["improvement_claims"].append({"pid": pid, **c})
        pc = r["pct_identities"]
        f["n_pct_identities"] = len(pc)
        f["share_pct_identities_hold"] = share(sum(c["holds"] for c in pc), len(pc))
        for c in pc:
            audits["pct_identities"].append({"pid": pid, **c})
        # ---- 4 citations
        refs = r["references"]
        f["refs_found"] = refs["found"]; f["n_references"] = refs["n_entries"]
        n_doi = n_doi_checked = n_doi_ok = 0
        n_ax = n_ax_checked = n_ax_ok = 0
        n_year_pairs = n_year_mismatch = 0
        for e in refs["entries"]:
            for doi in e["dois"]:
                n_doi += 1
                cands = [doi] + [x for x in e.get("dois_alt", []) if x.startswith(doi[:12])]
                recs = [cr[c] for c in cands if c in cr]
                if not recs:
                    audits["citations"].append({"pid": pid, "kind": "doi", "id": doi, "status": "unresolved-yet",
                                                "exists": None, "resolved_year": None, "cited_year": e["cited_year"], "entry": e["text"][:200]})
                    continue
                ex = [x for x in recs if x.get("exists") is True]
                checked = any(x.get("exists") is not None for x in recs)
                if not checked:
                    audits["citations"].append({"pid": pid, "kind": "doi", "id": doi, "status": "non-crossref-agency",
                                                "exists": None, "resolved_year": None, "cited_year": e["cited_year"], "entry": e["text"][:200]})
                    continue
                n_doi_checked += 1
                ok = bool(ex)
                n_doi_ok += ok
                ry = ex[0].get("year") if ex else None
                mm = None
                if ok and ry and e["cited_year"]:
                    n_year_pairs += 1
                    mm = abs(int(ry) - int(e["cited_year"])) > 1
                    n_year_mismatch += int(mm)
                audits["citations"].append({"pid": pid, "kind": "doi", "id": doi, "status": "ok" if ok else "DEAD",
                                            "exists": ok, "resolved_year": ry, "cited_year": e["cited_year"],
                                            "year_mismatch": mm, "entry": e["text"][:200]})
            for aid in e["arxiv"]:
                n_ax += 1
                rec = ax.get(aid)
                if rec is None:
                    audits["citations"].append({"pid": pid, "kind": "arxiv", "id": aid, "status": "unresolved-yet",
                                                "exists": None, "resolved_year": None, "cited_year": e["cited_year"], "entry": e["text"][:200]})
                    continue
                n_ax_checked += 1
                ok = bool(rec.get("exists"))
                n_ax_ok += ok
                ry = rec.get("year")
                mm = None
                if ok and ry and e["cited_year"]:
                    n_year_pairs += 1
                    mm = abs(int(ry) - int(e["cited_year"])) > 1
                    n_year_mismatch += int(mm)
                audits["citations"].append({"pid": pid, "kind": "arxiv", "id": aid, "status": "ok" if ok else "DEAD",
                                            "exists": ok, "resolved_year": ry, "cited_year": e["cited_year"],
                                            "year_mismatch": mm, "entry": e["text"][:200]})
        f["n_dois"] = n_doi; f["n_dois_checked"] = n_doi_checked
        f["share_dois_resolve"] = share(n_doi_ok, n_doi_checked)
        f["n_arxiv_ids"] = n_ax; f["n_arxiv_checked"] = n_ax_checked
        f["share_arxiv_resolve"] = share(n_ax_ok, n_ax_checked)
        f["n_year_pairs"] = n_year_pairs
        f["year_mismatch_share"] = share(n_year_mismatch, n_year_pairs)
        # ---- 5 repos
        rp = r["repos"]
        f["n_repo_links"] = rp["n_repo_links"]; f["n_anon_links"] = rp["n_anon_links"]
        checked = [gh[x] for x in rp["repos"] if x in gh and gh[x].get("exists") is not None]
        f["n_repos_checked"] = len(checked)
        f["share_repos_exist"] = share(sum(1 for x in checked if x["exists"]), len(checked))
        for x in rp["repos"]:
            rec = gh.get(x)
            audits["repos"].append({"pid": pid, "repo": x, "status": rec.get("status") if rec else "unresolved-yet",
                                    "exists": rec.get("exists") if rec else None, "size_kb": rec.get("size_kb") if rec else None})
        # ---- 6 abstract numbers
        an = r["abstract_numbers"]
        f["n_abstract_numbers"] = an["n"]
        f["share_abstract_numbers_found"] = share(an["found"], an["n"])
        for it in an["items"]:
            audits["abstract_numbers"].append({"pid": pid, **it})
        feats.append(f)

    F = pd.DataFrame(feats)
    F.to_parquet(OUT / "features.parquet", index=False)
    for k, rows in audits.items():
        if rows:
            pd.DataFrame(rows).to_csv(AUDIT / f"{k}.csv", index=False)

    # ---------------- manifest
    cov = lambda c: float(F[c].notna().mean()) if c in F else 0.0
    covt = lambda c: float(F.loc[F.text_parsed == True, c].notna().mean()) if c in F else 0.0
    P = {}
    def add(col, cls, proc, inputs):
        P[col] = {"class": cls, "procedure": proc, "inputs": inputs,
                  "coverage_of_sample": round(cov(col), 4), "coverage_of_parsed": round(covt(col), 4),
                  "n_nonnull": int(F[col].notna().sum()) if col in F else 0}
    add("n_stat_tests", "SURFACE", "count of APA-style inferential statistics with a p-value", "full text")
    add("share_p_consistent", "EXEC", "statcheck: p recomputed from statistic+df (two-tailed, one-tailed accepted with flag) agrees with the reported p under its operator and printed rounding", "full text")
    add("any_gross_p_error", "EXEC", "statcheck decision error across .05, or reported p >=10x off the recomputed interval", "full text")
    add("n_grim_checkable", "SURFACE", "count of informative GRIM instances (mean with n<10^decimals; X% of N items with N<10^(decimals+2))", "full text")
    add("share_grim_consistent", "EXEC", "GRIM: reported mean / percentage attainable as k/n for integer k", "full text")
    add("any_grim_failure", "EXEC", "any GRIM-impossible mean/percentage in the paper", "full text")
    add("n_table_identities", "SURFACE", "count of Avg/Mean/Total/Sum cells found in geometric table rows with >=3 parts", "pdf word geometry")
    add("share_table_identities_hold", "EXEC", "aggregate cell equals mean/sum of its parts within printed rounding", "pdf word geometry")
    add("n_improvement_claims", "SURFACE", "count of 'from A to B ... by X (%|points|x)' sentences with a change cue", "full text")
    add("share_improvement_claims_hold", "EXEC", "|B-A|, 100|B-A|/A or B/A equals the stated X within rounding", "full text")
    add("n_pct_identities", "SURFACE", "count of 'X% (k/N)' / 'k of N (X%)' statements", "full text")
    add("share_pct_identities_hold", "EXEC", "100k/N equals X within printed rounding", "full text")
    add("n_references", "SURFACE", "reference-list entries (segmented)", "full text")
    add("n_dois", "SURFACE", "DOIs in the reference list (arXiv DOIs re-classed as arXiv ids)", "reference list")
    add("share_dois_resolve", "EXEC", "DOI exists in Crossref (only Crossref-prefix DOIs judged; line-wrap alternates accepted)", "reference list + api.crossref.org")
    add("n_arxiv_ids", "SURFACE", "arXiv identifiers in the reference list", "reference list")
    add("share_arxiv_resolve", "EXEC", "arXiv id exists (export.arxiv.org id_list)", "reference list + export.arxiv.org")
    add("year_mismatch_share", "EXEC", "|resolved year - cited year| > 1 among resolved ids with a parsed cited year", "reference list + Crossref/arXiv")
    add("n_repo_links", "SURFACE", "unique github.com/<owner>/<repo> links (non-anonymous)", "full text")
    add("n_anon_links", "SURFACE", "anonymous.4open.science / github anonymous links", "full text")
    add("share_repos_exist", "EXEC", "GitHub API: repo exists and size>0 (unauthenticated, 60/h budget => partial coverage)", "full text + api.github.com")
    add("n_abstract_numbers", "SURFACE", "numeric claims in the scored abstract (decimals, %, x, integers>=10 excl. years)", "abstract")
    add("share_abstract_numbers_found", "EXEC", "abstract number reappears verbatim in the body (abstract region excluded)", "abstract + full text")
    for c in ("s_n_pages", "s_n_chars", "s_n_numeric_tokens", "s_n_pvalue_mentions", "s_n_urls"):
        add(c, "SURFACE", "full-text statistic", "full text")
    for c in ("header_says_published", "header_under_review", "pre_decision_clean", "post_decision_only", "chosen_date",
              "acq_attempted", "arxiv_located", "pdf_ok", "text_parsed", "refs_found", "n_dois_checked", "n_arxiv_checked",
              "n_year_pairs", "n_repos_checked", "in_verdict_sample", "in_curation_sample", "in_revealed_sample", "sample_source", "year"):
        P[c] = {"class": "DIAGNOSTIC", "procedure": "coverage / provenance flag; never a model input", "inputs": "acquisition"}
    (OUT / "manifest.json").write_text(json.dumps({"built_utc": pd.Timestamp.utcnow().isoformat(), "n_rows": len(F),
                                                   "n_text_parsed": int(F.text_parsed.sum()), "columns": P}, indent=2))

    # ---------------- funnel
    fun = {}
    for cell in ("verdict", "curation", "revealed"):
        sub = F[F[f"in_{cell}_sample"] == True]
        fun[cell] = {"sampled": int(len(sub)), "acq_attempted": int(sub.acq_attempted.sum()),
                     "arxiv_located": int(sub.arxiv_located.sum()), "pdf_ok": int(sub.pdf_ok.sum()),
                     "text_parsed": int(sub.text_parsed.sum()),
                     "pre_decision_clean": int((sub.pre_decision_clean == True).sum()) if "pre_decision_clean" in sub else 0,
                     "check_applicable": {c: int(sub[c].notna().sum()) for c in P if P[c]["class"] == "EXEC" and c in sub},
                     "by_year": {int(y): {"sampled": int(len(g)), "text_parsed": int(g.text_parsed.sum())} for y, g in sub.groupby("year")}}
    (OUT / "funnel.json").write_text(json.dumps(fun, indent=2))
    print(f"features: {len(F)} rows, {int(F.text_parsed.sum())} with text -> {OUT/'features.parquet'}")
    for cell, v in fun.items():
        print(cell, {k: v[k] for k in ("sampled", "arxiv_located", "pdf_ok", "text_parsed", "pre_decision_clean")})
    print("EXEC coverage among parsed:", {c: P[c]["coverage_of_parsed"] for c in P if P[c]["class"] == "EXEC"})


if __name__ == "__main__":
    main()
