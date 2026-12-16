#!/usr/bin/env python3
"""V-exec (EXTERNAL, executable) press-release editorial-pickup ("press_verdict")
feature builder: checks a release's OWN stated ticker + fiscal figures against
the issuing company's OWN SEC XBRL filings (EDGAR companyfacts), via the
network-allowed data.sec.gov / www.sec.gov endpoints (rate-limited,
disk-cached -- see edgar_client.py).

Never touches article-side text, pickup counts, or the judgement/label
column as a FEATURE input (judgement is carried through for the readout
script's AUC computation only).

Outputs:
  outputs/vexec/press_edgar/features.parquet   (id col = "id")
  outputs/vexec/press_edgar/manifest.json      (column -> class/procedure/inputs/coverage)
  outputs/vexec/press_edgar/audit.csv          (per-figure: release id, concept,
                                                 stated value, XBRL value, period, verdict)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figure_grammar as fg  # noqa: E402
import ticker_map  # noqa: E402
import xbrl_match  # noqa: E402
from edgar_client import get_companyfacts, get_submissions  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[3]
POP_PATH = REPO_ROOT / "methods/taste_decomposition/closure/press_verdict/press_verdict_population.csv"
DATES_PATH = REPO_ROOT / "methods/taste_decomposition/closure/press_verdict/press_release_dates.csv"
OUT_DIR = REPO_ROOT / "outputs/vexec/press_edgar"
FEATURES_PATH = OUT_DIR / "features.parquet"
MANIFEST_PATH = OUT_DIR / "manifest.json"
AUDIT_PATH = OUT_DIR / "audit.csv"

NON_CHECKABLE_VERDICTS = {"excluded_non_gaap", "excluded_guidance", "excluded_non_earnings_context",
                           "no_cik", "no_period", "no_companyfacts", "no_fact_found"}
CHECKABLE_VERDICTS = {"match", "mismatch"}


def _fmt_period(period):
    if period is None:
        return None
    if period.get("end_date"):
        return f"{period['type']}(end={period['end_date']})"
    if period["type"] == "quarter":
        return f"Q{period.get('quarter')} {period.get('year')}"
    return f"FY {period.get('year')}"


def process_release(rid, text, release_date_iso, companyfacts_cache, submissions_cache):
    tickers = ticker_map.extract_tickers(text)
    resolved = []
    for t in tickers:
        r = ticker_map.resolve_symbol(t["symbol"])
        if r:
            resolved.append({"symbol": t["symbol"], "exchange": t["exchange"], "cik": r["cik"], "title": r["title"]})

    cik = resolved[0]["cik"] if resolved else None
    companyfacts = None
    fiscal_year_end = None
    if cik is not None:
        if cik not in companyfacts_cache:
            companyfacts_cache[cik] = get_companyfacts(cik)
        companyfacts = companyfacts_cache[cik]
        if cik not in submissions_cache:
            sub = get_submissions(cik)
            submissions_cache[cik] = sub.get("fiscalYearEnd") if sub else None
        fiscal_year_end = submissions_cache[cik]

    figures = fg.extract_figures(text)
    earnings_context = fg.is_earnings_release_context(text)
    audit_rows = []
    n_match = 0
    n_mismatch = 0
    n_checkable = 0

    for fig in figures:
        concept = fig["concept"]
        row = {
            "id": rid, "concept": concept, "qualifier": fig["qualifier"],
            "is_comparison": fig["is_comparison"], "is_guidance": fig.get("is_guidance", False),
            "stated_value": fig["value"],
            "raw_text": fig["raw_text"], "period": _fmt_period(fig["period"]),
            "period_source": fig.get("period_source"),
        }
        if fig["qualifier"] == "non-gaap":
            row.update(verdict="excluded_non_gaap", xbrl_value=None, tag_used=None, diff=None, tol=None)
        elif fig.get("is_guidance"):
            row.update(verdict="excluded_guidance", xbrl_value=None, tag_used=None, diff=None, tol=None)
        elif not earnings_context:
            row.update(verdict="excluded_non_earnings_context", xbrl_value=None, tag_used=None, diff=None, tol=None)
        elif cik is None:
            row.update(verdict="no_cik", xbrl_value=None, tag_used=None, diff=None, tol=None)
        elif fig["period"] is None or fig["period"].get("year") is None:
            row.update(verdict="no_period", xbrl_value=None, tag_used=None, diff=None, tol=None)
        else:
            res = xbrl_match.find_fact(companyfacts, concept, fig["period"], release_date_iso, fiscal_year_end)
            if res["status"] == "matched":
                xval = res["fact"]["val"]
                ok, diff, tol = xbrl_match.compare_value(
                    fig["value"], fig["decimals"], fig["unit_mult"], xval, fg.CONCEPTS[concept]["amount_kind"]
                )
                verdict = "match" if ok else "mismatch"
                n_checkable += 1
                if verdict == "match":
                    n_match += 1
                else:
                    n_mismatch += 1
                row.update(verdict=verdict, xbrl_value=xval, tag_used=res["tag_used"],
                           diff=diff, tol=tol, match_method=res.get("match_method"),
                           accn=res["fact"].get("accn"), fact_filed=res["fact"].get("filed"),
                           fact_form=res["fact"].get("form"))
            elif res.get("reason") == "no_companyfacts_on_file":
                row.update(verdict="no_companyfacts", xbrl_value=None, tag_used=None, diff=None, tol=None)
            else:
                row.update(verdict="no_fact_found", xbrl_value=None, tag_used=None, diff=None, tol=None,
                           reason=res.get("reason"))
        audit_rows.append(row)

    n_stated = len(figures)
    share_match = (n_match / n_checkable) if n_checkable else float("nan")
    any_mismatch = float(n_mismatch > 0) if n_checkable else float("nan")
    ticker_resolves = float(len(resolved) > 0) if tickers else float("nan")

    feat_row = {
        "id": rid,
        "n_tickers": len(tickers),
        "ticker_cik_resolves": ticker_resolves,
        "resolved_cik": resolved[0]["cik"] if resolved else None,
        "resolved_ticker": resolved[0]["symbol"] if resolved else None,
        "is_earnings_release_context": earnings_context,
        "n_stated_figures": n_stated,
        "n_checkable_figures": n_checkable,
        "share_figures_match_xbrl": share_match,
        "any_figure_mismatch": any_mismatch,
    }
    return feat_row, audit_rows


def main():
    pop = pd.read_csv(POP_PATH, dtype={"id": str})
    dates = pd.read_csv(DATES_PATH, dtype={"id": str})
    date_map = dict(zip(dates["id"], dates["date"]))

    companyfacts_cache = {}
    submissions_cache = {}
    feat_rows = []
    all_audit_rows = []
    n = len(pop)
    for i, r in enumerate(pop.itertuples(index=False)):
        rid = r.id
        text = r.text
        release_date_iso = date_map.get(rid)
        feat_row, audit_rows = process_release(rid, text, release_date_iso, companyfacts_cache, submissions_cache)
        feat_row.update({
            "group": r.group, "split": r.split, "dense_split": r.dense_split,
            "judgement": r.judgement, "release_date": release_date_iso,
        })
        feat_rows.append(feat_row)
        all_audit_rows.extend(audit_rows)
        if (i + 1) % 200 == 0 or (i + 1) == n:
            print(f"[{i + 1}/{n}] unique CIKs fetched so far: {len(companyfacts_cache)}", file=sys.stderr)

    feat = pd.DataFrame(feat_rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    feat.to_parquet(FEATURES_PATH, index=False)

    audit = pd.DataFrame(all_audit_rows)
    audit.to_csv(AUDIT_PATH, index=False)

    n_releases = len(feat)
    n_has_ticker = int((feat["n_tickers"] > 0).sum())
    n_cik_resolved = int((feat["ticker_cik_resolves"] == 1.0).sum())
    n_unique_ciks_resolved = int(feat.loc[feat["ticker_cik_resolves"] == 1.0, "resolved_cik"].nunique())
    n_have_stated_figure = int((feat["n_stated_figures"] > 0).sum())
    n_have_checkable_figure = int((feat["n_checkable_figures"] > 0).sum())

    manifest = {
        "population_file": str(POP_PATH.relative_to(REPO_ROOT)),
        "row_id_column": "id",
        "group_column": "group",
        "label_column": "judgement",
        "n_releases": n_releases,
        "network": {
            "allowed_hosts": ["data.sec.gov", "www.sec.gov"],
            "user_agent": "norm-research vexec audit contact@example.org",
            "rate_limit": "<=5 requests/sec (sequential process, 200ms min interval)",
            "cache_dir": "outputs/vexec/press_edgar/cache/",
            "n_unique_ciks_queried_for_companyfacts": len(companyfacts_cache),
            "n_unique_ciks_queried_for_submissions_fiscalyearend": len(submissions_cache),
        },
        "funnel": {
            "1_has_ticker_mention": {"n": n_has_ticker, "share": n_has_ticker / n_releases},
            "2_ticker_cik_resolves": {"n": n_cik_resolved, "share": n_cik_resolved / n_releases,
                                       "n_unique_ciks": n_unique_ciks_resolved},
            "3_has_stated_figure": {"n": n_have_stated_figure, "share": n_have_stated_figure / n_releases},
            "4_has_checkable_figure": {"n": n_have_checkable_figure, "share": n_have_checkable_figure / n_releases},
        },
        "figure_level_counts": {
            "n_total_figures_extracted": int(len(audit)),
            "verdict_counts": audit["verdict"].value_counts().to_dict() if len(audit) else {},
        },
        "columns": {
            "id": {"class": "ID", "procedure": "row identifier, verbatim from population CSV `id` column.",
                   "inputs": "population.csv", "coverage": 1.0},
            "group": {"class": "METADATA", "procedure": "issuing-organization/source tag; GroupKFold key only.",
                      "inputs": "population.csv", "coverage": 1.0},
            "split": {"class": "METADATA", "procedure": "cell's own fit_mine/monitor split, bookkeeping only.",
                      "inputs": "population.csv", "coverage": 1.0},
            "dense_split": {"class": "METADATA", "procedure": "cell's own dense-model split, bookkeeping only.",
                            "inputs": "population.csv", "coverage": 1.0},
            "judgement": {"class": "LABEL", "procedure": "editorial-pickup label; used ONLY by readout.py for AUC, never as a feature.",
                          "inputs": "population.csv", "coverage": 1.0},
            "release_date": {"class": "METADATA",
                              "procedure": "release's own dateline (ISO8601), joined from press_release_dates.csv by id; used to disambiguate which XBRL filing (of several reporting the same period, e.g. an original 10-Q vs. a later 10-K/A restatement) is 'as originally reported' at press-release time.",
                              "inputs": "press_release_dates.csv", "coverage": round(float(feat["release_date"].notna().mean()), 4)},
            "n_tickers": {"class": "SURFACE",
                          "procedure": "count of '(EXCHANGE: SYMBOL)' mentions in the release's OWN text (regex reused verbatim from methods/vexec/press/checks.py::_TICKER_RE).",
                          "inputs": "text", "coverage": round(float((feat["n_tickers"] > 0).mean()), 4)},
            "ticker_cik_resolves": {"class": "EXEC",
                                     "procedure": "1.0 if the release's (first) stated ticker symbol resolves to a real SEC filer CIK via www.sec.gov/files/company_tickers.json (an external, SEC-maintained identity registry the release's author does not control); 0.0 if it does not resolve; NaN if no ticker mention is present. This is a deterministic external existence check on a stated identity claim.",
                                     "inputs": "text + SEC company_tickers.json",
                                     "coverage": round(float(feat["n_tickers"].gt(0).mean()), 4)},
            "resolved_cik": {"class": "METADATA", "procedure": "the resolved 10-digit CIK (int) for bookkeeping/audit only, not a model feature.",
                              "inputs": "ticker_cik_resolves", "coverage": round(float(feat["resolved_cik"].notna().mean()), 4)},
            "resolved_ticker": {"class": "METADATA", "procedure": "the ticker symbol used for resolution, bookkeeping only.",
                                 "inputs": "text", "coverage": round(float(feat["resolved_ticker"].notna().mean()), 4)},
            "is_earnings_release_context": {"class": "METADATA",
                                             "procedure": "True if the release's own headline/lead (first 800 chars) reads as an actual financial-results announcement (regex hallmarks: 'X Reports Q1 ... Results', 'X Announces Financial Results for ...', etc.). A resolved ticker does not imply the release is ABOUT that company's own reported financial performance (e.g. a partnership announcement or a regulatory consent-order notice can mention a ticker too); figures in a release that fails this gate are excluded from XBRL comparison (verdict=excluded_non_earnings_context) even if a figure/period/fact would otherwise be found, since the figure is very often describing something else entirely (a market-size stat, a settlement amount, another company's number). Not a model feature.",
                                             "inputs": "text", "coverage": round(float(feat["is_earnings_release_context"].mean()), 4)},
            "n_stated_figures": {"class": "SURFACE",
                                  "procedure": "count of financial figures (revenue/net sales, net income/loss, diluted/basic/unspecified-basis EPS, operating income/loss, cash and cash equivalents -- both the release's OWN primary figure and any paired 'compared to $Y in <period>' comparison figure) matched by the deterministic grammar in figure_grammar.py. Presence-only -- SURFACE.",
                                  "inputs": "text", "coverage": round(float((feat["n_stated_figures"] > 0).mean()), 4)},
            "n_checkable_figures": {"class": "SURFACE",
                                     "procedure": "of n_stated_figures, the count for which (a) the release passes the is_earnings_release_context gate, (b) it is not forward-looking guidance/outlook language, (c) the release's ticker resolved to a CIK, (d) the figure's stated period was parsed, (e) that company's XBRL companyfacts contains a fact for the matching us-gaap concept and period (matched by exact end-date +/-5 days & duration-class for an explicit stated date; by the filer's OWN fiscal-quarter-end date, derived from SEC submissions' fiscalYearEnd, when the period is stated as '<quarter> of FISCAL <year>' for a non-calendar-fiscal-year filer; else by SEC's calendar-normalized 'frame' field), so a match/mismatch comparison was actually possible. Non-GAAP/adjusted/pro-forma/core-tagged figures are excluded here by construction (see caveats) even when a fact would technically be found, since they are not what the us-gaap GAAP concept tags. Presence-only -- SURFACE.",
                                     "inputs": "text + SEC companyfacts + SEC submissions", "coverage": round(float((feat["n_checkable_figures"] > 0).mean()), 4)},
            "share_figures_match_xbrl": {"class": "EXEC",
                                          "procedure": "of n_checkable_figures, the share whose stated value agrees with the matched XBRL fact within tolerance (rounding to the figure's own stated precision, plus 1% relative for dollar amounts / $0.01 flat for EPS). NaN when n_checkable_figures==0. This is the core external certification: does the release's own stated number agree with the SAME company's own regulatory filing?",
                                          "inputs": "text + SEC companyfacts", "coverage": round(float((feat["n_checkable_figures"] > 0).mean()), 4)},
            "any_figure_mismatch": {"class": "EXEC",
                                     "procedure": "1.0 if >=1 checkable figure disagrees with its matched XBRL fact beyond tolerance, else 0.0; NaN when n_checkable_figures==0.",
                                     "inputs": "text + SEC companyfacts", "coverage": round(float((feat["n_checkable_figures"] > 0).mean()), 4)},
        },
    }

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, default=str))
    print(f"wrote {FEATURES_PATH} ({len(feat)} rows, {len(feat.columns)} cols)")
    print(f"wrote {AUDIT_PATH} ({len(audit)} rows)")
    print(f"wrote {MANIFEST_PATH}")
    print(json.dumps(manifest["funnel"], indent=2))
    print(json.dumps(manifest["figure_level_counts"], indent=2))


if __name__ == "__main__":
    main()
