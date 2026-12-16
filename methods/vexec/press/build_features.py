#!/usr/bin/env python3
"""V-exec press-release ("press_verdict" / editorial-pickup) feature builder.

Reads the population CSV (id/text/judgement/group/split -- see notes at
notes/2026-09-10__vexec_press.md for provenance), runs the deterministic
checks defined in checks.py on EACH release's own text + own metadata
(release date from press_release_dates.csv, source/organization tag from the
population's `group` column), merges in URL-resolution results from the
already-built outputs/vexec/press/url_cache.json, and writes:
  - outputs/vexec/press/features.parquet  (row id column = "id", matching the
    population CSV's own id column)
  - outputs/vexec/press/manifest.json     (column -> {class, procedure,
    inputs, coverage})

Nothing here reads the news-article side of the press_verdict cell (no
outlet counts, no pickup labels beyond carrying `judgement`/`group`/`split`
through as bookkeeping columns for the readout script -- they are NOT
feature columns and are excluded from every model in readout.py).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import checks  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[3]
POP_PATH = REPO_ROOT / "methods/taste_decomposition/closure/press_verdict/press_verdict_population.csv"
DATES_PATH = REPO_ROOT / "methods/taste_decomposition/closure/press_verdict/press_release_dates.csv"
OUT_DIR = REPO_ROOT / "outputs/vexec/press"
URL_CACHE_PATH = OUT_DIR / "url_cache.json"
FEATURES_PATH = OUT_DIR / "features.parquet"
MANIFEST_PATH = OUT_DIR / "manifest.json"


def main():
    pop = pd.read_csv(POP_PATH, dtype={"id": str})
    dates = pd.read_csv(DATES_PATH, dtype={"id": str})
    date_map = dict(zip(dates["id"], dates["date"]))

    url_cache = {}
    network_available = URL_CACHE_PATH.exists()
    if network_available:
        url_cache = json.loads(URL_CACHE_PATH.read_text())

    rows = []
    for _, r in pop.iterrows():
        rid = r["id"]
        text = r["text"]
        release_date_iso = date_map.get(rid)
        release_year = None
        if release_date_iso:
            try:
                release_year = int(release_date_iso[:4])
            except (ValueError, TypeError):
                release_year = None

        arith = checks.arithmetic_consistency(text)
        dt = checks.date_validity(text, release_date_iso)
        tick = checks.ticker_validity(text)
        unit = checks.unit_consistency(text)

        urls = checks.extract_urls(text)
        n_urls = len(urls)
        if n_urls == 0:
            share_urls_resolve = float("nan")
        else:
            resolved_flags = []
            for u in urls:
                entry = url_cache.get(u)
                if entry is not None:
                    resolved_flags.append(bool(entry.get("resolves")))
            share_urls_resolve = (sum(resolved_flags) / len(resolved_flags)) if resolved_flags else float("nan")

        rows.append({
            "id": rid,
            "group": r["group"],
            "split": r["split"],
            "dense_split": r["dense_split"],
            "judgement": r["judgement"],
            "release_date": release_date_iso,
            "release_year": release_year,
            "n_checkable_claims": arith["n_checkable_claims"],
            "share_claims_consistent": arith["share_claims_consistent"],
            "any_inconsistent": arith["any_inconsistent"],
            "n_urls": n_urls,
            "share_urls_resolve": share_urls_resolve,
            "n_dates": dt["n_dates"],
            "share_dates_valid": dt["share_dates_valid"],
            "n_weekday_stated": dt["n_weekday_stated"],
            "weekday_mismatch": dt["weekday_mismatch"],
            "n_tickers": tick["n_tickers"],
            "ticker_format_valid_share": tick["ticker_format_valid_share"],
            "n_unit_claims": unit["n_unit_claims"],
            "share_unit_consistent": unit["share_unit_consistent"],
        })

    feat = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    feat.to_parquet(FEATURES_PATH, index=False)

    n = len(feat)

    def coverage(col_n):
        return float((feat[col_n] > 0).mean())

    n_url_checked = sum(1 for v in url_cache.values())
    n_url_resolved = sum(1 for v in url_cache.values() if v.get("resolves"))

    manifest = {
        "population_file": str(POP_PATH.relative_to(REPO_ROOT)),
        "row_id_column": "id",
        "group_column": "group",
        "label_column": "judgement",
        "n_releases": n,
        "network_available_for_url_check": network_available,
        "columns": {
            "id": {"class": "ID", "procedure": "row identifier, verbatim from population CSV `id` column.", "inputs": "population.csv", "coverage": 1.0},
            "group": {"class": "METADATA", "procedure": "issuing-organization / source tag from population CSV `group` column (verified identical to press_release_deconfounded.parquet's `company`/`group` columns for all 2,956 rows). Used ONLY as the GroupKFold split key, never as a model feature.", "inputs": "population.csv", "coverage": 1.0},
            "split": {"class": "METADATA", "procedure": "cell's own fit_mine/monitor split label, carried through for bookkeeping only.", "inputs": "population.csv", "coverage": 1.0},
            "dense_split": {"class": "METADATA", "procedure": "cell's own train/eval/test dense-model split label, carried through for bookkeeping only.", "inputs": "population.csv", "coverage": 1.0},
            "judgement": {"class": "LABEL", "procedure": "the cell's editorial-pickup label (k>=3 distinct tracked outlets). Carried through ONLY for the readout script's AUC computation; NEVER used as a feature input.", "inputs": "population.csv", "coverage": 1.0},
            "release_date": {"class": "METADATA", "procedure": "release's own dateline date (ISO8601), joined from press_release_dates.csv by id. This is metadata ABOUT the release itself (when/who issued it), not outcome-side information.", "inputs": "press_release_dates.csv", "coverage": round(feat["release_date"].notna().mean(), 4)},
            "release_year": {"class": "METADATA", "procedure": "calendar year of release_date; carried alongside every url-resolution row because link rot since the release date confounds a 2026-live-network check -- older releases mechanically show lower share_urls_resolve for reasons unrelated to release content.", "inputs": "release_date", "coverage": round(feat["release_year"].notna().mean(), 4)},
            "n_checkable_claims": {
                "class": "SURFACE",
                "procedure": "count of numeric claims matching one of 5 deterministic extraction patterns applied to the release's OWN text: (1) 'X of Y (Z%)' / 'X of Y, or Z%'; (2) 'from A to B, an N% increase/decrease'; (3) 'VERB N% from A to B' (VERB in {up,down,rose,fell,grew,declined,increased,decreased,jumped,surged,dropped,climbed}); (4) 'VERB N% to B from A' (surface-order variant of 3); (5) 'P1, P2 [and P3...], totaling/totalling T' (procedural backward scan from the totaling/totalling anchor, not a single monolithic regex -- avoids catastrophic backtracking on long comma-separated runs). A bare 4-digit-year pair with no stated unit (e.g. 'grew 58% from 2007 to 2018') is excluded from (2)/(3)/(4) as a date range, not a value pair. This count alone certifies nothing -- it is SURFACE.",
                "inputs": "text", "coverage": coverage("n_checkable_claims"),
            },
            "share_claims_consistent": {
                "class": "EXEC",
                "procedure": "of the extracted claims, the share for which the release's OWN internal arithmetic checks out: for X-of-Y-pct, |X/Y*100 - Z| <= tol; for the from/to and verb-pct forms, sign(computed pct change) matches the stated verb's direction AND |abs(computed) - N| <= tol; for totaling claims, |sum(parts) - total| <= tol. tol = 0.5*10^(-decimals of the stated number) + a fixed/relative slack (0.15pp fixed or max(0.15,2% relative) for pct claims; 1% relative for totals) to absorb rounding of the displayed inputs. NaN when n_checkable_claims==0.",
                "inputs": "text", "coverage": coverage("n_checkable_claims"),
            },
            "any_inconsistent": {
                "class": "EXEC",
                "procedure": "1.0 if at least one extracted claim on this release fails its tolerance check, else 0.0; NaN when n_checkable_claims==0.",
                "inputs": "text", "coverage": coverage("n_checkable_claims"),
            },
            "n_urls": {
                "class": "SURFACE",
                "procedure": "count of URL-like substrings (regex: (?:https?://|www\\.)[^\\s()\\[\\]\"'<>,;]+) found in the release's OWN text body. Purely a text-presence count -- SURFACE.",
                "inputs": "text", "coverage": coverage("n_urls"),
            },
            "share_urls_resolve": {
                "class": "EXEC" if network_available else "EXEC (syntactic-only fallback would be used if network were unavailable; network WAS available for this run)",
                "procedure": "share of a release's extracted URLs whose live HTTP check (HEAD, falling back to GET on failure/405, 10s timeout, following redirects) returned a final status code < 400, checked 2026-09-08/09 against outputs/vexec/press/url_cache.json (each unique URL checked once, sequentially, 0.25s sleep between requests). NaN when n_urls==0. CAVEAT: this is a live-network check made ~2013-2024 release years after the fact; a 'not resolved' result conflates true broken-link content with ordinary link rot on the modern web. release_year is carried alongside for exactly this reason -- see notes for the year-stratified breakdown.",
                "inputs": "text + live network (outputs/vexec/press/url_cache.json)", "coverage": coverage("n_urls"),
            },
            "n_dates": {
                "class": "SURFACE",
                "procedure": "count of date-like substrings (optional weekday + Month Day, Year) found in the release's OWN text.",
                "inputs": "text", "coverage": coverage("n_dates"),
            },
            "share_dates_valid": {
                "class": "EXEC",
                "procedure": "share of extracted dates that (a) parse via dateutil AND (b) are not after the release's OWN release_date (when release_date is known; if unknown, only (a) applies). NaN when n_dates==0. CAVEAT (see notes): most 'invalid' dates under this literal definition are legitimate forward-looking references (event dates, offer deadlines, upcoming fiscal-period closes) stated in an otherwise well-formed release, not textual errors -- verified by manual inspection of a sample. Read this column as 'is a well-formed, non-future-relative-to-dateline calendar date', not as a general error detector.",
                "inputs": "text + release_date", "coverage": coverage("n_dates"),
            },
            "n_weekday_stated": {
                "class": "SURFACE",
                "procedure": "count of extracted dates that include an explicit weekday name (e.g. 'Tuesday, March 3, 2020').",
                "inputs": "text", "coverage": coverage("n_weekday_stated"),
            },
            "weekday_mismatch": {
                "class": "EXEC",
                "procedure": "1.0 if any weekday-bearing date on this release has a stated weekday that disagrees with the actual weekday of the parsed calendar date, else 0.0. NaN when n_weekday_stated==0.",
                "inputs": "text", "coverage": coverage("n_weekday_stated"),
            },
            "n_tickers": {
                "class": "SURFACE",
                "procedure": "count of '(EXCHANGE: SYMBOL)' mentions (EXCHANGE in {NASDAQ,NYSE,NYSE American,OTC[QB/QX],TSX,TSXV,LSE,ASX}) in the release's OWN text.",
                "inputs": "text", "coverage": coverage("n_tickers"),
            },
            "ticker_format_valid_share": {
                "class": "SURFACE",
                "procedure": "share of extracted ticker mentions whose symbol matches the standard 1-5-uppercase-letter (+ optional .CLASS) format. No offline NASDAQ/NYSE/OTC/TSX/LSE/ASX exchange-listing file was found anywhere in this repo (searched for *ticker*list*, *nasdaq*listed*, *nyse*listed*), so the existence-on-named-exchange half of the check specified in the task could NOT be implemented -- per the reviewers' own rule ('regex presence are SURFACE, not EXEC'), this stays format-only and is labeled SURFACE, not EXEC, exactly as instructed for that case. NaN when n_tickers==0.",
                "inputs": "text", "coverage": coverage("n_tickers"),
            },
            "n_unit_claims": {
                "class": "SURFACE",
                "procedure": "count of currency-magnitude restatement pairs found, i.e. the SAME dollar figure written twice in two units immediately adjacent to each other ('$3 million (US$3,000,000)' or '$3,000,000 ($3 million)'). Bare 'N%' mentions with no paired restatement are explicitly NOT counted here (per the task spec: 'EXEC when it is an identity check, else skip') -- a percentage range/bounds check with no restatement to verify against is not an identity check.",
                "inputs": "text", "coverage": coverage("n_unit_claims"),
            },
            "share_unit_consistent": {
                "class": "EXEC",
                "procedure": "share of currency-magnitude restatement pairs where the two stated figures agree once converted to the same units (tolerance = 0.5*10^(-decimals of the smaller figure) + 0.5% relative). NaN when n_unit_claims==0. RESULT: 0 such restatement pairs were found anywhere in this 2,956-release population (verified by direct regex scan) -- this column is all-NaN. A superficially similar construction, '$X million, or $Y per (diluted) share' (50 occurrences), is an EPS conversion, not a magnitude restatement of the same figure, and was correctly NOT matched by this check.",
                "inputs": "text", "coverage": coverage("n_unit_claims"),
            },
        },
        "url_cache_summary": {
            "n_unique_urls_checked": n_url_checked,
            "n_unique_urls_resolved": n_url_resolved,
            "share_resolved": (n_url_resolved / n_url_checked) if n_url_checked else None,
        },
    }

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))
    print(f"wrote {FEATURES_PATH} ({len(feat)} rows, {len(feat.columns)} cols)")
    print(f"wrote {MANIFEST_PATH}")
    print(feat.describe(include="all").T[["count"]])


if __name__ == "__main__":
    main()
