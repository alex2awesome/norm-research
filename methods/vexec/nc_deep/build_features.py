#!/usr/bin/env python3
"""STEP 2 (orchestrator) of the "deep" N&C V-exec pass: run all 5 checks over
the three target cell populations and write per-cell features.parquet,
manifest.json (per-column procedure text + per-cell coverage), funnel.json
(the coverage funnel: comments quoting anything -> docket mapped to NPRM ->
span searched -> matched), and an audit CSV of not-found quotes (with the
best fuzzy match found) so mismatches can be inspected.

Population / id-column / docket-column: REUSED VERBATIM from the previous,
shallower N&C V-exec pass (outputs/vexec/nc/build_features.py) and from
notes/2026-09-10__vexec_nc.md STEP 1 -- same three frozen closure populations,
so every row here is directly joinable by doc_id/id to any existing V/A bank
for these cells. NPRM per-docket data comes from fetch_nprm.py's
outputs/vexec/nc_deep/nprm_index/nprm_index.parquet (STEP 1 of this deep
pass) + the cached full text under outputs/vexec/nc_deep/cache/nprm_text/.

Check 4 (deadline compliance via a per-comment POSTED date) is SKIPPED for the
reason recorded in checks.py's module docstring (no regulations.gov v4 API
key present) -- its output column `submitted_within_period` is written as
all-NaN for schema completeness but excluded from the EXEC readout (zero
coverage -- see notes/2026-09-11__vexec_nc_deep.md).
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
TD = REPO / "methods" / "taste_decomposition"
NPRM_INDEX_PATH = REPO / "outputs" / "vexec" / "nc_deep" / "nprm_index" / "nprm_index.parquet"
NPRM_TEXT_DIR = REPO / "outputs" / "vexec" / "nc_deep" / "cache" / "nprm_text"
LEGACY_DOCKET_META_PATH = REPO / "outputs" / "vexec" / "nc" / "docket_metadata_cache" / "docket_metadata.parquet"
OUT_ROOT = REPO / "outputs" / "vexec" / "nc_deep"

sys.path.insert(0, str(HERE))
import checks  # noqa: E402
import nprm_parse  # noqa: E402

CELL_POPULATIONS = {
    "nc_responded": dict(
        path=TD / "closure" / "nc_responded" / "nc_responded_population.csv",
        id_col="doc_id", docket_col="docket", text_col="text",
    ),
    "nc_outcome": dict(
        path=TD / "closure" / "maps_batch1" / "nc_outcome_population.csv",
        id_col="id", docket_col="group", text_col="text",
    ),
    "nc_agree": dict(
        path=TD / "closure" / "maps_batch1" / "nc_agree_population.csv",
        id_col="id", docket_col="group", text_col="text",
    ),
}

EXEC_COLS = [
    "share_quotes_verbatim", "share_quotes_fuzzy", "any_quote_not_found",
    "share_refs_in_scope", "any_ref_out_of_scope",
    "cosigner_count_matches", "period_length_claim_matches", "share_arithmetic_consistent",
]
SURFACE_COLS = ["n_quotes", "n_scope_refs", "n_checkable_claims", "has_cosigner_claim", "has_period_claim"]
SKIPPED_COLS = ["submitted_within_period"]  # check 4 -- all-NaN, see module docstring


def _parse_date(s):
    if not isinstance(s, str) or len(s) < 10:
        return None
    try:
        return date.fromisoformat(s[:10])
    except ValueError:
        return None


def load_docket_context():
    """docket -> dict(nprm_norm, nprm_tokens, amended_parts, amended_sections,
    fr_period_days, has_nprm_text, is_surrogate, source, document_number).
    Loaded/parsed ONCE per docket (not per cell, not per comment) -- all three
    cell populations share dockets, and NPRM parsing (regex scope extraction,
    normalization/tokenization of a several-thousand-word document) is the
    expensive step here."""
    if not NPRM_INDEX_PATH.exists():
        print(f"[build_features] WARNING: {NPRM_INDEX_PATH} missing -- run "
              f"fetch_nprm.py first. All docket-context checks will be NaN.", file=sys.stderr)
        return {}
    idx = pd.read_parquet(NPRM_INDEX_PATH)

    legacy_dates = {}
    if LEGACY_DOCKET_META_PATH.exists():
        ldf = pd.read_parquet(LEGACY_DOCKET_META_PATH)
        for _, r in ldf.iterrows():
            legacy_dates[r["docket"]] = (r.get("comment_start_date"), r.get("comment_due_date"))

    out = {}
    n_parsed = 0
    for _, r in idx.iterrows():
        docket = r["docket"]
        ctx = dict(nprm_norm=None, nprm_tokens=None, amended_parts=None, amended_sections=None,
                    fr_period_days=None, has_nprm_text=False, is_surrogate=r.get("is_surrogate"),
                    source=r.get("source"), document_number=r.get("document_number"),
                    doc_type=r.get("doc_type"))

        pub = _parse_date(r.get("publication_date"))
        close = _parse_date(r.get("comments_close_on"))
        if pub and close and close >= pub:
            ctx["fr_period_days"] = (close - pub).days
        else:
            ls, ld = legacy_dates.get(docket, (None, None))
            ls, ld = _parse_date(ls), _parse_date(ld)
            if ls and ld and ld >= ls:
                ctx["fr_period_days"] = (ld - ls).days

        if r.get("has_text") and r.get("document_number"):
            txt_path = NPRM_TEXT_DIR / f"{r['document_number']}.txt"
            if txt_path.exists():
                text = txt_path.read_text(encoding="utf-8", errors="replace")
                if text.strip():
                    ctx["has_nprm_text"] = True
                    ctx["nprm_norm"] = nprm_parse.normalize_for_match(text)
                    ctx["nprm_tokens"] = nprm_parse.tokenize(ctx["nprm_norm"])
                    cfr_refs = json.loads(r.get("cfr_references_json") or "[]")
                    parts, sections = nprm_parse.extract_amended_scope(text, cfr_refs)
                    ctx["amended_parts"] = parts
                    ctx["amended_sections"] = sections
                    n_parsed += 1
        out[docket] = ctx
    print(f"[build_features] docket context: {len(out)} dockets in index, "
          f"{n_parsed} with parsed NPRM text+scope")
    return out


def build_cell(cell, cfg, docket_ctx):
    df = pd.read_csv(cfg["path"])
    doc_ids = df[cfg["id_col"]].astype(str).tolist()
    dockets = df[cfg["docket_col"]].astype(str).tolist()
    texts = df[cfg["text_col"]].fillna("").astype(str).tolist()

    rows = []
    audit_rows = []
    funnel = dict(n_total=len(df), n_quoting_anything=0, n_docket_has_nprm_text=0,
                   n_quoting_and_docket_has_nprm=0, n_span_searched=0, n_any_matched=0,
                   n_scope_citing_anything=0, n_docket_has_scope=0,
                   n_scope_citing_and_docket_has_scope=0)

    for doc_id, docket, text in zip(doc_ids, dockets, texts):
        ctx = docket_ctx.get(docket, {})
        nprm_norm = ctx.get("nprm_norm")
        nprm_tokens = ctx.get("nprm_tokens")
        amended_parts = ctx.get("amended_parts")
        amended_sections = ctx.get("amended_sections")
        fr_period_days = ctx.get("fr_period_days")

        c1 = checks.check_quotes_verbatim(text, nprm_norm, nprm_tokens)
        c2 = checks.check_scope(text, amended_parts, amended_sections)
        c3 = checks.check_cosigner(text)
        c5a = checks.check_period_length(text, fr_period_days)
        c5b = checks.check_arithmetic(text)

        if c1["n_quotes"] > 0:
            funnel["n_quoting_anything"] += 1
            if ctx.get("has_nprm_text"):
                funnel["n_quoting_and_docket_has_nprm"] += 1
        if ctx.get("has_nprm_text"):
            funnel["n_docket_has_nprm_text"] += 1
        if c1["quote_audit"]:
            funnel["n_span_searched"] += 1
            if any(a["status"] in ("exact", "fuzzy") for a in c1["quote_audit"]):
                funnel["n_any_matched"] += 1
            for a in c1["quote_audit"]:
                if a["status"] == "not_found":
                    audit_rows.append(dict(
                        cell=cell, id=doc_id, docket=docket,
                        quote_text=a["text"], n_words=a["n_words"],
                        best_score=a["score"], matched_window=a["matched_window"],
                        nprm_document_number=ctx.get("document_number"),
                        nprm_is_surrogate=ctx.get("is_surrogate"),
                    ))

        if c2["n_scope_refs"] > 0:
            funnel["n_scope_citing_anything"] += 1
            if amended_parts:
                funnel["n_scope_citing_and_docket_has_scope"] += 1
        if amended_parts:
            funnel["n_docket_has_scope"] += 1

        rows.append({
            cfg["id_col"]: doc_id,
            "n_quotes": c1["n_quotes"],
            "share_quotes_verbatim": c1["share_quotes_verbatim"],
            "share_quotes_fuzzy": c1["share_quotes_fuzzy"],
            "any_quote_not_found": c1["any_quote_not_found"],
            "n_scope_refs": c2["n_scope_refs"],
            "share_refs_in_scope": c2["share_refs_in_scope"],
            "any_ref_out_of_scope": c2["any_ref_out_of_scope"],
            "has_cosigner_claim": c3["has_cosigner_claim"],
            "cosigner_count_matches": c3["cosigner_count_matches"],
            "cosigner_claim_n": c3["cosigner_claim_n"],
            "cosigner_counted_n": c3["cosigner_counted_n"],
            "submitted_within_period": np.nan,
            "has_period_claim": c5a["has_period_claim"],
            "period_length_claim_matches": c5a["period_length_claim_matches"],
            "period_claim_days": c5a["period_claim_days"],
            "fr_period_days_reference": fr_period_days if fr_period_days is not None else np.nan,
            "n_checkable_claims": c5b["n_checkable_claims"],
            "share_arithmetic_consistent": c5b["share_arithmetic_consistent"],
        })

    out = pd.DataFrame(rows)
    n = len(out)
    coverage = dict(
        n_rows=n,
        any_quote=float(np.mean(out["n_quotes"] > 0)),
        share_quotes_verbatim_defined=float(out["share_quotes_verbatim"].notna().mean()),
        any_scope_ref=float(np.mean(out["n_scope_refs"] > 0)),
        share_refs_in_scope_defined=float(out["share_refs_in_scope"].notna().mean()),
        has_cosigner_claim_rate=float(out["has_cosigner_claim"].mean()),
        cosigner_count_matches_defined=float(out["cosigner_count_matches"].notna().mean()),
        has_period_claim_rate=float(out["has_period_claim"].mean()),
        period_length_claim_matches_defined=float(out["period_length_claim_matches"].notna().mean()),
        any_arithmetic_claim=float(np.mean(out["n_checkable_claims"] > 0)),
        share_arithmetic_consistent_defined=float(out["share_arithmetic_consistent"].notna().mean()),
        submitted_within_period_defined=0.0,
    )
    return out, coverage, funnel, audit_rows


MANIFEST_COLUMNS = {
    "n_quotes": dict(cls="SURFACE", check=1, procedure="count of quote-shaped spans in the "
        "comment (quotation-mark-delimited spans >=4 words, or a trigger phrase -- 'the "
        "proposed rule states/provides/reads', '§ X reads', 'reads as follows' -- "
        "followed by a >=4-word clause; quote_extract.extract_quotes)."),
    "share_quotes_verbatim": dict(cls="EXEC", check=1, procedure="share of the comment's "
        "quote spans whose NORMALIZED text (whitespace/quotes/dashes/section-symbols "
        "collapsed, lowercased) is an EXACT substring of the docket's own NPRM full text "
        "(same normalization). NaN if n_quotes==0 or the docket has no NPRM text."),
    "share_quotes_fuzzy": dict(cls="EXEC", check=1, procedure="share of the comment's quote "
        "spans that are NOT an exact substring match but achieve >=.90 TOKEN-level "
        "similarity (rapidfuzz.fuzz.partial_ratio_alignment run on word-token lists, not "
        "raw characters) against the best-aligning window of the NPRM text. Mutually "
        "exclusive with share_quotes_verbatim (a quote is exact XOR fuzzy XOR not-found)."),
    "any_quote_not_found": dict(cls="EXEC", check=1, procedure="1 iff at least one of the "
        "comment's quote spans is neither an exact nor a >=.90 fuzzy match anywhere in the "
        "NPRM text (score<.90). NaN if n_quotes==0 or no NPRM text."),
    "n_scope_refs": dict(cls="SURFACE", check=2, procedure="count of CFR citations "
        "(title,part[,section]) the comment makes anywhere (cite_extract.extract_cfr, the "
        "SAME extraction as the shallow N&C V-exec pass's n_cfr_cites -- reused, not "
        "rebuilt)."),
    "share_refs_in_scope": dict(cls="EXEC", check=2, procedure="share of the comment's "
        "DISTINCT cited (title,part[,section]) authorities that fall within the set of "
        "parts/sections the docket's OWN NPRM proposes to amend (nprm_parse."
        "extract_amended_scope: FR API cfr_references + 'List of Subjects in <T> CFR Part "
        "<P>' boilerplate + 'PART <P>-' amendment headings + explicit '<T> CFR part <P>' "
        "anchors + 'Section <P>.<S> is amended/revised/added' instructions, all in the "
        "NPRM's own full text). A section-level cite is in-scope if its exact section OR "
        "its enclosing part is amended (a newly-ADDED section did not exist before, so "
        "part-level containment is the correct in-scope test for it). NaN if the comment "
        "cites no CFR authority, or the docket's NPRM scope could not be parsed."),
    "any_ref_out_of_scope": dict(cls="EXEC", check=2, procedure="1 iff any of the comment's "
        "distinct cited (title,part[,section]) authorities falls OUTSIDE the NPRM's own "
        "declared amendment scope. NaN under the same conditions as share_refs_in_scope."),
    "has_cosigner_claim": dict(cls="SURFACE", check=3, procedure="1 iff the comment contains "
        "an explicit cosigner-count claim ('the undersigned N organizations/individuals/...' "
        "or 'N signatories')."),
    "cosigner_count_matches": dict(cls="EXEC", check=3, procedure="1 iff the claimed number "
        "equals a heuristic count of signatory-block lines near a closing cue (Sincerely, / "
        "Respectfully submitted, / a bulleted org list / the last 2000 chars as fallback -- "
        "checks.count_signatory_lines). NaN if has_cosigner_claim==0."),
    "submitted_within_period": dict(cls="EXEC", check=4, procedure="SKIPPED -- all-NaN. No "
        "regulations.gov v4 API key is present in this environment or the sibling repo's "
        "config (REGS_GOV_API_KEY unset; no literal key in "
        "rfi-research/regulations-demo/ai_corpus/config/sources.yaml, verified 2026-09-09), "
        "which the task's own instruction conditions this check on ('if a comment "
        "posted/received date can be obtained ... otherwise skip and say why'). Excluded "
        "from the EXEC readout (zero coverage)."),
    "has_period_claim": dict(cls="SURFACE", check=5, procedure="1 iff the comment states an "
        "explicit 'N-day comment period' claim."),
    "period_length_claim_matches": dict(cls="EXEC", check=5, procedure="1 iff the claimed N "
        "equals the Federal Register's own stated period length (the docket's NPRM "
        "comments_close_on minus publication_date, in days; falling back to the previous "
        "shallow pass's docket_metadata_cache comment_start/due dates when the NPRM's own "
        "dates are unavailable). NaN if has_period_claim==0 or no reference period length "
        "is available for the docket."),
    "n_checkable_claims": dict(cls="SURFACE", check=5, procedure="count of arithmetic claims "
        "(percentage-of-total, before/after-with-percent-change, 'totaling $X') extracted by "
        "methods/vexec/press/checks.py::arithmetic_consistency -- REUSED VERBATIM from the "
        "press-release V-exec pass, per the task's own instruction."),
    "share_arithmetic_consistent": dict(cls="EXEC", check=5, procedure="share of those "
        "arithmetic claims whose numbers are internally self-consistent (same procedure as "
        "the press-release pass). NaN if n_checkable_claims==0."),
}


def main():
    docket_ctx = load_docket_context()

    manifest = {"columns": dict(MANIFEST_COLUMNS), "exec_cols": EXEC_COLS,
                "surface_cols": SURFACE_COLS, "skipped_cols": SKIPPED_COLS, "cells": {}}
    all_funnels = {}

    for cell, cfg in CELL_POPULATIONS.items():
        print(f"[build_features] {cell} ...")
        out, coverage, funnel, audit_rows = build_cell(cell, cfg, docket_ctx)
        cell_dir = OUT_ROOT / cell
        cell_dir.mkdir(parents=True, exist_ok=True)
        out_path = cell_dir / "features.parquet"
        out.to_parquet(out_path, index=False)

        audit_path = cell_dir / "not_found_quotes_audit.csv"
        pd.DataFrame(audit_rows).to_csv(audit_path, index=False)

        manifest["cells"][cell] = dict(
            population_source=str(cfg["path"].relative_to(REPO)),
            id_column=cfg["id_col"], n_rows=len(out), coverage=coverage,
            features_path=str(out_path.relative_to(REPO)),
            audit_path=str(audit_path.relative_to(REPO)),
            n_not_found_quotes_audited=len(audit_rows),
        )
        all_funnels[cell] = funnel
        print(f"[build_features] {cell}: n={len(out)} -> {out_path}; "
              f"{len(audit_rows)} not-found quotes -> {audit_path}")
        print(f"    coverage: {coverage}")
        print(f"    funnel: {funnel}")

    with open(OUT_ROOT / "manifest.json", "w") as fh:
        json.dump(manifest, fh, indent=2)
    with open(OUT_ROOT / "funnel.json", "w") as fh:
        json.dump(all_funnels, fh, indent=2)
    print(f"[build_features] manifest -> {OUT_ROOT / 'manifest.json'}")
    print(f"[build_features] funnel -> {OUT_ROOT / 'funnel.json'}")


if __name__ == "__main__":
    main()
