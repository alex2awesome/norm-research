#!/usr/bin/env python3
"""STEP 1 of the "deep" N&C V-exec pass: map every distinct docket in the three
target cell populations to its Federal Register Notice-of-Proposed-Rulemaking
(NPRM) document and cache that document's full text + metadata.

Population / id-column / docket-column reuse (per task instruction, "reuse the
populations, id columns and docket crosswalk from the previous pass" --
notes/2026-09-10__vexec_nc.md STEP 1) -- identical CELL_POPULATIONS dict to
outputs/vexec/nc/build_features.py. The previous pass's own docket-metadata
crosswalk (outputs/vexec/nc/docket_metadata_cache/docket_metadata.parquet,
built read-only from the sibling regulations-demo repo's regulations.gov bulk
cache) is reused here too, but only as a HINT: its `rin_raw` and `fr_number`
(Federal Register document number, verified 2026-09-09 to match the FR API's
own document_number format) seed two of the four fallback lookups below. The
docket-id-encoded creation year (docket_year(), reused verbatim from
datasets/notice-and-comment/v4/build_vat_sample.py -- the SAME "landmine"
documented in the previous pass, this is NOT a per-comment filing date) breaks
ties when a RIN search returns more than one Proposed Rule.

Fallback chain per docket (network: Federal Register API ONLY, per the task's
allowance -- see methods/vexec/nc_deep/fr_client.py):
  1. conditions[docket_id]=<docket>, conditions[type][]=PRORULE, earliest
     publication_date -> STRICT NPRM, source="docket_search_prorule"
  2. (if 1 empty and a RIN is on file) conditions[regulation_id_number]=<rin>,
     conditions[type][]=PRORULE; if >1 result, pick the one whose publication
     year is closest to the docket's own ID-encoded year -> STRICT NPRM,
     source="rin_search_prorule"
  3. (if 1-2 empty and a sibling-pass fr_number is on file) direct
     GET /api/v1/documents/<fr_number>.json; if its type=="Proposed Rule"
     -> STRICT NPRM, source="fr_number_direct_prorule"
  4. (if 1-3 all empty) conditions[docket_id]=<docket>, NO type filter,
     earliest publication_date, WHATEVER type it is (Notice / Rule / Proposed
     Rule) -> SURROGATE (is_surrogate=True), source="docket_search_notype"
  5. (if 4 empty and fr_number on file) direct GET of that fr_number regardless
     of type -> SURROGATE, source="fr_number_direct_any"
  6. nothing found -> no NPRM, source=None

Output: outputs/vexec/nc_deep/nprm_index/nprm_index.parquet (one row per
docket) + outputs/vexec/nc_deep/nprm_index/build_summary.json. Full document
text is cached separately (outputs/vexec/nc_deep/cache/nprm_text/<doc#>.txt)
by fr_client.fetch_text and NOT duplicated into the parquet (checks read it
lazily by document_number).

Resumable: every FR API call is cached on disk by fr_client (STEP checkpoint
policy) -- an interrupted run just re-does the (fast, local) candidate-picking
logic and skips every already-cached network call.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
TD = REPO / "methods" / "taste_decomposition"
NC_V4 = REPO / "datasets" / "notice-and-comment" / "v4"
DOCKET_META_PATH = REPO / "outputs" / "vexec" / "nc" / "docket_metadata_cache" / "docket_metadata.parquet"
OUT_DIR = REPO / "outputs" / "vexec" / "nc_deep" / "nprm_index"

sys.path.insert(0, str(HERE))
import fr_client  # noqa: E402

sys.path.insert(0, str(NC_V4))
from build_vat_sample import docket_year  # noqa: E402

CELL_POPULATIONS = {
    "nc_responded": dict(
        path=TD / "closure" / "nc_responded" / "nc_responded_population.csv",
        id_col="doc_id", docket_col="docket",
    ),
    "nc_outcome": dict(
        path=TD / "closure" / "maps_batch1" / "nc_outcome_population.csv",
        id_col="id", docket_col="group",
    ),
    "nc_agree": dict(
        path=TD / "closure" / "maps_batch1" / "nc_agree_population.csv",
        id_col="id", docket_col="group",
    ),
}


def load_target_dockets():
    dockets = set()
    for cfg in CELL_POPULATIONS.values():
        df = pd.read_csv(cfg["path"], usecols=[cfg["docket_col"]])
        dockets.update(df[cfg["docket_col"]].astype(str).tolist())
    return sorted(dockets)


def load_hints():
    """docket -> {rin: str|None, fr_number: str|None} from the previous pass's
    crosswalk. Missing entirely (docket not in the previous pass's cache) is
    fine -- that docket just falls through to fallback 4 (docket-id search,
    no type filter) with no RIN/fr_number seed."""
    if not DOCKET_META_PATH.exists():
        print(f"[fetch_nprm] WARNING: {DOCKET_META_PATH} not found -- proceeding "
              f"with docket-id-only lookups (no RIN/fr_number seed).", file=sys.stderr)
        return {}
    df = pd.read_parquet(DOCKET_META_PATH)
    out = {}
    for _, r in df.iterrows():
        rin = r.get("rin_raw")
        rin0 = None
        if isinstance(rin, str) and rin.strip():
            rin0 = rin.split(",")[0].strip()
        out[r["docket"]] = dict(rin=rin0, fr_number=r.get("fr_number"))
    return out


def _first_result(resp, want_type=None):
    if not isinstance(resp, dict) or resp.get("__error__"):
        return None
    results = resp.get("results") or []
    if want_type:
        results = [r for r in results if r.get("type") == want_type]
    return results[0] if results else None


def _pick_by_year(results, target_year):
    """Among a list of PRORULE results, pick the one whose publication year is
    closest to (docket ID year); ties broken by earliest. Used only for RIN
    search, which can span multiple rulemakings under the same RIN."""
    if not results:
        return None
    if target_year is None:
        return results[0]

    def key(r):
        pd_ = r.get("publication_date") or ""
        try:
            y = int(pd_[:4])
        except Exception:  # noqa: BLE001
            y = 0
        return (abs(y - target_year), pd_)

    return sorted(results, key=key)[0]


def resolve_docket(docket, hint):
    rin = hint.get("rin")
    fr_number_hint = hint.get("fr_number")
    dyear = docket_year(docket)

    # 1. docket-id search, PRORULE
    r1 = fr_client.search_by_docket_id(docket, doc_type="PRORULE", order="oldest")
    cand = _first_result(r1, "Proposed Rule")
    if cand:
        return dict(source="docket_search_prorule", is_surrogate=False, doc=cand)

    # 2. RIN search, PRORULE
    if rin:
        r2 = fr_client.search_by_rin(rin, doc_type="PRORULE", order="oldest")
        results = (r2.get("results") or []) if isinstance(r2, dict) and not r2.get("__error__") else []
        results = [x for x in results if x.get("type") == "Proposed Rule"]
        cand = _pick_by_year(results, dyear)
        if cand:
            return dict(source="rin_search_prorule", is_surrogate=False, doc=cand)

    # 3. direct fr_number lookup, must be Proposed Rule
    if fr_number_hint:
        d3 = fr_client.get_document(fr_number_hint)
        if isinstance(d3, dict) and not d3.get("__error__") and d3.get("type") == "Proposed Rule":
            return dict(source="fr_number_direct_prorule", is_surrogate=False, doc=d3)

    # 4. docket-id search, no type filter (surrogate: Notice/Rule/whatever)
    r4 = fr_client.search_by_docket_id(docket, doc_type=None, order="oldest")
    cand = _first_result(r4, want_type=None)
    if cand:
        return dict(source="docket_search_notype", is_surrogate=True, doc=cand)

    # 5. direct fr_number lookup, any type (surrogate)
    if fr_number_hint:
        d5 = fr_client.get_document(fr_number_hint)
        if isinstance(d5, dict) and not d5.get("__error__"):
            return dict(source="fr_number_direct_any", is_surrogate=True, doc=d5)

    return dict(source=None, is_surrogate=None, doc=None)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dockets = load_target_dockets()
    hints = load_hints()
    print(f"[fetch_nprm] {len(dockets)} distinct target dockets across all 3 cells")

    rows = []
    n_strict = n_surrogate = n_none = n_text = 0
    for i, docket in enumerate(dockets):
        hint = hints.get(docket, {})
        res = resolve_docket(docket, hint)
        doc = res["doc"]
        row = dict(
            docket=docket,
            rin_hint=hint.get("rin"),
            fr_number_hint=hint.get("fr_number"),
            docket_id_year=docket_year(docket),
            source=res["source"],
            is_surrogate=res["is_surrogate"],
            document_number=None, doc_type=None, title=None,
            publication_date=None, comments_close_on=None,
            cfr_references_json="[]", has_text=False, n_words=0,
        )
        if doc:
            document_number = doc.get("document_number")
            cfr_refs = doc.get("cfr_references") or []
            row.update(
                document_number=document_number,
                doc_type=doc.get("type"),
                title=doc.get("title"),
                publication_date=doc.get("publication_date"),
                comments_close_on=doc.get("comments_close_on"),
                cfr_references_json=json.dumps(cfr_refs),
            )
            text = fr_client.fetch_text(document_number, doc.get("raw_text_url"), doc.get("body_html_url"))
            if text:
                row["has_text"] = True
                row["n_words"] = len(text.split())
                n_text += 1
            if res["is_surrogate"]:
                n_surrogate += 1
            else:
                n_strict += 1
        else:
            n_none += 1
        rows.append(row)

        if (i + 1) % 100 == 0 or (i + 1) == len(dockets):
            print(f"[fetch_nprm] {i + 1}/{len(dockets)} dockets resolved "
                  f"(strict={n_strict}, surrogate={n_surrogate}, none={n_none}, with_text={n_text})",
                  flush=True)
            pd.DataFrame(rows).to_parquet(OUT_DIR / "nprm_index.parquet", index=False)

    out = pd.DataFrame(rows)
    out.to_parquet(OUT_DIR / "nprm_index.parquet", index=False)

    summary = dict(
        n_target_dockets=len(dockets),
        n_strict_nprm=n_strict,
        n_surrogate_nprm=n_surrogate,
        n_no_nprm=n_none,
        n_with_text=n_text,
        source_breakdown=out["source"].fillna("none").value_counts().to_dict(),
    )
    with open(OUT_DIR / "build_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"[fetch_nprm] DONE -> {OUT_DIR / 'nprm_index.parquet'}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
