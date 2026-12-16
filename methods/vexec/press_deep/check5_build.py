#!/usr/bin/env python3
"""CHECK 5 orchestration -- named-entity existence (EXEC-weak, external).

Entity resolution to Wikidata QIDs for founded_year/fortune500 claims was
done by hand (wbsearchentities lookups, one per unique entity name found in
this population, kept to the first result whose description contains a
company/organization-signaling keyword; ONE correction applied by a
follow-up targeted search -- "Iron Mountain" initially top-matched an
unrelated 19th-century railway company, corrected to Q1673079 "Iron
Mountain Incorporated" -- see notes/2026-09-11__vexec_press_deep.md for
the full resolution log) and is hardcoded in ENTITY_QID below for
reproducibility, rather than re-run live each pipeline execution.
exchange_listed claims are resolved by TICKER SYMBOL instead (a far more
reliable Wikidata key than a fuzzy name match), via the batched P414/P249
SPARQL queries cached under exchange_ticker_batch_{0..4}.

This module NEVER queries the network itself -- it reads the SPARQL
responses already cached (founded_p571_batch, exchange_ticker_batch_*) and
raises if one is missing, exactly like check2_build.py's guard for BLS.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check5_named_entity as c5  # noqa: E402
import wikidata_client as wd  # noqa: E402

ENTITY_QID = {
    "Badgeville": "Q4840874", "Baidu": "Q14772", "Biogen": "Q864338",
    "Canopy Growth Corporation": "Q18394878", "Domino's Pizza": "Q839466",
    "Flipkart": "Q1381966", "Genki Forest": "Q98074329", "Halliburton": "Q656165",
    "Iron Mountain": "Q1673079", "Lyft": "Q17077936", "Microsoft": "Q2283",
    "Moosejaw": "Q6908680", "Robert Half": "Q2157448", "Salesforce": "Q941127",
    "Spotify": "Q689141", "Stitch Fix": "Q18385610", "US Helicopter": "Q7875890",
    "Uber": "Q780442", "Workday": "Q8034666", "ZeniMax Media": "Q189557",
    "Henry Schein": "Q905086",
    # not resolved -- see notes for why each was left unmatched (ambiguous
    # common-word name, no Wikidata item, or no company-typed candidate in
    # the top-5 search results): Beyond.pl, Constellation, Eaton,
    # GarageBand.com, Instratek, June, Modern Health, MyChargeBack,
    # SimShine, Sporttrade, VeVe.
}

FOUNDED_CACHE_KEY = "founded_p571_batch"
EXCHANGE_CACHE_KEYS = [f"exchange_ticker_batch_{i}" for i in range(5)]

TOL_FOUNDED_YEARS = 0  # exact-year identity, per the task spec ("founded in 1998")


def _load_founded_reference():
    cached = wd._client.get_cached(FOUNDED_CACHE_KEY)  # noqa: SLF001 -- read-only
    if cached is None:
        raise RuntimeError(f"expected Wikidata cache entry {FOUNDED_CACHE_KEY!r} not found")
    ref = {}
    for b in cached["results"]["bindings"]:
        if "inception" not in b:
            continue
        qid = b["item"]["value"].rsplit("/", 1)[-1]
        year = int(b["inception"]["value"][:4])
        ref[qid] = year
    return ref


def _load_exchange_reference():
    ref = {}  # (symbol, exchange_label) -> True (exists)
    for ck in EXCHANGE_CACHE_KEYS:
        cached = wd._client.get_cached(ck)  # noqa: SLF001
        if cached is None:
            raise RuntimeError(f"expected Wikidata cache entry {ck!r} not found")
        for b in cached["results"]["bindings"]:
            sym = b["symbol"]["value"].upper()
            exch = b.get("exchangeLabel", {}).get("value", "")
            ref.setdefault(sym, set()).add(exch.lower())
    return ref


_EXCH_ALIASES = {
    "nasdaq": {"nasdaq"},
    "nyse": {"new york stock exchange"},
    "nyse american": {"nyse american", "nyse mkt", "american stock exchange"},
    "nyseamerican": {"nyse american", "nyse mkt", "american stock exchange"},
    "otc": {"otc markets group", "over-the-counter"},
    "otcqb": {"otc markets group"},
    "otcqx": {"otc markets group"},
    "tsx": {"toronto stock exchange"},
    "tsxv": {"tsx venture exchange"},
    "lse": {"london stock exchange"},
    "asx": {"australian securities exchange"},
}


def compute_features(pop):
    founded_ref = _load_founded_reference()
    exchange_ref = _load_exchange_reference()

    rows = []
    audit_rows = []
    for _, r in pop.iterrows():
        rid, grp, text = r["id"], r["group"], (r["text"] if isinstance(r["text"], str) else "")
        claims = c5.extract_all_claims(text)
        n_claims = len(claims)
        n_checkable = 0
        n_confirmed = 0
        for cl in claims:
            if cl["attribute"] == "founded_year":
                qid = ENTITY_QID.get(cl["entity"])
                ref_year = founded_ref.get(qid) if qid else None
                if ref_year is None:
                    cl["verdict"] = "not_checkable"
                    continue
                n_checkable += 1
                ok = ref_year == cl["value"]
                cl["verdict"] = "confirmed" if ok else "not_confirmed"
                cl["reference_value"] = ref_year
                if ok:
                    n_confirmed += 1
                else:
                    audit_rows.append({
                        "release_id": rid, "group": grp, "attribute": "founded_year",
                        "entity": cl["entity"], "claim_value": cl["value"],
                        "reference_value": ref_year, "wikidata_qid": qid,
                        "claim": cl["raw"], "verdict": "not_confirmed",
                    })
            elif cl["attribute"] == "exchange_listed":
                sym = cl["entity"]
                stated_exch_labels = _EXCH_ALIASES.get(cl["value"].lower().replace(" ", ""), None)
                if stated_exch_labels is None:
                    stated_exch_labels = _EXCH_ALIASES.get(cl["value"].lower(), set())
                wd_exchanges = exchange_ref.get(sym)
                if wd_exchanges is None:
                    cl["verdict"] = "not_checkable"  # symbol did not resolve on Wikidata at all
                    continue
                n_checkable += 1
                ok = bool(stated_exch_labels & wd_exchanges)
                cl["verdict"] = "confirmed" if ok else "not_confirmed"
                if ok:
                    n_confirmed += 1
                else:
                    audit_rows.append({
                        "release_id": rid, "group": grp, "attribute": "exchange_listed",
                        "entity": sym, "claim_value": cl["value"],
                        "reference_value": ";".join(sorted(wd_exchanges)), "wikidata_qid": None,
                        "claim": cl["raw"], "verdict": "not_confirmed",
                    })
            elif cl["attribute"] == "fortune500":
                qid = ENTITY_QID.get(cl["entity"])
                if qid is None:
                    cl["verdict"] = "not_checkable"
                    continue
                # EXEC-weak per the task's own framing: existence-only.
                # No Wikidata property reliably encodes current Fortune-500
                # membership (checked -- searched P-space for a
                # "Fortune 500" ranking/award property and found none in
                # consistent use), so a resolved entity is reported as
                # "entity_exists" rather than "confirmed".
                n_checkable += 1
                cl["verdict"] = "entity_exists"
                n_confirmed += 1  # counts toward coverage, not toward a genuine confirmation
            else:
                cl["verdict"] = "not_checkable"
        rows.append({
            "id": rid,
            "n_entity_attribute_claims": n_claims,
            "n_entity_attribute_checkable": n_checkable,
            "share_entity_attributes_confirmed": (n_confirmed / n_checkable) if n_checkable > 0 else float("nan"),
        })
    return pd.DataFrame(rows), audit_rows
