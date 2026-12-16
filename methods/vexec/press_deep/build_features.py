#!/usr/bin/env python3
"""V-exec DEEP press-release feature builder -- orchestrates checks 1-5
(within-issuer consistency, government-statistic linking, event-date
verification, ratio identities, named-entity existence) into
outputs/vexec/press_deep/{features.parquet, manifest.json, funnel.json}
plus one audit CSV per check with every inconsistent/mismatched case
found.

Never touches the news-article side of the press_verdict cell (no outlet
counts, no pickup labels beyond carrying `judgement`/`group`/`split`
through for the readout's AUC computation -- exactly the same discipline
as methods/vexec/press/build_features.py and
methods/vexec/press_edgar/build_features.py, which this pass follows).

Checks 2 and 5 read ALREADY-CACHED network responses (BLS, Wikidata) and
raise if a needed cache entry is missing -- see notes/2026-09-11__vexec_
press_deep.md for the exact queries run to populate that cache. Checks 1,
3, 4 are purely internal/no-network (check 3 reads a hand-built event
calendar).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check1_within_issuer as c1  # noqa: E402
import check2_build as c2b  # noqa: E402
import check3_build as c3b  # noqa: E402
import check4_build as c4b  # noqa: E402
import check5_build as c5b  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[3]
POP_PATH = REPO_ROOT / "methods/taste_decomposition/closure/press_verdict/press_verdict_population.csv"
DATES_PATH = REPO_ROOT / "methods/taste_decomposition/closure/press_verdict/press_release_dates.csv"
OUT_DIR = REPO_ROOT / "outputs/vexec/press_deep"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    pop = pd.read_csv(POP_PATH, dtype={"id": str})
    dates = pd.read_csv(DATES_PATH, dtype={"id": str})
    date_map = dict(zip(dates["id"], dates["date"]))
    pop["release_date"] = pop["id"].map(date_map)
    pop["release_year"] = pop["release_date"].apply(
        lambda s: int(str(s)[:4]) if isinstance(s, str) and s[:4].isdigit() else None)

    print("running check 1 (within-issuer consistency)...")
    feat1, audit1 = c1.compute_features(pop, date_map)
    feat1 = feat1.drop(columns=["group"])  # already carried from pop below

    print("running check 2 (government-statistic linking)...")
    feat2, audit2 = c2b.compute_features(pop, date_map)

    print("running check 3 (event-date verification)...")
    feat3, audit3 = c3b.compute_features(pop, date_map)

    print("running check 4 (ratio identities)...")
    feat4, audit4 = c4b.compute_features(pop)

    print("running check 5 (named-entity existence)...")
    feat5, audit5 = c5b.compute_features(pop)

    base = pop[["id", "group", "split", "dense_split", "judgement", "release_date", "release_year"]].copy()
    feat = base
    for f in (feat1, feat2, feat3, feat4, feat5):
        feat = feat.merge(f, on="id", how="left")

    feat.to_parquet(OUT_DIR / "features.parquet", index=False)

    for name, rows in [
        ("audit_check1_within_issuer.csv", audit1),
        ("audit_check2_gov_stats.csv", audit2),
        ("audit_check3_event_dates.csv", audit3),
        ("audit_check4_ratio_identities.csv", audit4),
        ("audit_check5_named_entity.csv", audit5),
    ]:
        pd.DataFrame(rows).to_csv(OUT_DIR / name, index=False)

    n = len(feat)

    def cov(col):
        return float((feat[col] > 0).mean())

    manifest = {
        "population_file": str(POP_PATH.relative_to(REPO_ROOT)),
        "row_id_column": "id", "group_column": "group", "label_column": "judgement",
        "n_releases": n,
        "columns": {
            "n_restated_facts": {"class": "SURFACE", "check": 1, "coverage": cov("n_restated_facts")},
            "share_restated_consistent": {"class": "EXEC", "check": 1, "coverage": cov("n_restated_facts")},
            "any_restated_inconsistent": {"class": "EXEC", "check": 1, "coverage": cov("n_restated_facts")},
            "n_gov_stat_claims": {"class": "SURFACE", "check": 2, "coverage": cov("n_gov_stat_claims")},
            "share_gov_stats_match": {"class": "EXEC", "check": 2, "coverage": cov("n_gov_stat_checkable")},
            "n_event_claims": {"class": "SURFACE", "check": 3, "coverage": cov("n_event_claims")},
            "share_event_dates_consistent": {"class": "EXEC", "check": 3, "coverage": cov("n_event_claims_checkable")},
            "n_ratio_identities": {"class": "SURFACE", "check": 4, "coverage": cov("n_ratio_identities")},
            "share_ratio_identities_hold": {"class": "EXEC", "check": 4, "coverage": cov("n_ratio_identities")},
            "n_entity_attribute_claims": {"class": "SURFACE", "check": 5, "coverage": cov("n_entity_attribute_claims")},
            "share_entity_attributes_confirmed": {"class": "EXEC-weak", "check": 5, "coverage": cov("n_entity_attribute_checkable")},
        },
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))

    # ---- funnel -----------------------------------------------------
    funnel = {
        "check1_within_issuer": {
            "n_releases_in_single_issuer_group": int(feat1["is_single_issuer_group"].sum()) if "is_single_issuer_group" in feat1 else None,
            "n_releases_with_ge1_restated_fact": int((feat["n_restated_facts"] > 0).sum()),
            "n_restated_fact_instances": int(feat["n_restated_facts"].sum()),
        },
        "check2_gov_stats": {
            "n_releases_with_ge1_claim": int((feat["n_gov_stat_claims"] > 0).sum()),
            "n_releases_with_ge1_checkable": int((feat["n_gov_stat_checkable"] > 0).sum()),
            "n_claim_instances": int(feat["n_gov_stat_claims"].sum()),
        },
        "check3_event_dates": {
            "n_releases_with_ge1_claim": int((feat["n_event_claims"] > 0).sum()),
            "n_releases_with_ge1_checkable": int((feat["n_event_claims_checkable"] > 0).sum()),
            "n_claim_instances": int(feat["n_event_claims"].sum()),
        },
        "check4_ratio_identities": {
            "n_releases_with_ge1_claim": int((feat["n_ratio_identities"] > 0).sum()),
            "n_claim_instances": int(feat["n_ratio_identities"].sum()),
        },
        "check5_named_entity": {
            "n_releases_with_ge1_claim": int((feat["n_entity_attribute_claims"] > 0).sum()),
            "n_releases_with_ge1_checkable": int((feat["n_entity_attribute_checkable"] > 0).sum()),
            "n_claim_instances": int(feat["n_entity_attribute_claims"].sum()),
        },
    }
    (OUT_DIR / "funnel.json").write_text(json.dumps(funnel, indent=2))

    print(f"wrote {OUT_DIR/'features.parquet'} ({n} rows, {len(feat.columns)} cols)")
    print(json.dumps(funnel, indent=2))


if __name__ == "__main__":
    main()
