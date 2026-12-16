#!/usr/bin/env python3
"""Builds features.parquet / manifest.json / funnel.json for the HashtagWars
staff-picks-curated cell (hashtagwars_curated; V-exec check #32 /
notes/2026-09-10__vexec_inventive_proposals.md "Reference-humor factuality").

Population: datasets/humor/hashtagwars/dense_standard/data.csv (4,228 rows,
40 contest categories, `row_id` == the id used by outputs/va_gemma_banks/
hashtagwars_shard*.npz). Reads only `text` (the tweet) and `group` (the
contest category name, used ONLY to route to a hand-built category->entity
class map -- see category_map.py); never reads `judgement`.

Network: Wikidata wbsearchentities only, <=1 req/s, on-disk cache
(http_cache.py / wikidata_client.py), descriptive User-Agent. Runtime for
the full entity-category subset (~3,165 rows, one live request each on a
cold cache) is roughly one hour; reruns are cheap (cache hit).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPO_ROOT, out_dir, save_json  # noqa: E402
from category_map import ENTITY_CATEGORIES, NON_ENTITY_CATEGORIES  # noqa: E402
from extract_title import candidate_variants, resolve_entity  # noqa: E402

POPULATION_PATH = REPO_ROOT / "datasets/humor/hashtagwars/dense_standard/data.csv"
CELL = "hashtagwars_curated"


def main():
    df = pd.read_csv(POPULATION_PATH)
    assert set(["text", "judgement", "group", "row_id"]).issubset(df.columns)
    assert set(df["group"].unique()) == set(ENTITY_CATEGORIES) | set(NON_ENTITY_CATEGORIES), \
        "category_map.py is out of sync with the population's `group` values"

    rows = []
    t0 = time.time()
    n_entity_cat = int(df["group"].isin(ENTITY_CATEGORIES).sum())
    n_attempted = 0
    for i, r in enumerate(df.itertuples(index=False)):
        group = r.group
        is_entity_category = group in ENTITY_CATEGORIES
        rec = {
            "row_id": r.row_id, "group": group, "judgement": r.judgement,
            "is_entity_category": is_entity_category,
            "candidate_title": None, "candidate_variant_used": None, "n_variants_tried": 0,
            "n_hits": None, "entity_resolves": float("nan"),
            "class_confirmed_similar_found": float("nan"),
            "best_qid": None, "best_label": None, "best_similarity": float("nan"),
        }
        if is_entity_category:
            entity_type, hints = ENTITY_CATEGORIES[group]
            variants = candidate_variants(r.text)
            if variants:
                rec["candidate_title"] = variants[0]
                result = None
                for vi, cand in enumerate(variants):
                    result = resolve_entity(cand, hints)
                    rec["n_variants_tried"] = vi + 1
                    rec["candidate_variant_used"] = cand
                    if result["entity_resolves"]:
                        break
                    if result["n_hits"] > 0:
                        break  # got hits on this variant, just not class-confirmed -- stop, don't try a looser variant
                n_attempted += 1
                rec["n_hits"] = result["n_hits"]
                rec["entity_resolves"] = bool(result["entity_resolves"])
                rec["class_confirmed_similar_found"] = bool(result["class_confirmed_similar_found"])
                rec["best_qid"] = result["best_qid"]
                rec["best_label"] = result["best_label"]
                rec["best_similarity"] = result["best_similarity"]
        rows.append(rec)
        if n_attempted and n_attempted % 100 == 0 and rec["n_hits"] is not None:
            elapsed = time.time() - t0
            print(f"  ... {n_attempted}/{n_entity_cat} attempted, {i+1}/{len(df)} rows scanned, "
                  f"{elapsed:.0f}s elapsed", flush=True)

    feat = pd.DataFrame(rows)
    OUT = out_dir(CELL)
    feat.to_parquet(OUT / "features.parquet")

    n_resolved = int(feat["entity_resolves"].fillna(False).astype(bool).sum())
    n_class_unconfirmed_hit = int(
        ((feat["n_hits"].fillna(0) > 0) & (~feat["entity_resolves"].fillna(False).astype(bool))).sum()
    )
    funnel = {
        "n_rows": int(len(df)), "n_categories": int(df["group"].nunique()),
        "n_entity_categories": len(ENTITY_CATEGORIES), "n_non_entity_categories": len(NON_ENTITY_CATEGORIES),
        "non_entity_categories_excluded_by_design": NON_ENTITY_CATEGORIES,
        "n_rows_in_entity_category": n_entity_cat,
        "share_rows_in_entity_category": n_entity_cat / len(df),
        "n_entity_refs": int(feat["candidate_title"].notna().sum()),
        "n_resolved": n_resolved,
        "n_hit_but_class_unconfirmed": n_class_unconfirmed_hit,
        "share_entities_resolve_of_entity_refs": (n_resolved / int(feat["candidate_title"].notna().sum())
                                                    if feat["candidate_title"].notna().sum() else None),
        "share_entities_resolve_of_all_rows": n_resolved / len(df),
    }
    save_json(OUT / "funnel.json", funnel)

    manifest = {
        "population_file": str(POPULATION_PATH.relative_to(REPO_ROOT)),
        "row_id_column": "row_id", "group_column": "group", "label_column": "judgement",
        "n_rows": int(len(feat)),
        "columns": {
            "is_entity_category": {"class": "SURFACE (coverage flag; hand-classified category map)", "check": 32},
            "n_hits": {"class": "SURFACE", "check": 32, "coverage": funnel["n_entity_refs"] / len(df)},
            "entity_resolves": {"class": "EXEC-weak", "check": 32,
                                 "coverage": funnel["n_entity_refs"] / len(df)},
            "best_similarity": {"class": "SURFACE (diagnostic only, not used as a feature)", "check": 32},
        },
        "category_classification": "methods/vexec/fiction_humor/hashtagwars/category_map.py "
                                     "(hand-classified, applied uniformly per category, judgment call)",
        "wikidata_client": "methods/vexec/fiction_humor/hashtagwars/wikidata_client.py "
                            "(wbsearchentities, <=1 req/s, cached under "
                            "outputs/vexec/fiction_humor/hashtagwars_curated/cache/wikidata/)",
    }
    save_json(OUT / "manifest.json", manifest)
    print(f"[{CELL}] wrote {len(feat)} rows; {n_entity_cat} in an entity category; "
          f"{n_resolved} resolved ({n_resolved/len(df):.4%} of all rows, "
          f"{funnel['share_entities_resolve_of_entity_refs']:.4%} of entity refs)")


if __name__ == "__main__":
    main()
