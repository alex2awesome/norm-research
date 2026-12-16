#!/usr/bin/env python3
"""CHECK 4 orchestration -- percent/ratio identities beyond the previous
pass. Purely internal (no network); wraps check4_ratio_identities.py's
per-release extraction+check into the standard (features_df, audit_rows)
shape used by every other check module here.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check4_ratio_identities as c4  # noqa: E402


def compute_features(pop):
    rows = []
    audit_rows = []
    for _, r in pop.iterrows():
        rid, grp, text = r["id"], r["group"], (r["text"] if isinstance(r["text"], str) else "")
        res = c4.ratio_identity_claims(text)
        rows.append({
            "id": rid,
            "n_ratio_identities": res["n_ratio_identities"],
            "share_ratio_identities_hold": res["share_ratio_identities_hold"],
        })
        for c in res["claims"]:
            if not c["consistent"]:
                audit_rows.append({
                    "release_id": rid, "group": grp, "type": c["type"], "claim": c["text"],
                    "computed": c["computed"], "stated": c["stated"], "verdict": "inconsistent",
                })
    return pd.DataFrame(rows), audit_rows
