#!/usr/bin/env python3
"""MANDATORY OOF ALIGNMENT GATE for the NEW peer_verdict sealed closure campaign.

Registry 2026-08-10 landmine: `*_va_nl_oof_*.npy` arrays are keyed in a specific row
order that is NOT necessarily the population/join order -- a misaligned join reads
AUC ~= .50. For the three "peer" cells (peer_curation, peer_revealed, peer_verdict) that
order is `datasets/peer-review/vat_3y/verdict.jsonl` FILE ORDER filtered to rows whose
`ntitle` is covered by the bank (union_scores.npz) and whose `judgement` is a valid 0/1
-- exactly `cells._load_peer_verdict()`'s row order, and exactly what
`layer1_stack.load_cell("verdict")` built `peer_verdict_va_nl_oof_seed0.npy` from. This
is NOT the bank's own `item_ids` order (that convention belongs to the scaleupC-bank
cells, e.g. mathse_vote) -- recorded here so the two conventions are never confused.

GATE (binding, seed 0 only, never mean3 -- mean3's AUC is not the mean of the per-seed
AUCs, and in any case peer_verdict has no mean3 file, see below):

    AUC(y, peer_verdict_va_nl_oof_seed0.npy in the assembled row order)
        == peer_verdict_layer1.json nonlinear.VA.auc (== ledger.VA_nl)   to < 1e-9

NOTE the schema difference from the jokes_community/mathse_vote ledgers: THIS cell's
layer1 file stores the seed-0 nonlinear VA result directly at `nonlinear.VA.auc` (a
single float, produced by layer1_stack.py's own seed-0 gbm_oof pass and saved as
`peer_verdict_va_nl_oof_seed0.npy`), with `seed_spread["0"|"1"|"2"]` recording the three
seeds' AUCs SEPARATELY -- not `nonlinear.VA["0"].auc`. Both equal .6876125399665395 here
because seed 0 is the primary pass; do not port the `["0"]` indexing pattern in from the
other cells' oof_alignment_gate.py without checking the actual JSON schema first.

The published value is .6876125399665395 (peer_verdict_layer1.json, ledger.VA_nl / the
nonlinear VA gbm_oof seed_spread["0"]). This gate is a POOLED AUC used ONLY as an
alignment identity; it is never quoted as a result.

MEAN3. `peer_verdict_va_nl_oof_mean3.npy` does NOT EXIST -- checked locally
(methods/taste_decomposition/results/) AND on sk3 (2026-09-22, read-only), neither has
it. The registry note (notes/2026-07-27__vat-run-registry.md:1505) already flags this:
"peer_verdict recoverable via its seed0 npy (never mean3)". The gate below runs on seed0
only and reports mean3 as unavailable rather than fabricating it.

Run standalone:  python3 oof_alignment_gate.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

PUBLISHED = 0.6876125399665395         # peer_verdict_layer1.json ledger.VA_nl / nonlinear.VA.auc


def assert_aligned(d, write=True):
    import cells as C
    led = d["layer1"]
    published = float(led["nonlinear"]["VA"]["auc"])
    oof0 = np.load(C.OOF_SEED0)
    y = d["y"]
    assert len(oof0) == len(y), f"OOF length {len(oof0)} != population {len(y)}"
    got = float(roc_auc_score(y, oof0))
    diff = abs(got - published)
    rng = np.random.default_rng(0)
    shuf = oof0.copy(); rng.shuffle(shuf)

    mean3_available = C.OOF_MEAN3.exists()
    out = {
        "gate": "registry 2026-08-10 OOF alignment gate",
        "rule": ("AUC(y, oof_seed0 in assembled row order) == peer_verdict_layer1.json "
                 "nonlinear.VA.auc (seed 0 only, never mean3) to < 1e-9"),
        "row_order": "datasets/peer-review/vat_3y/verdict.jsonl file order, filtered to "
                     "bank-covered ntitle + valid judgement (cells._load_peer_verdict order)",
        "n": int(len(y)),
        "published_seed0_auc": published,
        "published_constant_in_brief": PUBLISHED,
        "assembled_order_pooled_auc": got,
        "abs_diff": diff,
        "GATE_PASS": bool(diff < 1e-9),
        "mean3_available": mean3_available,
        "mean3_note": ("peer_verdict_va_nl_oof_mean3.npy does not exist locally or on "
                        "sk3 (checked 2026-09-22); the gate is defined on seed0 only and "
                        "does not need it. NOT fabricated." if not mean3_available else
                        "present; NOT gated (informational only, per convention)"),
        "shuffled_counterfactual_auc": float(roc_auc_score(y, shuf)),
        "note": "pooled AUC used ONLY as an alignment identity; never quoted as a result",
    }
    if mean3_available:
        oof3 = np.load(C.OOF_MEAN3)
        out["mean3_auc_NOT_A_GATE"] = float(roc_auc_score(y, oof3))
    assert out["GATE_PASS"], json.dumps(out, indent=1)
    assert abs(published - PUBLISHED) < 1e-12, "ledger moved under the brief's constant"
    if write:
        (HERE / "oof_alignment_gate.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    import cells as C
    d = C.load("peer_verdict", gate=False)
    print(json.dumps(assert_aligned(d), indent=1))
