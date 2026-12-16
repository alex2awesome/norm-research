"""Calibration for the 'disjoint banks' claim.

A median best cross-system match of .674 means nothing on its own: bge-large may simply not
return cosines above .85 for anything short of a paraphrase.  So, for the same encoder and
the same normalised banks, report three distributions side by side:
  within   each criterion's nearest neighbour INSIDE its own bank (same system, same task)
  cross    each criterion's nearest neighbour in the OTHER system's bank for the same task
  floor    each criterion's nearest neighbour among criteria from a DIFFERENT task
If within >> cross ~ floor, the banks are as unrelated to each other as to another task's
criteria.  If within ~ cross, the encoder's range is the story and 'disjoint' is overstated.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from adapt_hypothesaes import embed  # noqa: E402

B = HERE / "out" / "normalized"


def main():
    banks = {}
    for s in ("hypothesaes", "hypogenic"):
        for d in sorted((B / s).glob("*/")):
            f = d / "criteria.jsonl"
            if f.exists() and f.stat().st_size:
                banks[(s, d.name)] = [json.loads(l)["description"] for l in open(f, encoding="utf-8")]
    keys = list(banks)
    texts = [t for k in keys for t in banks[k]]
    owner = [k for k in keys for _ in banks[k]]
    E = embed(texts, "BAAI/bge-large-en-v1.5", device="cpu")
    S = E @ E.T
    np.fill_diagonal(S, -1)
    own_sys = np.array([o[0] for o in owner]); own_task = np.array([o[1] for o in owner])
    within, cross, floor = [], [], []
    for i in range(len(texts)):
        same_bank = (own_sys == own_sys[i]) & (own_task == own_task[i])
        other_sys = (own_sys != own_sys[i]) & (own_task == own_task[i])
        other_task = own_task != own_task[i]
        if same_bank.sum() > 1:
            within.append(S[i, same_bank].max())
        if other_sys.any():
            cross.append(S[i, other_sys].max())
        floor.append(S[i, other_task].max())
    q = lambda v: np.percentile(v, [10, 50, 90])
    print(f"{len(texts)} criteria over {len(keys)} banks")
    for name, v in (("within-bank nearest neighbour", within), ("cross-system nearest (same task)", cross),
                    ("floor: nearest in a different task", floor)):
        p10, p50, p90 = q(v)
        print(f"  {name:36s} p10 {p10:.3f}  median {p50:.3f}  p90 {p90:.3f}   share >= .85: {np.mean(np.array(v) >= .85):.3f}")
    json.dump({"n": len(texts), "within": [float(x) for x in within], "cross": [float(x) for x in cross],
               "floor": [float(x) for x in floor]}, open(B / "_similarity_calibration.json", "w"))


if __name__ == "__main__":
    main()
