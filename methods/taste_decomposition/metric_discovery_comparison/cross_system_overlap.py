"""How much do the discovery systems find the SAME criteria?

Descriptive only: cosine between bge-large embeddings of the normalised criteria of one
system and those of another, per task.  It says how far apart two banks are in wording and
topic, not which bank is better; the scoring pass answers that.  Reported because the union
merge at 0.92 merged almost nothing across systems, and a single threshold on its own cannot
distinguish "the systems found different things" from "the threshold is strict".
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from adapt_hypothesaes import embed  # noqa: E402

B = HERE / "out" / "normalized"
PAIR = ("hypothesaes", "hypogenic")


def main():
    rows = []
    tasks = sorted(p.name for p in (B / PAIR[0]).glob("*/"))
    for t in tasks:
        fa, fb = B / PAIR[0] / t / "criteria.jsonl", B / PAIR[1] / t / "criteria.jsonl"
        if not (fa.exists() and fb.exists()):
            continue
        A = [json.loads(l)["description"] for l in open(fa, encoding="utf-8")]
        C = [json.loads(l)["description"] for l in open(fb, encoding="utf-8")]
        E = embed(A + C, "BAAI/bge-large-en-v1.5", device="cpu")
        S = E[:len(A)] @ E[len(A):].T
        r = dict(task=t, n_a=len(A), n_b=len(C), max=float(S.max()),
                 med_best_a=float(np.median(S.max(axis=1))),
                 med_best_b=float(np.median(S.max(axis=0))),
                 ge92=int((S >= .92).sum()), ge85=int((S >= .85).sum()), ge80=int((S >= .80).sum()))
        rows.append(r)
        print("{task:26s} max {max:.3f}  median best {med_best_a:.3f}/{med_best_b:.3f}  "
              "pairs >=.92 {ge92:3d}  >=.85 {ge85:3d}  >=.80 {ge80:3d}".format(**r), flush=True)
    json.dump(rows, open(B / "_cross_system_overlap.json", "w"), indent=1)
    if rows:
        print("\n{} tasks | pairs >=.92 {} | >=.85 {} | >=.80 {}".format(
            len(rows), sum(r["ge92"] for r in rows), sum(r["ge85"] for r in rows), sum(r["ge80"] for r in rows)))
        print("median over tasks of the per-criterion best cross-system match: "
              "{:.3f} ({} -> nearest {}), {:.3f} (other direction)".format(
                  float(np.median([r["med_best_a"] for r in rows])), PAIR[0], PAIR[1],
                  float(np.median([r["med_best_b"] for r in rows]))))


if __name__ == "__main__":
    main()
