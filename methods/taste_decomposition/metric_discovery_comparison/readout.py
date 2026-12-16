"""Same-frame readout for the metric-discovery head-to-head (plan §4.2, §5.7, §6).

Every bank is scored by the same judge on the same held-out rows (score_banks.py), and every
bank is aggregated by the PAPER'S OWN frozen stack -- `fusion/direction1_mirror.fit_arm`,
imported, not reimplemented -- so the only thing that differs between systems is what they
discovered.  "Ours" is the paper's audited bank exactly as stored in the E frame (VA_raw),
which was scored by the same judge of record.

Per task this reports, all on the E rows:
  T              the full text-only model (dense column of the frame)
  ours           VA of the paper's bank
  <system>       VA of that system's 20-criterion bank
  union          VA of all baseline banks stacked
  ours+union     VA of the paper's bank stacked with every baseline bank
  tacit share    (full - VA)/(full - .5) under each bank, full = max(T, VAT)
and two group-paired bootstraps (2,000 draws, the paper's own routine):
  union vs ours            does the union of baselines beat our bank?
  ours+union vs ours       do the baselines add anything on top of ours?  (P2 in the prereg:
                           if this closes a >= .05 gap, the articulability claim fails there)
H11 ("matched instrument") falls out of the same table: the tacit share under a
20-criterion bank from a matched proposer, for every system.

Output: out/readout/<task>.json and out/readout/summary.md.
"""
from __future__ import annotations
import argparse, importlib.util, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
TD = HERE.parent
OUT = HERE / "out"
FRAME = TD / "fusion" / "t0_rows"


def load_mirror():
    spec = importlib.util.spec_from_file_location("d1_mirror", TD / "fusion" / "direction1_mirror.py")
    m = importlib.util.module_from_spec(spec)
    sys.argv = [sys.argv[0]]  # the mirror parses no args at import, but be safe
    spec.loader.exec_module(m)
    return m


def load_frame(task):
    z = np.load(FRAME / f"{task}.npz", allow_pickle=True)
    meta = json.load(open(FRAME / f"{task}.meta.json"))
    return {"ids": np.array([str(i) for i in z["ids"]]), "y": z["y"].astype(int),
            "groups": z["groups"].astype(str), "dense": z["dense"].astype(float),
            "VA_raw": z["VA_raw"].astype(float), "family": meta["family"]}


def load_scores(system, task, ids):
    p = OUT / "scores" / system / f"{task}.npz"
    if not p.exists():
        return None
    z = np.load(p, allow_pickle=True)
    sid = np.array([str(i) for i in z["ids"]])
    assert (sid == ids).all(), f"{system}/{task}: score rows are not in frame order"
    return {"X": z["X"].astype(float), "names": list(z["names"]), "na_rate": float(z["na_rate"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--systems", nargs="*", default=["hypothesaes", "hypogenic"])
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    M = load_mirror()
    tasks = a.tasks or sorted({p.stem for s in a.systems for p in (OUT / "scores" / s).glob("*.npz")})
    (OUT / "readout").mkdir(parents=True, exist_ok=True)
    rows = []
    for task in tasks:
        done = OUT / 'readout' / f'{task}.json'
        if done.exists() and not a.force:
            rows.append(json.load(open(done))); print(f'{task}: cached'); continue
        fr = load_frame(task)
        banks = {s: load_scores(s, task, fr["ids"]) for s in a.systems}
        banks = {s: b for s, b in banks.items() if b is not None}
        if not banks:
            continue
        y, g, dense, fam = fr["y"], fr["groups"], fr["dense"], fr["family"]
        T = float(M.roc_auc_score(y, dense))
        res = {"task": task, "family": fam, "n_E": int(len(y)), "T": T, "banks": {}}

        def arm(tag, X):
            r = M.fit_arm(fam, X, dense, y, g)
            full = max(T, r["VAT_nl_mean"])
            res["banks"][tag] = {"k": int(X.shape[1]), "VA": r["VA_nl_mean"], "VA_spread": r["VA_nl_spread"],
                                 "VAT": r["VAT_nl_mean"], "full": full,
                                 "gap": full - r["VA_nl_mean"], "tacit_share": (full - r["VA_nl_mean"]) / (full - .5)}
            return r["_oof_VA_nl0"]

        oof = {}
        oof["ours"] = arm("ours", fr["VA_raw"])
        for s, b in banks.items():
            oof[s] = arm(s, b["X"])
            res["banks"][s]["na_rate"] = b["na_rate"]
        if len(banks) > 1:
            U = np.column_stack([b["X"] for b in banks.values()])
            oof["union"] = arm("union", U)
        else:
            U = next(iter(banks.values()))["X"]
            oof["union"] = oof[next(iter(banks))]
            res["banks"]["union"] = dict(res["banks"][next(iter(banks))])
        oof["ours+union"] = arm("ours+union", np.column_stack([fr["VA_raw"], U]))
        res["boot"] = {
            "union_minus_ours": M.group_paired_boot(y, oof["union"], oof["ours"], g, n_boot=a.n_boot),
            "ours_union_minus_ours": M.group_paired_boot(y, oof["ours+union"], oof["ours"], g, n_boot=a.n_boot),
        }
        json.dump(res, open(OUT / "readout" / f"{task}.json", "w"), indent=1)
        b = res["banks"]
        line = (f"{task:24s} T {T:.3f} | ours {b['ours']['VA']:.3f} (k={b['ours']['k']}) | "
                + " | ".join(f"{s} {b[s]['VA']:.3f}" for s in banks)
                + f" | union {b['union']['VA']:.3f} | ours+union {b['ours+union']['VA']:.3f}"
                + f" || union-ours {res['boot']['union_minus_ours']['estimate']:+.3f} "
                  f"[{res['boot']['union_minus_ours']['ci95'][0]:+.3f},{res['boot']['union_minus_ours']['ci95'][1]:+.3f}]"
                + f" | added on top of ours {res['boot']['ours_union_minus_ours']['estimate']:+.3f} "
                  f"[{res['boot']['ours_union_minus_ours']['ci95'][0]:+.3f},{res['boot']['ours_union_minus_ours']['ci95'][1]:+.3f}]")
        print(line, flush=True)
        rows.append(res)

    # summary table
    lines = ["| task | n_E | T | ours (k) | " + " | ".join(a.systems) + " | union | ours+union | union − ours [95% CI] | added on top of ours [95% CI] | tacit share: ours / " + " / ".join(a.systems) + " |",
             "|---|---|---|---|" + "---|" * len(a.systems) + "---|---|---|---|---|"]
    for r in rows:
        b = r["banks"]; bo = r["boot"]
        lines.append(f"| {r['task']} | {r['n_E']:,} | {r['T']:.3f} | {b['ours']['VA']:.3f} ({b['ours']['k']}) | "
                     + " | ".join(f"{b[s]['VA']:.3f}" if s in b else "—" for s in a.systems)
                     + f" | {b['union']['VA']:.3f} | {b['ours+union']['VA']:.3f} | {bo['union_minus_ours']['estimate']:+.3f} [{bo['union_minus_ours']['ci95'][0]:+.3f}, {bo['union_minus_ours']['ci95'][1]:+.3f}] "
                     + f"| {bo['ours_union_minus_ours']['estimate']:+.3f} [{bo['ours_union_minus_ours']['ci95'][0]:+.3f}, {bo['ours_union_minus_ours']['ci95'][1]:+.3f}] "
                     + f"| {b['ours']['tacit_share']:.3f} / " + " / ".join(f"{b[s]['tacit_share']:.3f}" if s in b else "—" for s in a.systems) + " |")
    open(OUT / "readout" / "summary.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
