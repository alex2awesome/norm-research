#!/usr/bin/env python3
"""Step 2 of the gap measurement-validity checks (2026-12-13, CPU): paired grouped bootstrap of
gap = AUC(full model) - AUC(articulated model) on the per-row frames of gap_assemble_perrow_20261213.py.

Per task, B = 3000 draws. A draw resamples the task's groups with replacement (the grouping unit stored with the
frame) and every candidate model is scored on the SAME draw, so differences respect row pairing (the design of
standard_cis_b3000.py, extended to the full model). A second set of B draws resamples rows, for comparison: several
tasks have fewer than ten groups, where a grouped bootstrap is not trustworthy, and both are reported.
A draw is a vector of integer row weights; the weighted AUC (ties counted one half) is exact for the resampled rows.

Models of a frame. Each frame holds one or more full-model vectors (T; fused variants) and one or more articulated
vectors (frame refit; full-population fit read on the frame). Three gap definitions, all from the same draws:
  best      the full-model vector and the articulated vector with the highest point AUC on the frame, FIXED across draws
            (the master table's rule: full = max(T, VAT), articulated = best articulated model). Primary.
  text      the text-only model T against the same articulated vector.
  maxdraw   max over full vectors minus max over articulated vectors, re-chosen inside every draw (shows how much the
            fixed choice matters).
Also per draw: tacit share = gap / (AUC_full - .5) under "best".

Outputs: gap_paired_bootstrap_20261213.json (per task: point, SE, 95% percentile interval, row-level SE, comparison
with the master table) and gap_paired_bootstrap_draws_20261213.npz (the draws: <task>__g and <task>__r, columns =
full vectors then articulated vectors, names in the JSON).
python3 gap_paired_bootstrap_20261213.py
"""
import json, sys, zlib
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; FR = HERE / "gap_frames_20261213"
sys.path.insert(0, str(HERE))
import gap_master_table_20261213 as MT  # noqa: E402
B = 3000; SEED = 20261213


class WAuc:
    """weighted AUC of a fixed score vector under integer row weights, O(n) per draw"""
    def __init__(self, y, p):
        self.y = np.asarray(y).astype(float); _, self.u = np.unique(np.asarray(p, float), return_inverse=True); self.K = int(self.u.max()) + 1

    def __call__(self, w):
        wp = np.bincount(self.u, weights=w * self.y, minlength=self.K); wn = np.bincount(self.u, weights=w * (1 - self.y), minlength=self.K)
        below = np.cumsum(wn) - wn; W1, W0 = wp.sum(), wn.sum()
        return float((wp * (below + .5 * wn)).sum() / (W1 * W0)) if W1 > 0 and W0 > 0 else np.nan


def ci(a):
    a = np.asarray(a); a = a[~np.isnan(a)]
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def summ(point, d):
    d = np.asarray(d); return dict(point=float(point), se=float(np.nanstd(d, ddof=1)), ci95=ci(d), boot_mean=float(np.nanmean(d)), p_gt0=float(np.nanmean(d > 0)))


def run(task, rng):
    z = np.load(FR / f"{task}.npz", allow_pickle=True); y = z["y"].astype(int); n = len(y)
    fulls = [k for k in z.files if k.startswith("full__")]; arts = [k for k in z.files if k.startswith("art__")]; names = fulls + arts
    A = [WAuc(y, z[k]) for k in names]; ones = np.ones(n); point = np.array([a(ones) for a in A])
    _, gi = np.unique(z["groups"].astype(str), return_inverse=True); G = int(gi.max()) + 1
    Dg = np.full((B, len(names)), np.nan); Dr = np.full((B, len(names)), np.nan)
    for b in range(B):
        w = np.bincount(rng.integers(0, G, G), minlength=G)[gi].astype(float); Dg[b] = [a(w) for a in A]
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float); Dr[b] = [a(w) for a in A]
    nf = len(fulls); jf = int(np.argmax(point[:nf])); ja = nf + int(np.argmax(point[nf:]))
    jt = [i for i, k in enumerate(fulls) if k in ("full__T", "full__T_seed42")][0]
    out = dict(vectors=[k.split("__", 1)[1] for k in names], n_full=nf, point_auc=dict(zip([k.split("__", 1)[1] for k in names], map(float, point))),
               full_best=fulls[jf][6:], art_best=arts[ja - nf][5:], text_model=fulls[jt][6:], n=int(n), n_groups=G, pos_share=float(y.mean()), B=B,
               n_draws_dropped_single_class=int(np.isnan(Dg[:, 0]).sum()))
    for tag, D in (("grouped", Dg), ("rows", Dr)):
        g = D[:, jf] - D[:, ja]; gt = D[:, jt] - D[:, ja]; gm = D[:, :nf].max(1) - D[:, nf:].max(1)
        sh = g / (D[:, jf] - .5); ok = ~np.isnan(g)
        out[tag] = dict(gap_best=summ(point[jf] - point[ja], g), gap_text=summ(point[jt] - point[ja], gt), gap_maxdraw=summ(point[:nf].max() - point[nf:].max(), gm),
                        auc_full=summ(point[jf], D[:, jf]), auc_art=summ(point[ja], D[:, ja]), auc_text=summ(point[jt], D[:, jt]),
                        share_tacit=summ((point[jf] - point[ja]) / (point[jf] - .5), sh),
                        r_full_art_draws=float(np.corrcoef(D[ok, jf], D[ok, ja])[0, 1]))
    return out, Dg, Dr


def main():
    asm = json.load(open(HERE / "gap_assemble_perrow_20261213.json"))["tasks"]; M = MT.master()
    res, draws = {}, {}
    for t in MT.KEYS:
        if not (FR / f"{t}.npz").exists() or not asm.get(t, {}).get("tier"):
            res[t] = dict(covered=False, field=M[t]["field"], task=M[t]["task"], master=dict(gap=M[t]["gap"], gap_plain=M[t]["gap_plain"], full=M[t]["full"], art=M[t]["art"]))
            print(f"{t}: no frame, no SE", flush=True); continue
        # one random stream per task: a task's draws do not depend on which other tasks are present
        o, Dg, Dr = run(t, np.random.default_rng([SEED, zlib.crc32(t.encode())])); a = asm[t]; g = o["grouped"]; r = o["rows"]
        o.update(covered=True, field=M[t]["field"], task=M[t]["task"], tier=a["tier"], few_groups=bool(o["n_groups"] < 10),
                 master=dict(gap=M[t]["gap"], gap_plain=M[t]["gap_plain"], full=M[t]["full"], art=M[t]["art"], full_col=M[t]["full_col"], art_col=M[t]["art_col"], share_tacit=M[t]["share_tacit"]))
        o["d_gap_vs_master"] = g["gap_best"]["point"] - M[t]["gap"]; o["d_gap_vs_master_plain"] = g["gap_best"]["point"] - M[t]["gap_plain"]
        o["d_full_vs_master"] = g["auc_full"]["point"] - M[t]["full"]; o["d_art_vs_master"] = g["auc_art"]["point"] - M[t]["art"]
        # SE used downstream: grouped where the frame has at least ten groups, else the larger of the grouped and the row-level SE
        o["se_gap_used"] = g["gap_best"]["se"] if not o["few_groups"] else max(g["gap_best"]["se"], r["gap_best"]["se"]); o["se_used_kind"] = "grouped" if not o["few_groups"] else ("grouped" if g["gap_best"]["se"] >= r["gap_best"]["se"] else "rows")
        if a["tier"] == "B_ref" and a.get("master_frame_n"):   # labelled fallback: the reference-row SE rescaled to the number of rows behind the master-table value
            k = float(np.sqrt(o["n"] / a["master_frame_n"][0])); o["rescale"] = dict(factor=k, master_frame_n=a["master_frame_n"][0], source=a["master_frame_n"][1], se_gap_rescaled=o["se_gap_used"] * k)
        res[t] = o; draws[f"{t}__g"] = Dg.astype(np.float32); draws[f"{t}__r"] = Dr.astype(np.float32)
        print(f"{t:32s} {a['tier']:9s} n {o['n']:6d} g {o['n_groups']:5d} | {o['full_best']:12s} {g['auc_full']['point']:.3f} - {o['art_best']:22s} {g['auc_art']['point']:.3f} = {g['gap_best']['point']:+.3f} "
              f"SE {g['gap_best']['se']:.3f} [{g['gap_best']['ci95'][0]:+.3f}, {g['gap_best']['ci95'][1]:+.3f}] rowSE {r['gap_best']['se']:.3f} | master {M[t]['gap']:+.3f} d {o['d_gap_vs_master']:+.3f}", flush=True)
    np.savez_compressed(HERE / "gap_paired_bootstrap_draws_20261213.npz", **draws)
    cov = [t for t in res if res[t]["covered"]]; dd = {t: abs(res[t]["d_gap_vs_master"]) for t in cov}; worst = max(dd, key=dd.get)
    A = [t for t in cov if res[t]["tier"] != "B_ref"]; dA = {t: dd[t] for t in A}; worstA = max(dA, key=dA.get)
    summary = dict(n_master=len(MT.KEYS), n_covered=len(cov), n_full_frame=len(A), n_reference_rows_only=len(cov) - len(A), not_covered=[t for t in res if not res[t]["covered"]],
                   largest_abs_discrepancy_gap=dict(task=worst, value=res[worst]["d_gap_vs_master"]), largest_abs_discrepancy_gap_full_frames=dict(task=worstA, value=res[worstA]["d_gap_vs_master"]),
                   median_abs_discrepancy_gap=float(np.median(list(dd.values()))), median_abs_discrepancy_gap_full_frames=float(np.median(list(dA.values()))),
                   n_within_010=int(sum(v <= .010 for v in dd.values())), n_within_020=int(sum(v <= .020 for v in dd.values())),
                   pearson_frame_vs_master_gap=float(np.corrcoef([res[t]["grouped"]["gap_best"]["point"] for t in cov], [res[t]["master"]["gap"] for t in cov])[0, 1]))
    json.dump(dict(B=B, seed=SEED, summary=summary, tasks=res), open(HERE / "gap_paired_bootstrap_20261213.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
