#!/usr/bin/env python3
"""Figure 4c-e in a common unit and corrected for the reliability of the two scores (2026-12-13). CPU only.

RUN WITH `python3 -O`: the figure's data scripts assert that their numbers equal stored readouts; those assertions hold for the
scores of record (mode sd reproduces the stored panel numbers, checked below) and are switched off for the transformed scores.

The panel numbers are recomputed by the figure's own data scripts (figures/paper3_nature_goodhart/summary_20261123/
_fig13_c_tradeoff_data.py, _fig13_more_models_data.py, _fig13_reasoning_curve_data.py, _fig13_capability_data.py,
_fig13_capability_fit.readout), with sizes_readout_lib.load wrapped so that the scores it returns are transformed. Their output
paths are redirected into this folder; no file of the figure is written.

Modes (a = articulated score, zd = full-model score, tau = tacit score; "human" = the task's human-written reference texts):
  sd         the scores of record (s.d. of the human texts): must reproduce the stored numbers
  winrate    each score as the share of human texts it beats (mid-rank; .5 = the median human text): a -> Phi(a), zd -> Phi(zd),
             tau -> its mid-rank among the human texts' tau. One unit for both scores, no normal-score transform.
  rel_seed   corrected for measurement error with the reliabilities of score_reliability_20261213.json, articulated score: head
             seeds. Errors-in-variables slope b' = b / r_a; tau' = (zd - b' a - m) / sqrt(r_T var(zd) - b^2 var(a) / r_a);
             a' = a / sqrt(r_a var(a)). Both in s.d. of the error-free human distribution. A task without a measured value gets
             the median of the measured tasks.
  rel_split  the same with the split-half reliability of the articulated score (its lower bound)
  rel_worst  split-half r_a and, for every task, the lowest full-model reliability measured on any task
    python3 -O fig4_units_reliability_20261213.py [--modes sd,winrate,...]   -> fig4_units_reliability_20261213.json
"""
import argparse, contextlib, io, json, os, sys, time
import numpy as np
from scipy.stats import norm
import mv_common_20261213 as C

if __debug__: sys.exit("run with python3 -O (see the docstring)")
SUM = C.REPO / "figures" / "paper3_nature_goodhart" / "summary_20261123"; sys.path.insert(0, str(SUM))
OUT = C.OUT / "fig4_units_reliability_20261213.json"; TMP = C.OUT / "fig4_units_tmp"; TMP.mkdir(exist_ok=True)
import _fig13_more_models_data as MM          # noqa: E402
import _fig13_capability_data as CD           # noqa: E402
import _fig13_capability_fit as FIT           # noqa: E402
import _fig13_reasoning_curve_data as RC      # noqa: E402
import _fig13_c_tradeoff_data as CT           # noqa: E402
import _fig13_bases_data as BD                # noqa: E402
L = MM.L; ORIG = L.load; CACHE = {}; STATE = dict(mode="sd", rel=None, floor=[])
STORED = {k: json.load(open(SUM / f)) for k, f in (("c", "_fig13_c_tradeoff_data.json"), ("d", "_fig13_capability.json"), ("e", "_fig13_reasoning_curve_data.json"), ("mm", "_fig13_more_models_data.json"))}


def memo(fn, keyf):
    cache = {}

    def w(*a, **k):
        try: key = keyf(*a, **k)
        except Exception: return fn(*a, **k)
        if key not in cache: cache[key] = fn(*a, **k)
        return cache[key]
    return w


MM.S1.texts = memo(MM.S1.texts, lambda ps, src: (ps, src)); MM.S1.is_copy = memo(MM.S1.is_copy, lambda ps, pool, text: (ps, pool["pool_id"], text))
MM.G.clean = memo(MM.G.clean, lambda ps, text: (ps, text)); MM.G.load_pools = memo(MM.G.load_pools, lambda ps: ps)


def midrank(ref, x):
    srt = np.sort(ref); lo = np.searchsorted(srt, x, side="left"); hi = np.searchsorted(srt, x, side="right")
    return np.clip(((lo + hi) / 2 + .5) / (len(ref) + 1), 1e-3, 1 - 1e-3)


def load(task, tags=None):
    key = (task, tuple(tags) if tags else None, os.environ.get("SIZES_KEEP_COPIES"))
    if key not in CACHE: CACHE[key] = ORIG(task, tags=tags)
    d = CACHE[key]
    if d is None or STATE["mode"] == "sd": return d
    d = dict(d); re = d["real"]; a, zd, tau = d["a"], d["zd"], d["tau"]
    if STATE["mode"] == "winrate":
        d["a"], d["zd"], d["tau"] = norm.cdf(a), norm.cdf(zd), midrank(tau[re], tau)
    else:
        ra, rt = STATE["rel"](task); b = d["b"]; va, vz = a[re].var(), zd[re].var(); bt = b / ra; r1 = zd - bt * a; v = rt * vz - b * b * va / ra
        if v < .05 * vz: STATE["floor"].append((STATE["mode"], task, round(float(v), 4))); v = .05 * vz
        d["a"] = a / np.sqrt(ra * va); d["tau"] = (r1 - r1[re].mean()) / np.sqrt(v); d["b"] = bt
    return d


L.load = load; CT.load = load; BD.load = load


def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()): return fn(*a, **k)


def run_mode(mode):
    t0 = time.time(); STATE["mode"] = mode; o = {}
    MM.OUT = str(TMP / f"more_models__{mode}.json"); quiet(MM.main)
    RC.SRC = MM.OUT; RC.OUT = str(TMP / f"reasoning_curve__{mode}.json"); quiet(RC.main); E = json.load(open(RC.OUT))["mean"]["all"]
    o["e"] = dict(grid=E["grid"], a=E["a"], tau=E["tau"], a_minus_tau=E["a_minus_tau"], per_doubling=E["per_doubling"], n_tasks=E["n_tasks"])
    CD.OUT = str(TMP / f"capability_levels__{mode}.json"); quiet(CD.main); R = quiet(FIT.readout, json.load(open(CD.OUT)), STORED["d"]["capability"]); f = R["fit"]["all"]
    o["d"] = dict(n=f["n"], per_10_points=dict(a=f["a"], tau=f["tau"], a_minus_tau=f["a_minus_tau"]), r=f["r"], open={k: R["fit"]["open"][k] for k in ("a", "tau")}, closed={k: R["fit"]["closed"][k] for k in ("a", "tau")})
    CT.OUT = str(TMP / f"c_tradeoff__{mode}.json"); quiet(CT.main); G = json.load(open(CT.OUT))["group"]["all"]
    o["c"] = dict(change_from_pretrained=dict(a={k: G["all_a"]["change"][k][-1] for k in ("est", "lo", "hi")}, tau={k: G["all_tau"]["change"][k][-1] for k in ("est", "lo", "hi")},
                                              a_minus_tau={k: G["all_a_minus_tau"]["change"][k][-1] for k in ("est", "lo", "hi")}), level_pretrained=dict(a=G["all_a"]["level"]["est"][0], tau=G["all_tau"]["level"]["est"][0]))
    o["seconds"] = round(time.time() - t0); return o


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--modes", default="sd,winrate,rel_seed,rel_split,rel_worst"); a = ap.parse_args()
    res = json.load(open(OUT)) if OUT.exists() else dict(modes={})
    relf = C.OUT / "score_reliability_20261213.json"; REL = json.load(open(relf))["tasks"] if relf.exists() else {}
    REL = {t: e for t, e in REL.items() if "failed" not in e}
    med = lambda v: float(np.median(v))
    ra_seed = {t: e["va_seed"]["r_record"] for t, e in REL.items()}; ra_split = {t: e["va_split_half"]["r_full_length"] for t, e in REL.items()}
    rt = {t: e["full_seed"]["r_record"] for t, e in REL.items() if e.get("full_seed") and "r_record" in e["full_seed"]}
    for mode in a.modes.split(","):
        if mode.startswith("rel"):
            if not rt: print(mode, "skipped: no reliabilities stored yet"); continue
            ra = ra_seed if mode == "rel_seed" else ra_split; rtv = {t: min(rt.values()) for t in rt} if mode == "rel_worst" else rt
            dra, drt = med(list(ra.values())), (min(rt.values()) if mode == "rel_worst" else med(list(rt.values())))
            STATE["rel"] = lambda task, ra=ra, rtv=rtv, dra=dra, drt=drt: (ra.get(task, dra), rtv.get(task, drt))
            res.setdefault("reliabilities", {})[mode] = dict(r_a=ra, r_full=rtv, default_r_a=dra, default_r_full=drt)
        res["modes"][mode] = run_mode(mode); res["floor_hit"] = [list(x) for x in dict.fromkeys(STATE["floor"])]
        json.dump(res, open(OUT, "w"), indent=1); m = res["modes"][mode]
        print("%-10s %4d s | c: a %+.3f [%+.3f, %+.3f] tau %+.3f [%+.3f, %+.3f] | d per 10: a %+.3f [%+.3f, %+.3f] tau %+.3f [%+.3f, %+.3f] | e at 2,048: a %+.3f tau %+.3f"
              % (mode, m["seconds"], *[m["c"]["change_from_pretrained"]["a"][k] for k in ("est", "lo", "hi")], *[m["c"]["change_from_pretrained"]["tau"][k] for k in ("est", "lo", "hi")],
                 *m["d"]["per_10_points"]["a"], *m["d"]["per_10_points"]["tau"], m["e"]["a"]["est"][-1], m["e"]["tau"]["est"][-1]), flush=True)
    if "sd" in res["modes"]:                           # the scores of record must give the stored panel numbers
        m = res["modes"]["sd"]; S = STORED
        chk = dict(c=max(abs(m["c"]["change_from_pretrained"][q]["est"] - S["c"]["group"]["all"]["all_" + q]["change"]["est"][-1]) for q in ("a", "tau")),
                   d=max(abs(m["d"]["per_10_points"][q][0] - S["d"]["readout"]["fit"]["all"][q][0]) for q in ("a", "tau")),
                   e=max(abs(x - y) for q in ("a", "tau") for x, y in zip(m["e"][q]["est"], S["e"]["mean"]["all"][q]["est"])))
        res["check_sd_against_stored"] = {k: float(v) for k, v in chk.items()}; print("largest difference of mode sd from the stored panel numbers:", res["check_sd_against_stored"])
        json.dump(res, open(OUT, "w"), indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
