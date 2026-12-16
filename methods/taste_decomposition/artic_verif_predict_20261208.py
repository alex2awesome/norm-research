#!/usr/bin/env python3
"""Does the degree of verifiability predict the degree of articulability across tasks?

Question (2026-12-08) about the intro sentence "Less verifiable tasks are also less
articulable (rho = .63, except for humor)". The two shares are nested (the articulated model contains
the verifiable concepts, so V <= VA up to noise) and share a denominator, so some correlation is built
in. This script separates what is built in from what is not.

Data: held-out AUCs typed from tab:master-results of the Nature main.tex (Overleaf 4aa7e90,
2026-12-08). Per task: V, VA, +mined (None where no mining campaign ran), T, VAT (None where not run).
Dropped: the withdrawn patent row, the two tasks at chance (RoyalRoad market pickup, SNL
cut-for-time), RoyalRoad Magazine pick (no full model) and ICLR accept/reject (no V in the table).

Shares, on the denominator full - .5:
  verifiable share  v = (V - .5) / (full - .5)
  articulated share a = (A - .5) / (full - .5)
Conventions (all three are reported; "nested" is the one used for the headline numbers):
  nested   full = max(T, VAT), A = max(V, VA, +mined)   (V <= A <= ... by construction, as Figure 1)
  mined    full = max(T, VAT), A = +mined if it exists else VA
  plain    full = VAT if it exists else T, A = VA

Readouts:
  1. Spearman rho(v, a), bootstrap CI over tasks, leave-one-field-out.
  2. Nesting null: keep each task's v, shuffle the increment a - v across tasks, recompute rho.
  3. Relations that nesting does not build in:
       rho(v, a - v)            does verifiability go with how much articulation adds?
       rho(v, (a - v)/(1 - v))  of the signal V misses, the share A recovers
       rho(V - .5, A - V), rho(V, A) on raw AUCs
  4. Prediction: leave-one-task-out linear prediction of a from v (R^2 against predicting the mean
     of the other tasks, mean absolute error), and the same within the nesting null.

Run: python3 artic_verif_predict_20261208.py  ->  results/artic_verif_predict_28tasks.json
"""
import json
import pathlib

import numpy as np
from scipy.stats import spearmanr

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "results" / "artic_verif_predict_28tasks.json"
RNG = np.random.default_rng(0)
N_NULL, N_BOOT = 20000, 5000

# field, task, V, VA, +mined, T, VAT
ROWS = [
    ("Coding", "GitHub PR merged", .550, .631, .638, None, .692),
    ("Coding", "Stack Overflow accepted answer", .639, .733, None, .743, .764),
    ("Coding", "Competition editorial-approach", .743, .734, None, .724, .737),
    ("Coding", "Stack Overflow bounty award", .739, .787, None, .804, .811),
    ("Coding", "Stack Overflow answer votes", .638, .710, None, .723, .728),
    ("Math", "Math.SE accepted answer", .591, .632, .618, .644, .630),
    ("Math", "AoPS editorial approach", .708, .771, .772, .781, .785),
    ("Math", "Math.SE bounty award", .691, .714, None, .733, .738),
    ("Math", "Math.SE answer votes", .575, .611, .640, .654, .688),
    ("Law & policy", "N&C: received a response", .711, .775, .791, .817, .832),
    ("Law & policy", "N&C: rule change made", .591, .612, .616, .624, .636),
    ("Academia", "Spotlight/oral pick", .531, .529, .589, .594, .639),
    ("Academia", "Citation percentile", .695, .655, .724, .884, .888),
    ("Journalism", "Editorial pickup (press releases)", .653, .658, .749, .774, .750),
    ("Journalism", "Homepage placement", .643, .729, None, .740, .740),
    ("Journalism", "BBC most-read", .672, .737, .778, .823, .817),
    ("Journalism", "Tweet engagement", .542, .600, None, .643, .646),
    ("Creative writing", "Kindle Scout publisher accept", .612, .744, None, .744, .792),
    ("Creative writing", "Wigleaf Top 50", .573, .605, None, .559, .593),
    ("Creative writing", "Story upvotes (WritingPrompts)", .609, .650, .665, .792, .790),
    ("Creative writing", "RoyalRoad follower count", .610, .632, None, .699, .698),
    ("Creative writing", "Macro-norm removals (4 long-form subs)", .551, .606, None, .889, .889),
    ("Humor", "r/Jokes moderator removal", .603, .904, None, .922, .923),
    ("Humor", "Macro-norm removals (5 humor subs)", .561, .714, None, .816, .816),
    ("Humor", "#HashtagWars staff picks", .569, .529, .703, .732, .706),
    ("Humor", "Style Invitational tiers", .596, .601, None, .624, None),
    ("Humor", "Joke upvotes (r/Jokes)", .634, .689, .721, .747, .760),
]
FIELD = np.array([r[0] for r in ROWS])
TASK = [r[1] for r in ROWS]
mx = lambda *xs: max(x for x in xs if x is not None)


def shares(conv):
    v, a, Vr, Ar = [], [], [], []
    for _f, _t, V, VA, M, T, VAT in ROWS:
        if conv == "nested":
            full, A = mx(T, VAT), mx(V, VA, M)
        elif conv == "mined":
            full, A = mx(T, VAT), (M if M is not None else VA)
        else:
            full, A = (VAT if VAT is not None else T), VA
        v.append((V - .5) / (full - .5)); a.append((A - .5) / (full - .5)); Vr.append(V); Ar.append(A)
    return map(np.array, (v, a, Vr, Ar))


rho = lambda x, y: float(spearmanr(x, y)[0])


def boot(x, y):
    n = len(x); r = []
    for _ in range(N_BOOT):
        i = RNG.integers(0, n, n)
        if len(set(x[i])) > 2 and len(set(y[i])) > 2:
            r.append(rho(x[i], y[i]))
    return [round(float(q), 3) for q in np.percentile(r, [2.5, 97.5])]


def loo_predict(v, a):
    """Leave-one-task-out: linear fit of a on v against the mean of the other tasks."""
    n = len(v); pl, pm = np.zeros(n), np.zeros(n)
    for i in range(n):
        k = np.arange(n) != i
        b, c = np.polyfit(v[k], a[k], 1)
        pl[i], pm[i] = b * v[i] + c, a[k].mean()
    sse_l, sse_m = ((a - pl) ** 2).sum(), ((a - pm) ** 2).sum()
    return dict(r2_out_of_sample=round(float(1 - sse_l / sse_m), 3), mae_linear=round(float(np.abs(a - pl).mean()), 3),
                mae_mean=round(float(np.abs(a - pm).mean()), 3)), pl


res = dict(n_tasks=len(ROWS), tasks=TASK)
for conv in ("nested", "mined", "plain"):
    v, a, Vr, Ar = shares(conv)
    inc = a - v
    obs = rho(v, a)
    null = np.array([rho(v, v + RNG.permutation(inc)) for _ in range(N_NULL)])
    lofo = {f: round(rho(v[FIELD != f], a[FIELD != f]), 3) for f in dict.fromkeys(FIELD)}
    pred, pl = loo_predict(v, a)
    r2_null = []
    for _ in range(2000):
        a0 = v + RNG.permutation(inc)
        r2_null.append(loo_predict(v, a0)[0]["r2_out_of_sample"])
    rest = inc / (1 - v)   # of what V misses, the share A recovers
    d = dict(
        rho_shares=round(obs, 3), ci=boot(v, a), leave_one_field_out=lofo,
        nesting_null=dict(mean=round(float(null.mean()), 3), q025=round(float(np.percentile(null, 2.5)), 3),
                          q975=round(float(np.percentile(null, 97.5)), 3), p_null_ge_obs=round(float((null >= obs).mean()), 4)),
        rho_v_vs_increment=dict(rho=round(rho(v, inc), 3), ci=boot(v, inc), p=round(float(spearmanr(v, inc)[1]), 4)),
        rho_v_vs_share_of_remainder=dict(rho=round(rho(v, rest), 3), ci=boot(v, rest), p=round(float(spearmanr(v, rest)[1]), 4)),
        rho_raw_auc_V_vs_A=dict(rho=round(rho(Vr, Ar), 3), ci=boot(Vr, Ar)),
        rho_raw_V_vs_A_minus_V=dict(rho=round(rho(Vr - .5, Ar - Vr), 3), ci=boot(Vr - .5, Ar - Vr), p=round(float(spearmanr(Vr, Ar - Vr)[1]), 4)),
        prediction_of_a_from_v=dict(**pred, r2_under_nesting_null=dict(mean=round(float(np.mean(r2_null)), 3),
                                    q025=round(float(np.percentile(r2_null, 2.5)), 3), q975=round(float(np.percentile(r2_null, 97.5)), 3),
                                    p_null_ge_obs=round(float((np.array(r2_null) >= pred["r2_out_of_sample"]).mean()), 4))),
        without_humor=dict(rho_shares=round(rho(v[FIELD != "Humor"], a[FIELD != "Humor"]), 3),
                           rho_v_vs_increment=round(rho(v[FIELD != "Humor"], inc[FIELD != "Humor"]), 3),
                           rho_v_vs_share_of_remainder=round(rho(v[FIELD != "Humor"], rest[FIELD != "Humor"]), 3)),
        per_task={t: dict(field=f, v=round(float(x), 3), a=round(float(y), 3), loo_pred=round(float(p), 3))
                  for t, f, x, y, p in zip(TASK, FIELD, v, a, pl)},
    )
    res[conv] = d
    print(f"\n=== {conv}: n = {len(v)}")
    print(f"rho(v, a) = {obs:.2f} {d['ci']};  nesting null mean {null.mean():.2f} [{d['nesting_null']['q025']}, {d['nesting_null']['q975']}], P(null >= obs) = {d['nesting_null']['p_null_ge_obs']}")
    print("leave one field out:", lofo)
    print("rho(v, increment a - v)        =", d["rho_v_vs_increment"])
    print("rho(v, share of remainder)     =", d["rho_v_vs_share_of_remainder"])
    print("rho(V, A) raw AUC              =", d["rho_raw_auc_V_vs_A"])
    print("rho(V - .5, A - V) raw AUC     =", d["rho_raw_V_vs_A_minus_V"])
    print("prediction of a from v (LOO)   =", d["prediction_of_a_from_v"])
    print("without humor                  =", d["without_humor"])

OUT.parent.mkdir(exist_ok=True)
json.dump(res, open(OUT, "w"), indent=1)
print("\nwrote", OUT)
