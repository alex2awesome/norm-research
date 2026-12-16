#!/usr/bin/env python3
"""Step 3 of the gap measurement-validity checks (2026-12-13, CPU). Reads gap_paired_bootstrap_20261213.json, the
draws file and the master table; writes gap_across_task_validity_20261213.json. Three blocks:

A. RELIABILITY of the gap across tasks,  R = 1 - mean_t(SE_t^2) / Var_t(gap_t)  (Var with n - 1), the same for
   AUC_articulated and AUC_full, their across-task correlation, and the classical difference-score reliability
   (sd_X^2 r_XX + sd_Y^2 r_YY - 2 r_XY sd_X sd_Y) / (sd_X^2 + sd_Y^2 - 2 r_XY sd_X sd_Y), which assumes the two models'
   errors are uncorrelated. They are not (same rows), so the direct R, whose SE comes from the paired bootstrap, is the
   one to read. Interval: 5,000 resamples of tasks. Leave-one-task-out range.
   SE of a task = grouped-bootstrap SE; on frames with fewer than ten groups the larger of the grouped and row-level SE.
   Sets: full-frame tasks only; all covered tasks (reference-row SEs as computed, which overstate the noise of the
   master-table values because those were computed on more rows); all covered with the reference-row SEs rescaled by
   sqrt(n_reference / n_rows_behind_the_master_value) (a labelled approximation, not a measured SE).
   Point estimates: the frames' own; and the master table's (with the frames' SEs).

B. RANK STABILITY of the seven fields. A replicate draws every task's gap from its own bootstrap distribution
   (centre + a random draw's deviation from the frame point), takes the field mean (and median) and ranks the fields
   (1 = largest). Second version: tasks are also resampled with replacement inside each field. Centre = the master-table
   gap (the paper's ordering; a task without a frame is held at its master value) or the frame's own point estimate.
   The same for the tacit share gap / (AUC_full - .5). 20,000 replicates.

C. DISCRIMINANT table: Spearman of the gap with AUC_full, AUC_articulated, their mean, rows, positive share,
   |share - .5|, bank columns, groups, mean text length (bootstrap over tasks), and gap ~ field against
   gap ~ field + log(rows) + |share - .5| + AUC_articulated.
python3 gap_across_task_validity_20261213.py
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent; TD = HERE.parent; RES = TD / "results"
sys.path.insert(0, str(HERE))
import gap_master_table_20261213 as MT  # noqa: E402
RNG = np.random.default_rng(20261213); NB = 5000; NREP = 20000
boot = json.load(open(HERE / "gap_paired_bootstrap_20261213.json"))["tasks"]; asm = json.load(open(HERE / "gap_assemble_perrow_20261213.json"))["tasks"]
DR = np.load(HERE / "gap_paired_bootstrap_draws_20261213.npz"); M = MT.master(); KEYS = MT.KEYS; FIELDS = MT.FIELDS
COV = [t for t in KEYS if boot[t]["covered"]]; FULLF = [t for t in COV if boot[t]["tier"] != "B_ref"]


# ------------------------------------------------------------------ per-task quantities
def task_q(t):
    b = boot[t]; kind = "g" if b["se_used_kind"] == "grouped" else "r"; D = DR[f"{t}__{kind}"].astype(float); v = b["vectors"]
    jf, ja, jt = v.index(b["full_best"]), v.index(b["art_best"]), v.index(b["text_model"]); ok = ~np.isnan(D[:, jf]); D = D[ok]
    g = b["grouped"]; r = b["rows"]; few = b["few_groups"]; pick = lambda q: max(g[q]["se"], r[q]["se"]) if few else g[q]["se"]
    out = dict(gap=g["gap_best"]["point"], full=g["auc_full"]["point"], art=g["auc_art"]["point"], gap_text=g["gap_text"]["point"], share=g["share_tacit"]["point"],
               se_gap=pick("gap_best"), se_full=pick("auc_full"), se_art=pick("auc_art"), se_gap_text=pick("gap_text"),
               dev_gap=D[:, jf] - D[:, ja] - g["gap_best"]["point"], dev_share=(D[:, jf] - D[:, ja]) / (D[:, jf] - .5) - g["share_tacit"]["point"],
               k=b.get("rescale", {}).get("factor", 1.0), tier=b["tier"], r_err=g["r_full_art_draws"])
    return out


Q = {t: task_q(t) for t in COV}


# ------------------------------------------------------------------ A. reliability
def rel(x, se):
    x, se = np.asarray(x, float), np.asarray(se, float); v = x.var(ddof=1)
    return float(1 - np.mean(se ** 2) / v) if v > 0 else np.nan


def rel_block(tasks, x, se, label):
    x, se = np.asarray(x, float), np.asarray(se, float); n = len(x); R = rel(x, se)
    bs = [rel(x[i], se[i]) for i in (RNG.integers(0, n, n) for _ in range(NB))]
    loo = [rel(np.delete(x, i), np.delete(se, i)) for i in range(n)]
    return dict(what=label, n=n, sd_observed=float(x.std(ddof=1)), rms_se=float(np.sqrt(np.mean(se ** 2))), median_se=float(np.median(se)),
                var_observed=float(x.var(ddof=1)), mean_se2=float(np.mean(se ** 2)), var_true_estimate=float(x.var(ddof=1) - np.mean(se ** 2)), R=R,
                ci95_over_tasks=[float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))],
                leave_one_out=dict(min=float(np.min(loo)), without=tasks[int(np.argmin(loo))], max=float(np.max(loo)), without_max=tasks[int(np.argmax(loo))]))


def classical(X, Y, sx, sy):
    X, Y, sx, sy = map(lambda a: np.asarray(a, float), (X, Y, sx, sy)); vx, vy = X.var(ddof=1), Y.var(ddof=1); r = np.corrcoef(X, Y)[0, 1]
    num = vx * rel(X, sx) + vy * rel(Y, sy) - 2 * r * np.sqrt(vx * vy); den = vx + vy - 2 * r * np.sqrt(vx * vy)
    return float(num / den), float(r)


def rel_set(tasks, centre, rescale):
    se_g = np.array([Q[t]["se_gap"] * (Q[t]["k"] if rescale else 1.0) for t in tasks]); se_f = np.array([Q[t]["se_full"] * (Q[t]["k"] if rescale else 1.0) for t in tasks])
    se_a = np.array([Q[t]["se_art"] * (Q[t]["k"] if rescale else 1.0) for t in tasks])
    if centre == "frame":
        g, X, Y = (np.array([Q[t][q] for t in tasks]) for q in ("gap", "full", "art"))
    else:
        g, X, Y = (np.array([M[t][q] for t in tasks]) for q in ("gap", "full", "art"))
    out = dict(gap=rel_block(tasks, g, se_g, "gap"), auc_full=rel_block(tasks, X, se_f, "AUC full"), auc_art=rel_block(tasks, Y, se_a, "AUC articulated"))
    cd, r = classical(X, Y, se_f, se_a); n = len(tasks); bs = []
    for _ in range(NB):
        i = RNG.integers(0, n, n); bs.append(classical(X[i], Y[i], se_f[i], se_a[i])[0])
    rb = [np.corrcoef(X[i], Y[i])[0, 1] for i in (RNG.integers(0, n, n) for _ in range(NB))]
    out["r_full_art_across_tasks"] = dict(pearson=r, ci95=[float(np.nanpercentile(rb, 2.5)), float(np.nanpercentile(rb, 97.5))], spearman=float(stats.spearmanr(X, Y)[0]), n=n)
    out["classical_difference_reliability"] = dict(value=cd, ci95_over_tasks=[float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))],
                                                   note="assumes uncorrelated errors of the two models; the paired bootstrap shows they are positively correlated, see mean_error_correlation")
    out["mean_error_correlation_within_task"] = float(np.mean([Q[t]["r_err"] for t in tasks])); out["median_error_correlation_within_task"] = float(np.median([Q[t]["r_err"] for t in tasks]))
    if centre == "frame" and not rescale:
        out["gap_text_model"] = rel_block(tasks, [Q[t]["gap_text"] for t in tasks], [Q[t]["se_gap_text"] for t in tasks], "gap with the text-only model as the full model")
    return out


reliability = {"full_frames__frame_points": rel_set(FULLF, "frame", False), "all_covered__frame_points": rel_set(COV, "frame", False),
               "all_covered__frame_points__rescaled_reference_se": rel_set(COV, "frame", True), "full_frames__master_points": rel_set(FULLF, "master", False),
               "all_covered__master_points": rel_set(COV, "master", False), "all_covered__master_points__rescaled_reference_se": rel_set(COV, "master", True)}


# ------------------------------------------------------------------ B. rank stability of the fields
PAIRS = [(i, j) for i in range(len(FIELDS)) for j in range(i + 1, len(FIELDS))]


def rank_block(tasks, centre, dev, stat, resample, scale=None):
    """tasks: list of task keys in play; centre: task -> value; dev: task -> deviations (None = held fixed)"""
    f_of = {f: [t for t in tasks if M[t]["field"] == f] for f in FIELDS}; fn = np.mean if stat == "mean" else np.median
    point = np.array([fn([centre[t] for t in f_of[f]]) for f in FIELDS]); V = np.zeros((NREP, len(FIELDS)))
    for fi, f in enumerate(FIELDS):
        ts = f_of[f]; k = len(ts); c = np.array([centre[t] for t in ts])
        Dm = np.stack([(dev[t] * (scale[t] if scale else 1.0))[RNG.integers(0, len(dev[t]), NREP)] if dev.get(t) is not None else np.zeros(NREP) for t in ts], axis=1)   # (NREP, k): one independent noise draw per task
        if resample:
            pick = RNG.integers(0, k, (NREP, k)); Dn = np.stack([(dev[t] * (scale[t] if scale else 1.0))[RNG.integers(0, len(dev[t]), (NREP, k))] if dev.get(t) is not None else np.zeros((NREP, k)) for t in ts], axis=2)  # (NREP, slot, task)
            vals = c[pick] + np.take_along_axis(Dn, pick[:, :, None], axis=2)[:, :, 0]
        else:
            vals = c[None, :] + Dm
        V[:, fi] = fn(vals, axis=1)
    rk = (-V).argsort(1).argsort(1) + 1; prk = (-point).argsort().argsort() + 1
    tau = np.zeros(NREP)
    for i, j in PAIRS:
        tau += np.sign(V[:, i] - V[:, j]) * np.sign(point[i] - point[j])
    tau /= len(PAIRS)
    P = np.full((len(FIELDS), len(FIELDS)), np.nan)
    for i in range(len(FIELDS)):
        for j in range(len(FIELDS)):
            if i != j:
                P[i, j] = float(np.mean(V[:, i] > V[:, j]))
    order = [FIELDS[i] for i in np.argsort(-point)]; top3 = set(np.argsort(-point)[:3])
    return dict(n_tasks=len(tasks), n_tasks_per_field={f: len(f_of[f]) for f in FIELDS}, n_tasks_held_fixed=[t for t in tasks if dev.get(t) is None], point_order=order,
                fields={f: dict(point=float(point[i]), point_rank=int(prk[i]), mean_rank=float(rk[:, i].mean()), rank_ci95=[int(np.quantile(rk[:, i], .025, method="inverted_cdf")), int(np.quantile(rk[:, i], .975, method="inverted_cdf"))],
                                p_rank_equals_point=float(np.mean(rk[:, i] == prk[i])), sd_of_field_value=float(V[:, i].std())) for i, f in enumerate(FIELDS)},
                p_full_order_equals_point=float(np.mean((rk == prk[None, :]).all(1))), p_top_field_same=float(np.mean(rk[:, int(np.argmin(prk))] == 1)),
                p_bottom_field_same=float(np.mean(rk[:, int(np.argmax(prk))] == len(FIELDS))), p_top3_set_same=float(np.mean([set(np.argsort(-v)[:3]) == top3 for v in V[:2000]])),
                kendall_tau=dict(median=float(np.median(tau)), mean=float(tau.mean()), ci95=[float(np.percentile(tau, 2.5)), float(np.percentile(tau, 97.5))]),
                pairwise_p_row_gt_col=dict(fields=FIELDS, matrix=[[None if np.isnan(x) else round(float(x), 4) for x in row] for row in P]))


rank = {}
for metric in ("gap", "share"):
    dq = "dev_gap" if metric == "gap" else "dev_share"; mk = "gap" if metric == "gap" else "share_tacit"
    for centre in ("master", "frame"):
        tasks = KEYS if centre == "master" else COV
        c = {t: (M[t][mk] if centre == "master" else Q[t]["gap" if metric == "gap" else "share"]) for t in tasks}; dev = {t: (Q[t][dq] if t in Q else None) for t in tasks}
        for stat in ("mean", "median"):
            for res_, nm in ((False, "noise"), (True, "noise_and_tasks")):
                rank[f"{metric}__{centre}__{stat}__{nm}"] = rank_block(tasks, c, dev, stat, res_)
            if centre == "master":
                sc = {t: (Q[t]["k"] if t in Q else 1.0) for t in tasks}
                rank[f"{metric}__{centre}__{stat}__noise__rescaled_reference_se"] = rank_block(tasks, c, dev, stat, False, sc)
                rank[f"{metric}__{centre}__{stat}__noise_and_tasks__rescaled_reference_se"] = rank_block(tasks, c, dev, stat, True, sc)


# ------------------------------------------------------------------ C. discriminant table and regression
def covariates(t):
    m = M[t]; a = asm.get(t, {}); n = m["n"]; src = {}
    if m["positives"] is not None:
        pos = m["positives"] / n; src["pos"] = "audit_table_b3000.csv positives / n_scored"
    elif t == "bbc_mostread":
        pos = json.load(open(TD / "fusion" / "t0_rows" / "bbc_mostread.meta.json"))["pos_rate_E"]; src["pos"] = "fusion/t0_rows/bbc_mostread.meta.json pos_rate_E"
    elif t == "compet_editorial":
        pos = a["pos_share_heldout_frame_raw_label"]; src["pos"] = "label mean of the task's 999-row frame (tasks2)"
    else:
        z = np.load(RES / f"{t}_va_oof.npz", allow_pickle=True); pos = float(z["y"].mean()); src["pos"] = f"label mean of results/{t}_va_oof.npz"
    grp = m["groups"] if m["groups"] is not None else a.get("n_groups_heldout_frame")
    crit = a.get("n_criteria", [None])[0]
    if crit is None and t == "bbc_mostread":
        crit = 103; src["crit"] = "tasks2 frame of bbc_mostread, 103 columns (read 2026-12-13)"
    return dict(n=n, log_n=float(np.log(n)), pos=float(pos), abs_pos=float(abs(pos - .5)), groups=grp, criteria=crit, text_chars=a.get("text_chars_mean", [None])[0], src=src)


CV = {t: covariates(t) for t in KEYS}


def spear(x, y):
    ok = [i for i in range(len(x)) if x[i] is not None and y[i] is not None]; x = np.array([x[i] for i in ok], float); y = np.array([y[i] for i in ok], float); n = len(ok)
    rho, p = stats.spearmanr(x, y); bs = []
    for _ in range(NB):
        i = RNG.integers(0, n, n)
        if len(set(x[i])) > 1 and len(set(y[i])) > 1:
            bs.append(stats.spearmanr(x[i], y[i])[0])
    return dict(rho=float(rho), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], p=float(p), n=n)


def discriminant(tasks, gap, full, art):
    g = [gap[t] for t in tasks]; rows = {
        "AUC of the full model (coupled with the gap by construction: gap = full - articulated)": [full[t] for t in tasks],
        "AUC of the articulated model (coupled by construction, opposite sign)": [art[t] for t in tasks],
        "mean of the two AUCs (task difficulty without the built-in coupling)": [(full[t] + art[t]) / 2 for t in tasks],
        "labelled rows": [CV[t]["n"] for t in tasks], "positive share": [CV[t]["pos"] for t in tasks], "|positive share - .5|": [CV[t]["abs_pos"] for t in tasks],
        "columns in the articulated bank": [CV[t]["criteria"] for t in tasks], "groups": [CV[t]["groups"] for t in tasks], "mean text length (characters)": [CV[t]["text_chars"] for t in tasks]}
    return {k: spear(v, g) for k, v in rows.items()}


def ols(X, y):
    b, *_ = np.linalg.lstsq(X, y, rcond=None); res = y - X @ b; return b, float(res @ res)


def regression(tasks, gap, art):
    y = np.array([gap[t] for t in tasks]); n = len(y); sst = float(((y - y.mean()) ** 2).sum())
    Fd = np.column_stack([np.ones(n)] + [np.array([M[t]["field"] == f for t in tasks], float) for f in FIELDS[1:]])
    C = np.column_stack([[CV[t]["log_n"] for t in tasks], [CV[t]["abs_pos"] for t in tasks], [art[t] for t in tasks]])
    one = np.ones((n, 1)); _, sse_f = ols(Fd, y); _, sse_c = ols(np.column_stack([one, C]), y); bfull, sse_fc = ols(np.column_stack([Fd, C]), y)
    kf, kc = Fd.shape[1] - 1, C.shape[1]; r2 = lambda sse: 1 - sse / sst; adj = lambda sse, k: 1 - (sse / (n - k - 1)) / (sst / (n - 1))
    F1 = ((sst - sse_f) / kf) / (sse_f / (n - kf - 1)); F2 = ((sse_c - sse_fc) / kf) / (sse_fc / (n - kf - kc - 1)); F3 = ((sse_f - sse_fc) / kc) / (sse_fc / (n - kf - kc - 1))
    perm1, perm2 = [], []
    lab = np.array([M[t]["field"] for t in tasks])
    for _ in range(5000):                                   # permutation of field labels across tasks
        pl = RNG.permutation(lab); Fp = np.column_stack([np.ones(n)] + [(pl == f).astype(float) for f in FIELDS[1:]])
        perm1.append(1 - ols(Fp, y)[1] / sst); perm2.append((sse_c - ols(np.column_stack([Fp, C]), y)[1]) / sst)
    return dict(n=n, r2_field_only=r2(sse_f), adj_r2_field_only=adj(sse_f, kf), F_field_only=[float(F1), kf, n - kf - 1, float(stats.f.sf(F1, kf, n - kf - 1))], perm_p_field_only=float(np.mean(np.array(perm1) >= r2(sse_f))),
                r2_covariates_only=r2(sse_c), adj_r2_covariates_only=adj(sse_c, kc), r2_field_plus_covariates=r2(sse_fc), adj_r2_field_plus_covariates=adj(sse_fc, kf + kc),
                share_of_gap_variance_explained_by_field_before=r2(sse_f), share_of_gap_variance_explained_by_field_after_covariates=r2(sse_fc) - r2(sse_c),
                partial_r2_field_given_covariates=(sse_c - sse_fc) / sse_c, F_field_given_covariates=[float(F2), kf, n - kf - kc - 1, float(stats.f.sf(F2, kf, n - kf - kc - 1))],
                perm_p_field_given_covariates=float(np.mean(np.array(perm2) >= r2(sse_fc) - r2(sse_c))),
                F_covariates_given_field=[float(F3), kc, n - kf - kc - 1, float(stats.f.sf(F3, kc, n - kf - kc - 1))],
                covariate_coefficients_in_full_model=dict(zip(["log_rows", "abs_pos_share_minus_half", "auc_articulated"], map(float, bfull[-3:]))),
                note="AUC of the articulated model enters the gap with a minus sign, so its coefficient is partly built in")


mg = {t: M[t]["gap"] for t in KEYS}; mf = {t: M[t]["full"] for t in KEYS}; ma = {t: M[t]["art"] for t in KEYS}; mp = {t: M[t]["gap_plain"] for t in KEYS}
fg = {t: Q[t]["gap"] for t in COV}; ff = {t: Q[t]["full"] for t in COV}; fa = {t: Q[t]["art"] for t in COV}
disc = {"master_gap_nested": discriminant(KEYS, mg, mf, ma), "frame_gap": discriminant(COV, fg, ff, fa),
        "master_gap_plain": discriminant(KEYS, mp, {t: M[t]["full_plain"] for t in KEYS}, {t: M[t]["VA"] for t in KEYS})}
reg = {"master_gap_nested": regression(KEYS, mg, ma), "frame_gap": regression(COV, fg, fa), "master_gap_plain": regression(KEYS, mp, {t: M[t]["VA"] for t in KEYS})}
field_table = {f: dict(tasks=[t for t in KEYS if M[t]["field"] == f], master_gap_mean=float(np.mean([mg[t] for t in KEYS if M[t]["field"] == f])), master_gap_median=float(np.median([mg[t] for t in KEYS if M[t]["field"] == f])),
                       frame_gap_mean=float(np.mean([fg[t] for t in COV if M[t]["field"] == f])), frame_gap_median=float(np.median([fg[t] for t in COV if M[t]["field"] == f]))) for f in FIELDS}
json.dump(dict(n_master=len(KEYS), n_covered=len(COV), covered=COV, full_frames=FULLF, reference_rows_only=[t for t in COV if t not in FULLF], not_covered=[t for t in KEYS if t not in COV],
               reliability=reliability, rank_stability=rank, discriminant_spearman=disc, regression=reg, field_table=field_table, covariates=CV,
               replicates=dict(task_bootstrap=NB, rank=NREP)), open(HERE / "gap_across_task_validity_20261213.json", "w"), indent=1)

# ------------------------------------------------------------------ console summary
print(f"covered {len(COV)} of {len(KEYS)}; full frames {len(FULLF)}")
for k, v in reliability.items():
    g = v["gap"]; print(f"[reliability] {k:52s} n {g['n']:2d} gap R {g['R']:+.3f} [{g['ci95_over_tasks'][0]:+.2f}, {g['ci95_over_tasks'][1]:+.2f}] LOO {g['leave_one_out']['min']:+.2f} (-{g['leave_one_out']['without']}) .. {g['leave_one_out']['max']:+.2f} | "
                     f"sd {g['sd_observed']:.3f} rmsSE {g['rms_se']:.3f} | R full {v['auc_full']['R']:.3f} art {v['auc_art']['R']:.3f} r {v['r_full_art_across_tasks']['pearson']:.2f} classical {v['classical_difference_reliability']['value']:+.3f} "
                     f"[{v['classical_difference_reliability']['ci95_over_tasks'][0]:+.2f}, {v['classical_difference_reliability']['ci95_over_tasks'][1]:+.2f}] err r {v['mean_error_correlation_within_task']:.2f}")
for k in ("gap__master__mean__noise", "gap__master__mean__noise_and_tasks", "gap__master__median__noise", "gap__master__median__noise_and_tasks", "gap__frame__mean__noise", "gap__frame__mean__noise_and_tasks",
          "share__master__median__noise", "share__master__median__noise_and_tasks", "gap__master__mean__noise__rescaled_reference_se"):
    v = rank[k]; print(f"[rank] {k}: order {v['point_order']} | P(same order) {v['p_full_order_equals_point']:.3f} tau {v['kendall_tau']['median']:.2f} [{v['kendall_tau']['ci95'][0]:.2f}, {v['kendall_tau']['ci95'][1]:.2f}] top same {v['p_top_field_same']:.2f}")
    print("        " + " | ".join(f"{f[:8]} {d['point']:+.3f} r{d['point_rank']} mean {d['mean_rank']:.1f} [{d['rank_ci95'][0]},{d['rank_ci95'][1]}]" for f, d in v["fields"].items()))
for k, v in disc.items():
    print(f"[discriminant] {k}"); [print(f"   {n_[:70]:70s} rho {d['rho']:+.2f} [{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}] p {d['p']:.3f} n {d['n']}") for n_, d in v.items()]
for k, v in reg.items():
    print(f"[regression] {k}: n {v['n']} R2 field {v['r2_field_only']:.3f} (adj {v['adj_r2_field_only']:.3f}, F p {v['F_field_only'][3]:.3f}, perm p {v['perm_p_field_only']:.3f}) | covariates only {v['r2_covariates_only']:.3f} | both {v['r2_field_plus_covariates']:.3f} | "
          f"field after covariates {v['share_of_gap_variance_explained_by_field_after_covariates']:.3f} (partial {v['partial_r2_field_given_covariates']:.3f}, F p {v['F_field_given_covariates'][3]:.3f}, perm p {v['perm_p_field_given_covariates']:.3f})")
