"""Figure 1 gap (VAT - VA, typed from tab:master-results of the Nature main.tex on 2026-11-22; T where VAT was not run) against the generated-text
measures of results/goodhart_v2/pool_plane_patterns.csv, across the 28 master-table tasks that have generated text (CPU).
  python3 fig1_gap_vs_generated_20261122.py -> ../../results/goodhart_v2/fig1_gap_vs_generated.json"""
import os; os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "goodhart_v2"))
import csv, json, numpy as np
from scipy.stats import spearmanr, pearsonr
# task key -> (VA, +mined or None, T or None, VAT or None), typed from tab:master-results of the Nature main.tex (2026-11-22)
M = {"code_v3": (.631, .638, None, .692), "so_accepted": (.733, None, .743, .764), "compet_editorial": (.734, None, .724, .737), "so_bounty": (.787, None, .804, .811),
     "so_votes": (.710, None, .723, .728), "mathse_accepted_verdict": (.632, .618, .644, .630), "aops_curation": (.771, .772, .781, .785), "mathse_bounty": (.714, None, .733, .738),
     "mathse": (.611, .640, .654, .688), "nc_responded": (.775, .791, .817, .832), "nc_outcome": (.612, .616, .624, .636), "peer_verdict": (.654, .668, .777, .747),
     "peer_curation": (.529, .589, .594, .639), "peer_revealed": (.655, .724, .884, .888), "press_verdict": (.658, .749, .774, .750), "homepage_curation_storygrouped": (.729, None, .740, .740),
     "bbc_mostread": (.737, .778, .823, .817), "journalism_tweets": (.600, None, .643, .646), "kindle_scout": (.744, None, .744, .792), "cw_wigleaf_curation": (.605, None, .559, .593),
     "CW402": (.650, .665, .792, .790), "rr_community": (.632, None, .699, .698), "chandra_cw_v2": (.606, None, .889, .889), "jokes_removal_v2": (.904, None, .922, .923),
     "chandra_humor_v2": (.714, None, .816, .816), "hashtagwars_verdict": (.529, .703, .732, .706), "si_v2": (.601, None, .624, None), "jokes": (.689, .721, .747, .760)}
R = {r["task"]: r for r in csv.DictReader(open("pool_plane_patterns.csv"))}; f = lambda r, k: float(r[k]) if r.get(k) not in (None, "", "nan") else np.nan
print("tasks in patterns:", len(R), "| master rows typed:", len(M), "| in both:", len(set(R) & set(M)), "| typed but missing:", sorted(set(M) - set(R)))
A = list(R.values())
for k in ("r_human", "r_generated", "pct_human", "pct_generated", "tau", "tau_human", "excess"):
    v = np.array([f(r, k) for r in A]); print("%-14s all %d tasks: mean %+.3f median %+.3f  [min %+.2f, max %+.2f]" % (k, np.isfinite(v).sum(), np.nanmean(v), np.nanmedian(v), np.nanmin(v), np.nanmax(v)))
rh, rg = np.array([f(r, "r_human") for r in A]), np.array([f(r, "r_generated") for r in A]); ok = np.isfinite(rh) & np.isfinite(rg)
print("r_generated below r_human in %d of %d; mean share explained r^2: human %.2f generated %.2f" % ((rg[ok] < rh[ok]).sum(), ok.sum(), np.mean(rh[ok] ** 2), np.mean(rg[ok] ** 2)))
ph, pg = np.array([f(r, "pct_human") for r in A]), np.array([f(r, "pct_generated") for r in A]); ok = np.isfinite(ph) & np.isfinite(pg); print("pct_generated below pct_human in %d of %d" % ((pg[ok] < ph[ok]).sum(), ok.sum()))
T = sorted(set(R) & set(M)); rng = np.random.default_rng(0)
gaps = {"VAT - VA (Figure 1)": [(M[t][3] if M[t][3] is not None else M[t][2]) - M[t][0] for t in T],
        "max(T, VAT) - max(VA, mined)": [max(x for x in M[t][2:] if x is not None) - max(x for x in M[t][:2] if x is not None) for t in T],
        "relative: (VAT - VA) / (VAT - .5)": [((M[t][3] if M[t][3] is not None else M[t][2]) - M[t][0]) / ((M[t][3] if M[t][3] is not None else M[t][2]) - .5) for t in T]}
g0 = np.array(gaps["VAT - VA (Figure 1)"]); print("\nFigure 1 gap over %d tasks: mean %.3f median %.3f min %.3f max %.3f; pool pipeline's own gap (auc_dense - auc_articulated) on the same tasks: mean %.3f; Spearman of the two %.2f" % (
    len(T), g0.mean(), np.median(g0), g0.min(), g0.max(), np.nanmean([f(R[t], "auc_dense") - f(R[t], "auc_articulated") for t in T]), spearmanr(g0, [f(R[t], "auc_dense") - f(R[t], "auc_articulated") for t in T], nan_policy="omit")[0]))
out = {}
for gn, g in gaps.items():
    g = np.array(g); print("\n" + gn)
    for k, lab in (("tau", "tacit value of the criteria pick, generated"), ("excess", "the same minus the human baseline"), ("tau_len_removed", "the same, length removed"), ("r_generated", "within-prompt correlation of the two scores, generated"),
                   ("r_human", "correlation of the two scores, human"), ("pct_generated", "percentile of the criteria pick on the full model, generated"), ("pct_human", "the same, human pools"), ("tau_human", "tacit value of the pick, human pools")):
        y = np.array([f(R[t], k) for t in T]); ok = np.isfinite(y); rho, p = spearmanr(g[ok], y[ok])
        bs = []
        for _ in range(4000):
            i = rng.integers(0, ok.sum(), ok.sum()); bs.append(spearmanr(g[ok][i], y[ok][i])[0])
        print("  %-62s rho %+.2f [%+.2f, %+.2f] p = %.2f (n = %d)" % (lab, rho, np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5), p, ok.sum())); out.setdefault(gn, {})[k] = [round(float(rho), 3), round(float(np.nanpercentile(bs, 2.5)), 3), round(float(np.nanpercentile(bs, 97.5)), 3), round(float(p), 3), int(ok.sum())]
    y = np.array([f(R[t], "r_human") - f(R[t], "r_generated") for t in T]); ok = np.isfinite(y); rho, p = spearmanr(g[ok], y[ok]); print("  %-62s rho %+.2f p = %.2f (n = %d)" % ("drop in correlation, human minus generated", rho, p, ok.sum())); out[gn]["r_drop"] = [round(float(rho), 3), round(float(p), 3), int(ok.sum())]
json.dump(dict(tasks=T, gap_fig1=dict(zip(T, map(float, g0))), correlations=out), open("fig1_gap_vs_generated.json", "w"), indent=1)
print("\nper task (sorted by Figure 1 gap): gap, tau generated, r_human, r_generated")
for t in sorted(T, key=lambda t: gaps["VAT - VA (Figure 1)"][T.index(t)]): print("  %-32s %+.3f  %+.2f  %.2f  %.2f" % (t, gaps["VAT - VA (Figure 1)"][T.index(t)], f(R[t], "tau"), f(R[t], "r_human"), f(R[t], "r_generated")))
