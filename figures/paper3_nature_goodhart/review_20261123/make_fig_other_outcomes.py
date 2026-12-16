#!/usr/bin/env python3
"""fig_other_outcomes: do the models of task X, and the tacit part of their scores, predict a different outcome Y recorded on the same
kind of item ("route 2")? Author review, not in the paper.

Data: xoutcome.json (rung2/pools_ext/xoutcome_readout.py) and xoutcome_checks.json (xoutcome_checks.py). Items are placed on X's
preference plane built on X's human reference rows: a = criteria score, z_d = full-model score, tau = the part of z_d not explained by a.
  a  AUC of outcome Y from a, from z_d and from tau (auc_a, auc_zd, auc_tau)
  b  logistic coefficient of tau (per item-set s.d.) in a regression of Y on a and tau (beta_tau), and with the pair's covariates
     added (beta_tau_cov; covariates listed per pair in the file, e.g. the item's own vote score)
  c  checks of the science pairings (xoutcome_checks.json): AUC of the citation class in subsets of the 520 papers; within venue-year AUC
     of best-paper awards; within-year AUC of oral or spotlight
  d  best-paper awards with venue-year effects removed: logistic coefficient of tau (fixed_effects_logit.beta_tau)
  e  within venue-year AUC of tau per venue (within_group_auc_tau_by_venue; no interval stored)
Whiskers: the stored 95% bootstrap intervals (over the item set's groups). Pairs with status "too few scored items" have no values.
"""
from _common import *
from _goodhart_rows import NAME, keep, layout, shade, field_labels

XO, XC, X = J("xoutcome.json"), J("xoutcome_checks.json"), J("pool_plane_ext.json")
XO = {k: v for k, v in XO.items() if keep(k) and keep(v["x"])}
FIELD = {k: X[k]["domain"] for k in X} | {"mathse_vote_score": "Math", "cw_community": "Fiction", "jokes_community": "Humor"}
# outcome Y in words: (word that must occur in the file's description of Y, label)
OUT = {"verdict_to_citation": ("citation class", "citation class (top vs bottom quartile)"), "verdict_to_oral": ("oral", "oral or spotlight (accepted ICLR papers)"),
       "verdict_to_bestpaper": ("best-paper", "best-paper award (other venues)"), "revealed_to_oral": ("oral", "oral or spotlight (accepted ICLR papers)"),
       "revealed_to_bestpaper": ("best-paper", "best-paper award (other venues)"), "sovotes_to_accepted": ("accepted", "asker accepted the answer"),
       "sovotes_to_bounty": ("bounty", "bounty awarded to the answer"), "cosign_to_responded": ("responded", "agency responded to the comment"),
       "cosign_to_change": ("rule change", "agency made a rule change"), "cosign_to_agree": ("agreed", "agency agreed with the comment"),
       "responded_to_cosign": ("co-signing", "comment co-signed by others"), "msevotes_to_accepted": ("accepted", "asker accepted the answer"),
       "msevotes_to_bounty": ("bounty", "bounty awarded to the answer"), "wpvotes_to_award": ("award", "Reddit award or best-of pick"),
       "jokevotes_to_removal": ("removal", "moderator removal"), "removal_to_jokevotes": ("upvote", "upvote class of the joke")}
assert set(OUT) == set(XO), set(OUT) ^ set(XO)
assert all(OUT[k][0] in XO[k]["y"] for k in XO), [k for k in XO if OUT[k][0] not in XO[k]["y"]]
ok = {k: XO[k]["status"] == "ok" for k in XO}
BX = (-.85, .9)                                                     # x range of b
src_field = lambda k: FIELD[XO[k]["x"]]
order, Y, groups = layout(list(XO), src_field, sort_key=lambda k: (XO[k]["x"], -(XO[k]["beta_tau_cov"]["est"] if ok[k] else -9)), gap=.6)
e3 = lambda e: (e["est"], *e["ci"])

fig = plt.figure(figsize=(W2, 238 * MM))
axa = fig.add_axes([.33, .5, .28, .435]); axb = fig.add_axes([.635, .5, .235, .435], sharey=axa)
for ax in (axa, axb):
    shade(ax, groups); ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
axa.axvline(.5, color=INK, lw=.5, zorder=1); axb.axvline(0, color=INK, lw=.5, zorder=1)
SC = [("auc_a", A_COL, True, "o", -.24, "Criteria score"), ("auc_zd", T_COL, False, "o", 0., "Full-model score"), ("auc_tau", T_COL, True, "o", .24, "Tacit part")]
for k, y in zip(order, Y):
    if not ok[k]:
        for ax, x in ((axa, .5), (axb, 0.)):
            ax.text(x + (.01 if ax is axa else .02), y, "too few scored items", fontsize=5.5, color=MID, ha="left", va="center")
        continue
    for key, col, fill, mk, dy, _ in SC:
        m, lo, hi = e3(XO[k][key]); axa.plot([lo, hi], [y + dy] * 2, color=col, lw=.6, zorder=3)
        axa.scatter([m], [y + dy], s=9, facecolor=col if fill else "white", edgecolor=col, lw=.7, zorder=4)
    m, lo, hi = e3(XO[k]["beta_tau"]); axb.plot([lo, hi], [y - .2] * 2, color=LIGHT, lw=.7, zorder=3); axb.scatter([m], [y - .2], s=7, color=HUM, zorder=4)
    m, lo, hi = e3(XO[k]["beta_tau_cov"]); sig = lo > 0 or hi < 0
    for end, lim, mk in ((lo, BX[0], "<"), (hi, BX[1], ">")):             # interval beyond the axis: a small triangle at the axis end
        if (end < lim) if mk == "<" else (end > lim): axb.scatter([lim], [y + .2], s=7, marker=mk, color=T_COL, lw=0, zorder=4, clip_on=False)
    axb.plot([max(lo, BX[0]), min(hi, BX[1])], [y + .2] * 2, color=T_COL, lw=.8, zorder=3); axb.scatter([m], [y + .2], s=11, facecolor=T_COL if sig else "white", edgecolor=T_COL, lw=.8, zorder=4)
part = lambda k: XO[k].get("partial") and ok[k]
axa.set_ylim(Y[-1] + .75, -1.1); axa.set_yticks(Y)
axa.set_yticklabels([f"Models of {NAME[XO[k]['x']]}\n→ {OUT[k][1]}{' (stored items only)' if part(k) else ''}" for k in order], fontsize=5.5, linespacing=1.15)
axb.tick_params(labelleft=False)
axa.set_xlim(.25, .8); axa.set_xticks([.3, .4, .5, .6, .7, .8]); axa.set_xlabel("AUC of the outcome")
axb.set_xlim(*BX); axb.set_xticks([-.5, 0, .5]); axb.set_xlabel("Logistic coefficient of the tacit part\n(per s.d.)")
field_labels(axb, groups, x=1.03, ha="left")
for i, (key, col, fill, mk, dy, lab) in enumerate(SC):
    yk = 1.07 - .022 * i
    axa.scatter([.04], [yk], s=9, facecolor=col if fill else "white", edgecolor=col, lw=.7, transform=axa.transAxes, clip_on=False)
    axa.text(.075, yk, lab, transform=axa.transAxes, fontsize=6, va="center", ha="left")
for i, (col, face, s, lab) in enumerate(((HUM, HUM, 7, "With the criteria score only"), (T_COL, T_COL, 11, "With covariates added, interval excludes zero"), (T_COL, "white", 11, "With covariates added, interval includes zero"))):
    yk = 1.07 - .022 * i
    axb.scatter([.04], [yk], s=s, facecolor=face, edgecolor=col, lw=.8, transform=axb.transAxes, clip_on=False)
    axb.text(.075, yk, lab, transform=axb.transAxes, fontsize=6, va="center", ha="left")
panel(axa, "a", dx=-1.08, dy=1.06); panel(axb, "b", dx=-.07, dy=1.06)

# ------------------------------------------------------------------------------------------------ c, checks (AUC)
C = XC["citation"]
CR = [("Citation class, all papers", C["auc"]["all"]), ("Accept decision known (all accepted)", C["auc"]["decision known (all accepted)"]),
      ("Accept decision unknown", C["auc"]["decision unknown"]), ("Abstract from the review record", C["auc"]["abstract from the verdict record"]),
      ("Abstract from OpenAlex", C["auc"]["abstract from OpenAlex"]), ("Scores stored before this study", C["auc"]["stored"]), ("Scored for this study", C["auc"]["scored now"]),
      ("Citation class, within publication year", C["within_year_auc"]),
      ("Best-paper award, accept models, within venue-year", XC["verdict_to_bestpaper"]["within_group_auc"]),
      ("Best-paper award, citation models, within venue-year", XC["revealed_to_bestpaper"]["within_group_auc"]),
      ("Oral or spotlight, accept models, within year", XC["verdict_to_oral"]["within_year_auc"]),
      ("Oral or spotlight, citation models, within year", XC["revealed_to_oral"]["within_year_auc"])]
yc = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8.8, 9.8, 11.6, 12.6])
axc = fig.add_axes([.33, .045, .28, .36])
axc.axhspan(-.5, 7.5, color="#f4f4f4", lw=0, zorder=0); axc.axhspan(11.1, 13.1, color="#f4f4f4", lw=0, zorder=0)
axc.axvline(.5, color=INK, lw=.5, zorder=1); axc.spines["left"].set_visible(False); axc.tick_params(axis="y", length=0)
for (lab, e), y in zip(CR, yc):
    for key, col, fill, dy in (("a", A_COL, True, -.24), ("dense", T_COL, False, 0.), ("tau", T_COL, True, .24)):
        m, lo, hi = e[key][:3]; axc.plot([lo, hi], [y + dy] * 2, color=col, lw=.6, zorder=3)
        axc.scatter([m], [y + dy], s=9, facecolor=col if fill else "white", edgecolor=col, lw=.7, zorder=4)
axc.set_yticks(yc); axc.set_yticklabels([l for l, _ in CR], fontsize=5.5); axc.set_ylim(yc[-1] + .7, -.8)
axc.set_xlim(.35, .8); axc.set_xticks([.4, .5, .6, .7, .8]); axc.set_xlabel("AUC of the outcome")
tr = axc.get_yaxis_transform()
for y0, y1, lab in ((0, 7, "ICLR accept models\n→ citation class"), (8.8, 9.8, "→ best-paper\naward"), (11.6, 12.6, "→ oral or\nspotlight")):
    axc.text(1.03, (y0 + y1) / 2, lab, transform=tr, fontsize=6, ha="left", va="center", linespacing=1.2)
    axc.plot([1.015, 1.015], [y0 - .35, y1 + .35], transform=tr, color=INK, lw=.5, clip_on=False)
panel(axc, "c", dx=-1.08, dy=1.02)

# ------------------------------------------------------------------------------------------------ d, fixed effects; e, by venue
axd = fig.add_axes([.8, .315, .17, .07]); axe = fig.add_axes([.8, .045, .17, .16])
FE = [("Accept models", XC["verdict_to_bestpaper"]["fixed_effects_logit"]["beta_tau"]), ("Citation models", XC["revealed_to_bestpaper"]["fixed_effects_logit"]["beta_tau"])]
axd.axvline(0, color=INK, lw=.5); axd.spines["left"].set_visible(False); axd.tick_params(axis="y", length=0)
for i, (lab, (m, lo, hi)) in enumerate(FE):
    sig = lo > 0 or hi < 0; axd.plot([lo, hi], [i, i], color=T_COL, lw=.8); axd.scatter([m], [i], s=11, facecolor=T_COL if sig else "white", edgecolor=T_COL, lw=.8, zorder=3)
axd.set_yticks([0, 1]); axd.set_yticklabels([l for l, _ in FE], fontsize=5.5); axd.set_ylim(1.6, -.6); axd.set_xlim(-.3, .7); axd.set_xticks([0, .3, .6])
axd.set_xlabel("Coefficient of the tacit part,\nvenue-year effects removed", fontsize=6)
axd.set_title("Best-paper award", fontsize=6, loc="left", pad=3)
V = sorted(XC["verdict_to_bestpaper"]["within_group_auc_tau_by_venue"])
assert V == sorted(XC["revealed_to_bestpaper"]["within_group_auc_tau_by_venue"])
axe.axvline(.5, color=INK, lw=.5); axe.spines["left"].set_visible(False); axe.tick_params(axis="y", length=0)
for name, fill, dy in (("verdict_to_bestpaper", True, -.15), ("revealed_to_bestpaper", False, .15)):
    v = [XC[name]["within_group_auc_tau_by_venue"][u][0] for u in V]
    axe.scatter(v, np.arange(len(V)) + dy, s=8, facecolor=T_COL if fill else "white", edgecolor=T_COL, lw=.7, zorder=3)
axe.set_yticks(range(len(V))); axe.set_yticklabels(V, fontsize=5.5); axe.set_ylim(len(V) - .4, -.6); axe.set_xlim(.35, .8); axe.set_xticks([.4, .5, .6, .7, .8])
axe.set_xlabel("Within venue-year AUC\nof the tacit part", fontsize=6)
axe.set_title("Best-paper award, by venue\n(filled: accept models; open: citation\nmodels; no interval stored)", fontsize=6, loc="left", pad=3, linespacing=1.2)
panel(axd, "d", dx=-.62, dy=1.2); panel(axe, "e", dx=-.62, dy=1.2)

# ------------------------------------------------------------------------------------------------ numbers
for k in order:
    v = XO[k]
    if ok[k]:
        print("%-22s n %5s pos %4s | AUC a %.3f zd %.3f tau %.3f [%.3f,%.3f] | beta tau %+.2f [%+.2f,%+.2f] cov %+.2f [%+.2f,%+.2f]%s" % (
            k, v["n"], v["positives"], v["auc_a"]["est"], v["auc_zd"]["est"], *e3(v["auc_tau"]), *e3(v["beta_tau"]), *e3(v["beta_tau_cov"]), "  PARTIAL" if v["partial"] else ""))
    else:
        print("%-22s %s" % (k, v["status"]))
pos = [k for k in order if ok[k] and XO[k]["beta_tau_cov"]["ci"][0] > 0]; neg = [k for k in order if ok[k] and XO[k]["beta_tau_cov"]["ci"][1] < 0]
print("with covariates: interval above zero", pos, "below zero", neg)
nok = sum(ok.values()); ns = [XO[k]["n"] for k in order if ok[k]]
save(fig, "fig_other_outcomes", "Scores of one task's models against a different outcome of the same items",
     f"""a, AUC of a second outcome (after the arrow) from the criteria score (blue), the full-model score (purple, open) and its tacit part (purple, filled)
     of the models of another task, for {nok} item sets ({min(ns)} to {max(ns)} items; two further pairings have too few scored items, and three use only
     items with stored scores). b, Logistic coefficient of the tacit part with the criteria score in the model (grey) and with the pair's covariates added
     (purple); its interval lies above zero in {len(pos)} pairings and below zero in {len(neg)}. c, Checks of the science pairings: the citation result
     in subsets of the 520 papers and within publication year, and best-paper and oral or spotlight outcomes within venue-year or year. d, Best-paper award
     with venue-year effects removed; e, the tacit part's within venue-year AUC per venue (no interval stored). Whiskers are the stored 95% bootstrap
     intervals over each item set's groups; an interval beyond the axis ends in a triangle.""",
     [os.path.join(RES, "xoutcome.json"), os.path.join(RES, "xoutcome_checks.json"), os.path.join(RES, "pool_plane_ext.json")])
