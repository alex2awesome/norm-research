#!/usr/bin/env python3
"""Alternative 1 to Table 1: domain x channel grid of paired log bars.

Each of the 44 CreativePreferences datasets appears once, in the cell for its
domain (column) and preference channel (row).  Every dataset shows the SAME two
facts and nothing else: a thick bar for labeled texts and a thin bar underneath
for recorded preference acts, both on one shared log axis (both are counts of
things, so one axis is honest), with the value printed at each bar tip.  Row and
column margins carry the channel and domain totals.

Reads figures/creativepreferences_inventory_counts.csv; writes datagrid_alt1.pdf
(exactly \\textwidth x 3.18in, so point sizes here are true print sizes) and a
200 dpi PNG preview.  Read-only w.r.t. every other file in the repo.

Conventions kept from make_datagrid_fig.py: * = label from an LLM judge (no human
preference act recorded), dagger = New Yorker caption contest.
"""
import csv
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- palette
# House ink (unchanged): accent #46237a, grey #9aa3b2, dark #333d4d.
# Channel hues are a 3-slot categorical set validated with the dataviz
# validator (lightness band / chroma floor / CVD dE 13.7 / contrast: all PASS).
ACC, GREY, DARK = "#46237a", "#9aa3b2", "#333d4d"
CH_COL = {"gatekeeper verdict": "#6f4bb0",
          "expert curation": "#b8701a",
          "community/crowd": "#00998c"}
MIDGREY = "#7b8493"
CH_TINT = {"gatekeeper verdict": "#b29ad8",
           "expert curation": "#dcb389",
           "community/crowd": "#7fccc5"}

FIELDS = ["Coding", "Math", "Law & policy", "Academia", "Journalism",
          "Fiction", "Humor"]
CHANNELS = ["gatekeeper verdict", "expert curation", "community/crowd"]
ROWLAB = ["gatekeeper\nverdict", "expert\ncuration", "community\n/ crowd"]

SHORT = {
    "GitHub PR merged": "GitHub PR merged",
    "Stack Overflow accepted answer": "SO accepted answer",
    "mathlib PR merged": "mathlib PR merged",
    "Math.SE accepted answer": "Math.SE accepted",
    "Patent application granted": "patent granted",
    "Comment received a response": "N&C: response",
    "ICLR accept/reject": "ICLR accept",
    "Editorial pickup (press releases)": "press pickup",
    "Book deals (RoyalRoad market pickup)": "book deals",
    "Kindle Scout publisher acceptance": "Kindle Scout",
    "Macro-norm removals (long-form subs)": "sub removals",
    "WritingPrompts mod-removals": "WP removals",
    "r/Jokes mod-removals": "r/Jokes removals",
    "Macro-norm removals (humor subs)": "sub removals",
    "SNL cut-for-time": "SNL cut-for-time",
    "Competition editorial-approach match": "editorial match*",
    "Stack Overflow bounty award": "SO bounty",
    "Release-highlight picks": "release highlights",
    "AoPS editorial approach": "AoPS approach*",
    "Math.SE bounty award": "Math.SE bounty",
    "Comment: change made": "N&C: change made",
    "Best-paper awards": "best-paper awards",
    "Spotlight/oral pick": "spotlight/oral",
    "Homepage placement": "homepage placement",
    "Curated-venue pick (Wigleaf Top 50)": "Wigleaf Top 50",
    "Reedsy winner/shortlist": "Reedsy contests",
    "RoyalRoad Community Magazine": "RR magazine",
    "Reddit awards / best-of (WP)": "Reddit awards",
    "#HashtagWars staff picks": "#HashtagWars",
    "Style Invitational tiers": "Style Invitational",
    "Caption-contest finalists (New Yorker)": "caption finalists†",
    "McSweeney's archive": "McSweeney's",
    "Stack Overflow answer votes": "SO answer votes",
    "PR linked-issue reactions": "PR issue reactions",
    "Math.SE answer votes": "Math.SE votes",
    "Comment co-signing": "N&C: co-signing",
    "Law SE answer votes": "Law SE votes",
    "Citation percentile": "citations",
    "Tweet engagement": "tweet engagement",
    "BBC most-read": "BBC most-read",
    "Story upvotes (WritingPrompts)": "WP story upvotes",
    "RoyalRoad follower counts": "RR followers",
    "Joke upvotes (r/Jokes)": "joke upvotes",
    "Crowd-loved captions (New Yorker)": "crowd captions†",
}


def fmt(n):
    if n >= 1e6:
        return f"{n/1e6:.1f}M" if n < 1e7 else f"{n/1e6:.0f}M"
    if n >= 1e3:
        return f"{n/1e3:.1f}k" if n < 1e4 else f"{n/1e3:.0f}k"
    return f"{n:,}"


rows = list(csv.DictReader(
    open(os.path.join(HERE, "creativepreferences_inventory_counts.csv"))))
for r in rows:
    r["texts"], r["judgments"] = int(r["texts"]), int(r["judgments"])
grid = {(f, c): [] for f in FIELDS for c in CHANNELS}
for r in rows:
    grid[(r["domain"], r["channel"])].append(r)

# ---------------------------------------------------------------- geometry
# Axes span the whole figure and data units ARE inches, so every size below is
# a physical print size at width=\textwidth.
W, H = 5.5, 3.18
LEFT, RIGHT = 0.705, 5.47
GRID_TOP, GRID_BOT = H - 0.415, 0.215
PAD = 0.075
COLW = (RIGHT - LEFT) / len(FIELDS)

BAR_X = 0.014          # bar origin inside the column
BAR_L = 0.455          # length of a full-scale bar
LO, HI = 1.5, 8.6      # log10 window of the shared axis
GUIDES = [3, 5, 7]

nmax = [max(len(grid[(f, c)]) for f in FIELDS) for c in CHANNELS]   # 4, 4, 2
U = (GRID_TOP - GRID_BOT - len(CHANNELS) * PAD) / sum(nmax)
ROW_H = [n * U + PAD for n in nmax]

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "dejavuserif"})
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")
REND = fig.canvas.get_renderer()


def tw(s, size, **kw):
    """Width of a string, in inches (= data units here)."""
    t = ax.text(0, -9, s, fontsize=size, **kw)
    w = t.get_window_extent(renderer=REND).width / fig.dpi
    t.remove()
    return w


def barlen(v):
    if v <= 0:
        return 0.0
    return max(0.012, (math.log10(v) - LO) / (HI - LO) * BAR_L)


# ---------------------------------------------------------------- headers
tot_tx, tot_ac = sum(r["texts"] for r in rows), sum(r["judgments"] for r in rows)
ax.text(0.03, H - 0.055, f"{len(rows)} datasets", fontsize=4.6, va="top",
        color=DARK, fontweight="bold")
ax.text(0.03, H - 0.135, f"{fmt(tot_tx)} texts\n{fmt(tot_ac)} acts",
        fontsize=4.3, va="top", color=ACC, linespacing=1.25)

for ci, f in enumerate(FIELDS):
    xc = LEFT + (ci + .5) * COLW
    tx = sum(r["texts"] for r in rows if r["domain"] == f)
    ac = sum(r["judgments"] for r in rows if r["domain"] == f)
    ax.text(xc, H - 0.055, f, fontsize=5.3, ha="center", va="top",
            color="#1c1c1c", fontweight="bold")
    ax.text(xc, H - 0.155, f"{fmt(tx)} texts · {fmt(ac)} acts", fontsize=3.9,
            ha="center", va="top", color=ACC)
    if ci:
        ax.plot([LEFT + ci * COLW] * 2, [GRID_BOT - 0.01, GRID_TOP + 0.045],
                color="#e6e6ea", lw=.4, zorder=0)

# ---------------------------------------------------------------- cells
ytop = GRID_TOP
for ri, ch in enumerate(CHANNELS):
    ybot = ytop - ROW_H[ri]
    ax.plot([0.03, RIGHT], [ytop + 0.022] * 2, color=GREY, lw=.45, zorder=1)
    tx = sum(r["texts"] for r in rows if r["channel"] == ch)
    ac = sum(r["judgments"] for r in rows if r["channel"] == ch)
    ax.text(LEFT - 0.045, ytop - 0.055, ROWLAB[ri], fontsize=5.1, ha="right",
            va="top", color=CH_COL[ch], fontweight="bold", linespacing=1.15)
    ax.text(LEFT - 0.045, ytop - 0.055 - (0.075 * 2 + 0.03),
            f"{fmt(tx)} texts\n{fmt(ac)} acts", fontsize=4.0, ha="right",
            va="top", color=ACC, linespacing=1.2)

    for ci, f in enumerate(FIELDS):
        cell = sorted(grid[(f, ch)], key=lambda r: -r["texts"])
        x0 = LEFT + ci * COLW + BAR_X
        for g in GUIDES:                       # decade guides, very light
            gx = x0 + (g - LO) / (HI - LO) * BAR_L
            ax.plot([gx, gx], [ybot + 0.03, ytop - 0.01], color="#ededf1",
                    lw=.35, zorder=0)
        blk = len(cell) * U
        yk = ytop - (ROW_H[ri] - blk) / 2 + 0.012
        for r in cell:
            name = SHORT.get(r["dataset"], r["dataset"])
            fs = 4.3
            while tw(name, fs, fontweight="bold") > COLW - 0.02 and fs > 3.4:
                fs -= .1
            ax.text(x0 - 0.004, yk, name, fontsize=fs, va="top", ha="left",
                    color=DARK, fontweight="bold")
            # thick bar = texts
            lt = barlen(r["texts"])
            ax.add_patch(Rectangle((x0, yk - 0.128), lt, 0.036,
                                   facecolor=CH_COL[ch], edgecolor="none"))
            ax.text(x0 + lt + 0.013, yk - 0.110, fmt(r["texts"]), fontsize=3.6,
                    va="center", ha="left", color=DARK)
            # thin bar = preference acts
            if r["judgment_type"] == "LLM-derived label":
                ax.plot([x0 + 0.004], [yk - 0.176], marker="D", ms=1.5,
                        mfc="white", mec=CH_COL[ch], mew=.45)
                ax.text(x0 + 0.022, yk - 0.176, "LLM-labelled", fontsize=3.6,
                        va="center", ha="left", color=MIDGREY, style="italic")
            else:
                la = barlen(r["judgments"])
                ax.add_patch(Rectangle((x0, yk - 0.187), la, 0.021,
                                       facecolor=CH_TINT[ch], edgecolor="none"))
                ax.text(x0 + la + 0.013, yk - 0.176, fmt(r["judgments"]),
                        fontsize=3.6, va="center", ha="left", color=MIDGREY)
            yk -= U
    ytop = ybot
ax.plot([0.03, RIGHT], [ytop + 0.022] * 2, color=GREY, lw=.45, zorder=1)

# ---------------------------------------------------------------- foot legend
fy = 0.105
lx = 0.03
ax.add_patch(Rectangle((lx, fy + 0.006), 0.075, 0.030, facecolor=DARK,
                       edgecolor="none"))
ax.text(lx + 0.088, fy + 0.021, "texts", fontsize=3.9, va="center", color=DARK)
ax.add_patch(Rectangle((lx + 0.255, fy + 0.011), 0.075, 0.019,
                       facecolor=GREY, edgecolor="none"))
ax.text(lx + 0.343, fy + 0.021, "preference acts", fontsize=3.9, va="center",
        color=DARK)
# the shared log ruler
rx = lx + 0.90
ax.plot([rx, rx + BAR_L], [fy + 0.021] * 2, color=DARK, lw=.45)
for g in range(2, 9, 2):
    gx = rx + (g - LO) / (HI - LO) * BAR_L
    ax.plot([gx, gx], [fy + 0.021, fy + 0.046], color=DARK, lw=.45)
    ax.text(gx, fy + 0.052, f"$10^{{{g}}}$", fontsize=3.5, ha="center",
            va="bottom", color=DARK)
ax.text(rx + BAR_L + 0.055, fy + 0.021, "shared log scale (bar length)",
        fontsize=3.9, va="center", color=DARK)
ax.text(RIGHT, fy + 0.021,
        "* label from an LLM judge; no human act counted.   "
        "† New Yorker caption contest.",
        fontsize=3.9, va="center", ha="right", color=GREY)
ax.text(0.03, 0.038, "Preference acts are reviews, decisions, votes, follows, "
        "citations, likes and retweets; tweet and Reddit rows are lower bounds.",
        fontsize=3.7, va="center", color=GREY)

out = os.path.join(HERE, "datagrid_alt1.pdf")
fig.savefig(out)
fig.savefig(out.replace(".pdf", ".png"), dpi=200)
print("wrote", out)
