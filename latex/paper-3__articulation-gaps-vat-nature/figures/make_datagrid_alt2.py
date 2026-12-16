#!/usr/bin/env python3
"""Alternative 2 to Table 1: bubble map of the CreativePreferences inventory.

One circle per dataset, placed in the band for its preference channel (y) and
the column for its domain (x).  Two encodings, both shown in the legend:

  * circle AREA  -- labeled texts, on a log scale (see the compromise note);
  * fill DARKNESS -- recorded preference acts, on a log scale.

Each circle is labeled with its short name and the two numbers ("45k / 180k" =
texts / acts), so the exact figures are on the page as well as encoded.

COMPROMISE (deliberate, and stated in the legend): area is proportional to
log10(texts), not to texts.  The inventory spans 72 to 579,084 texts; a linear
area encoding would make the largest circle 8,000x the area of the smallest, so
either SNL cut-for-time disappears or patents swallows its column.  The size
legend prints real values against real circles so the non-linearity is visible.

Reads figures/creativepreferences_inventory_counts.csv; writes datagrid_alt2.pdf
(exactly \\textwidth x 3.2in) and a 200 dpi PNG preview.  Read-only elsewhere.
Conventions kept from make_datagrid_fig.py: * = label from an LLM judge (no human
preference act recorded), dagger = New Yorker caption contest.
"""
import csv
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

HERE = os.path.dirname(os.path.abspath(__file__))

ACC, GREY, DARK, MIDGREY = "#46237a", "#9aa3b2", "#333d4d", "#7b8493"
CH_COL = {"gatekeeper verdict": "#6f4bb0",
          "expert curation": "#b8701a",
          "community/crowd": "#00998c"}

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
W, H = 5.5, 3.2
LEFT, RIGHT = 0.63, 5.47
BAND_TOP, BAND_BOT = H - 0.215, 0.60
COLW = (RIGHT - LEFT) / len(FIELDS)

T_LO = 1.70                                  # log10 floor of the area scale
T_HI = math.log10(max(r["texts"] for r in rows))
R_MAX, R_MIN = 0.082, 0.016
A_LO, A_HI = 3.0, math.log10(max(r["judgments"] for r in rows))

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "dejavuserif"})
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")
REND = fig.canvas.get_renderer()


def tw(s, size, **kw):
    t = ax.text(0, -9, s, fontsize=size, **kw)
    w = t.get_window_extent(renderer=REND).width / fig.dpi
    t.remove()
    return w


def wrap(s, size, maxw, maxlines=2):
    """Greedy word wrap to <= maxlines; returns (lines, size actually used)."""
    for fs in [size, size - .2, size - .4, size - .6]:
        words, lines, cur = s.split(), [], ""
        for w_ in words:
            trial = (cur + " " + w_).strip()
            if cur and tw(trial, fs) > maxw:
                lines.append(cur)
                cur = w_
            else:
                cur = trial
        lines.append(cur)
        if len(lines) <= maxlines and max(tw(l_, fs) for l_ in lines) <= maxw:
            return lines, fs
    return lines[:maxlines], size - .6


def radius(texts):
    v = max(0.0, math.log10(texts) - T_LO)
    return max(R_MIN, math.sqrt(v / (T_HI - T_LO)) * R_MAX)


def fill(acts, hue):
    """Blend white -> channel hue by log10(acts); pale = few acts."""
    if acts <= 0:
        return "#ffffff"
    t = min(1.0, max(0.0, (math.log10(acts) - A_LO) / (A_HI - A_LO)))
    c = tuple(int(hue[i:i + 2], 16) / 255 for i in (1, 3, 5))
    m = 0.16 + 0.84 * t
    return tuple(1 - m * (1 - x) for x in c)


# ---------------------------------------------------------------- headers
tot_tx = sum(r["texts"] for r in rows)
tot_ac = sum(r["judgments"] for r in rows)
ax.text(0.03, H - 0.04, f"{len(rows)} datasets", fontsize=4.6, va="top",
        color=DARK, fontweight="bold")
ax.text(0.03, H - 0.115, f"{fmt(tot_tx)} texts · {fmt(tot_ac)} acts",
        fontsize=4.1, va="top", color=ACC)

for ci, f in enumerate(FIELDS):
    xc = LEFT + (ci + .5) * COLW
    tx = sum(r["texts"] for r in rows if r["domain"] == f)
    ac = sum(r["judgments"] for r in rows if r["domain"] == f)
    ax.text(xc, H - 0.04, f, fontsize=5.3, ha="center", va="top",
            color="#1c1c1c", fontweight="bold")
    ax.text(xc, H - 0.120, f"{fmt(tx)} · {fmt(ac)}", fontsize=3.8, ha="center",
            va="top", color=ACC)
    if ci:
        ax.plot([LEFT + ci * COLW] * 2, [BAND_BOT, BAND_TOP + 0.02],
                color="#ececf0", lw=.4, zorder=0)

# ---------------------------------------------------------------- bands
# A band is as tall as its fullest cell needs: verdict and curation pack their
# 4-dataset cells into 2 sub-rows, community/crowd never holds more than 2.
CAP = [2 if max(len(grid[(f, c)]) for f in FIELDS) > 2 else 1 for c in CHANNELS]
UNIT = (BAND_TOP - BAND_BOT) / sum(CAP)
BANDS = [c * UNIT for c in CAP]

for ri, ch in enumerate(CHANNELS):
    top = BAND_TOP - sum(BANDS[:ri])
    ax.plot([0.03, RIGHT], [top + 0.02] * 2, color=GREY, lw=.45, zorder=1)
    tx = sum(r["texts"] for r in rows if r["channel"] == ch)
    ac = sum(r["judgments"] for r in rows if r["channel"] == ch)
    ax.text(LEFT - 0.05, top - 0.04, ROWLAB[ri], fontsize=5.0, ha="right",
            va="top", color=CH_COL[ch], fontweight="bold", linespacing=1.15)
    ax.text(LEFT - 0.05, top - 0.215, f"{fmt(tx)} texts\n{fmt(ac)} acts",
            fontsize=3.9, ha="right", va="top", color=ACC, linespacing=1.2)

    for ci, f in enumerate(FIELDS):
        cell = sorted(grid[(f, ch)], key=lambda r: -r["texts"])
        n = len(cell)
        if not n:
            continue
        ncol = 1 if n == 1 else 2
        nrow = 1 if n <= 2 else 2
        sw = COLW / ncol
        # sub-rows share a baseline across the whole band, so circle sizes in
        # different domains can be compared along a straight line
        y0 = top
        for k, r in enumerate(cell):
            rr, cc = divmod(k, ncol)
            if n == 3 and k == 2:            # lone third circle: centre it
                cx = LEFT + ci * COLW + COLW / 2
            else:
                cx = LEFT + ci * COLW + (cc + .5) * sw
            stop = y0 - rr * UNIT
            rad = radius(r["texts"])
            cy = stop - 0.055 - rad
            llm = r["judgment_type"] == "LLM-derived label"
            ax.add_patch(Circle((cx, cy), rad, facecolor=fill(r["judgments"],
                                CH_COL[ch]), edgecolor=CH_COL[ch], lw=.5,
                                linestyle=(0, (1.2, .9)) if llm else "solid",
                                zorder=3))
            name = SHORT.get(r["dataset"], r["dataset"])
            lines, fs = wrap(name, 3.3, sw - 0.025, maxlines=2)
            ly = stop - 0.055 - 2 * R_MAX - 0.024
            ax.text(cx, ly, "\n".join(lines), fontsize=fs, ha="center",
                    va="top", color=DARK, linespacing=1.1)
            ly -= 0.052 * 2 + 0.008      # numbers share one baseline per row
            num = f"{fmt(r['texts'])} / " + ("LLM" if llm
                                             else fmt(r["judgments"]))
            ax.text(cx, ly, num, fontsize=3.3, ha="center", va="top",
                    color=MIDGREY)
ax.plot([0.03, RIGHT], [BAND_BOT + 0.02] * 2, color=GREY, lw=.45, zorder=1)

# ---------------------------------------------------------------- legend
LY = 0.40                                     # legend baseline (circle centres)
ax.text(0.03, LY + 0.155, "circle area  ∝  log₁₀ texts", fontsize=4.0,
        va="center", color=DARK)
for i, v in enumerate([1000, 30000, 500000]):
    cx = 0.10 + i * 0.30
    ax.add_patch(Circle((cx, LY), radius(v), facecolor="white",
                        edgecolor=MIDGREY, lw=.5))
    ax.text(cx, LY - 0.115, fmt(v), fontsize=3.5, ha="center", va="center",
            color=MIDGREY)

ax.text(1.12, LY + 0.155, "fill darkness  ∝  log₁₀ preference acts",
        fontsize=4.0, va="center", color=DARK)
for i, v in enumerate([1e4, 1e6, 1e8]):
    cx = 1.20 + i * 0.30
    ax.add_patch(Circle((cx, LY), 0.055, facecolor=fill(v, "#5a6472"),
                        edgecolor=MIDGREY, lw=.5))
    ax.text(cx, LY - 0.115, fmt(int(v)), fontsize=3.5, ha="center",
            va="center", color=MIDGREY)

ax.text(2.28, LY + 0.155, "preference channel (hue)", fontsize=4.0,
        va="center", color=DARK)
for i, ch in enumerate(CHANNELS):
    cy = LY + 0.075 - i * 0.075
    ax.add_patch(Circle((2.35, cy), 0.026, facecolor=fill(1e6, CH_COL[ch]),
                        edgecolor=CH_COL[ch], lw=.5))
    ax.text(2.40, cy, ch, fontsize=3.9, va="center", color=CH_COL[ch])

ax.add_patch(Circle((3.30, LY + 0.075), 0.026, facecolor="white",
                    edgecolor=DARK, lw=.5, linestyle=(0, (1.2, .9))))
ax.text(3.35, LY + 0.075, "* label from an LLM judge (no human act counted)",
        fontsize=3.9, va="center", color=DARK)
ax.text(3.30, LY, "†  New Yorker caption contest", fontsize=3.9, va="center",
        color=DARK)
ax.text(3.30, LY - 0.075, "labels read  texts / preference acts", fontsize=3.9,
        va="center", color=MIDGREY)
ax.text(0.03, 0.055, "Preference acts are reviews, decisions, votes, follows, "
        "citations, likes and retweets; tweet and Reddit rows are lower bounds.",
        fontsize=3.7, va="center", color=MIDGREY)

out = os.path.join(HERE, "datagrid_alt2.pdf")
fig.savefig(out)
fig.savefig(out.replace(".pdf", ".png"), dpi=200)
print("wrote", out)
