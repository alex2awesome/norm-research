#!/usr/bin/env python3
"""Alternative 3 to Table 1: compact ranked strip (one-dimensional treemap).

One row per domain.  Inside a row the datasets are ranked left-to-right by
labeled texts, each drawn as a tile whose WIDTH encodes texts and whose FILL
encodes the preference channel; the count of recorded preference acts is printed
inside the tile ("1.3M acts").  A row is therefore as long as its domain is
large, and the whole strip is one continuous, comparable scale.

COMPROMISE (deliberate, and stated in the legend): tile width is proportional to
log10(texts), not to texts.  A linear treemap of a 72 ... 579,084 range gives 38
of the 44 datasets a tile under a point wide.  Tiles too narrow to hold their own
name get a leader label above the row instead.

Reads figures/creativepreferences_inventory_counts.csv; writes datagrid_alt3.pdf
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
from matplotlib.patches import Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))

ACC, GREY, DARK, MIDGREY = "#46237a", "#9aa3b2", "#333d4d", "#7b8493"
# Same three hues as alt1/alt2.  Tiles carry white text, so they use the deep
# step of each hue (white-on-fill contrast 6.3 / 5.3 / 5.4 : 1).
CH_DEEP = {"gatekeeper verdict": "#6f4bb0",
           "expert curation": "#9a5e15",
           "community/crowd": "#00776d"}

FIELDS = ["Coding", "Math", "Law & policy", "Academia", "Journalism",
          "Fiction", "Humor"]
CHANNELS = ["gatekeeper verdict", "expert curation", "community/crowd"]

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
byfield = {f: sorted([r for r in rows if r["domain"] == f],
                     key=lambda r: -r["texts"]) for f in FIELDS}

# ---------------------------------------------------------------- geometry
W, H = 5.5, 3.2
LEFT, RIGHT = 0.63, 5.47
STRIPW = RIGHT - LEFT
ROWS_TOP, ROWS_BOT = H - 0.235, 0.155
PITCH = (ROWS_TOP - ROWS_BOT) / len(FIELDS)
TILE_H = 0.245
GAP = 0.012
LO = 1.30                                    # log10 floor of the width scale


def units(r):
    return max(0.25, math.log10(r["texts"]) - LO)


K = min((STRIPW - (len(byfield[f]) - 1) * GAP) / sum(units(r)
        for r in byfield[f]) for f in FIELDS)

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
    words, lines, cur = s.split(), [], ""
    for w_ in words:
        trial = (cur + " " + w_).strip()
        if cur and tw(trial, size) > maxw:
            lines.append(cur)
            cur = w_
        else:
            cur = trial
    lines.append(cur)
    ok = len(lines) <= maxlines and max(tw(l_, size) for l_ in lines) <= maxw
    return lines[:maxlines], ok


# ---------------------------------------------------------------- top legend
tot_tx = sum(r["texts"] for r in rows)
tot_ac = sum(r["judgments"] for r in rows)
lx = 0.03
ax.text(lx, H - 0.055, f"{len(rows)} datasets · {fmt(tot_tx)} texts · "
        f"{fmt(tot_ac)} acts", fontsize=4.4, va="center",
        color=ACC, fontweight="bold")
lx = 1.45
for ch in CHANNELS:
    ax.add_patch(Rectangle((lx, H - 0.075), 0.07, 0.042,
                           facecolor=CH_DEEP[ch], edgecolor="none"))
    ax.text(lx + 0.082, H - 0.055, ch, fontsize=4.0, va="center",
            color=CH_DEEP[ch])
    lx += 0.10 + tw(ch, 4.0) + 0.14
ax.text(lx, H - 0.055, "tile width ∝ log₁₀ texts", fontsize=4.0, va="center",
        color=DARK)
ax.text(0.03, H - 0.155,
        "Rows are ranked left to right by labeled texts; a linear width scale "
        "would leave 38 of the 44 datasets under a point wide.   "
        "* label from an LLM judge; no human act counted.   "
        "† New Yorker caption contest.", fontsize=3.7, va="center",
        color=MIDGREY)

# ---------------------------------------------------------------- rows
for fi, f in enumerate(FIELDS):
    ytop = ROWS_TOP - fi * PITCH
    ybot = ytop - TILE_H
    tx = sum(r["texts"] for r in byfield[f])
    ac = sum(r["judgments"] for r in byfield[f])
    ax.text(LEFT - 0.055, ytop - 0.055, f, fontsize=4.8, ha="right", va="top",
            color=DARK, fontweight="bold")
    ax.text(LEFT - 0.055, ytop - 0.125, f"{fmt(tx)} texts\n{fmt(ac)} acts",
            fontsize=3.7, ha="right", va="top", color=ACC, linespacing=1.25)

    x = LEFT
    lead_level = 0
    for r in byfield[f]:
        w = K * units(r)
        ch = r["channel"]
        ax.add_patch(Rectangle((x, ybot), w, TILE_H, facecolor=CH_DEEP[ch],
                               edgecolor="white", lw=.5))
        name = SHORT.get(r["dataset"], r["dataset"])
        llm = r["judgment_type"] == "LLM-derived label"
        acts = "LLM-labelled" if llm else f"{fmt(r['judgments'])} acts"
        wide = f"{fmt(r['texts'])} texts · {acts}"
        tight = f"{fmt(r['texts'])} · " + ("LLM" if llm
                                           else fmt(r["judgments"]))
        inner = w - 0.026
        lines, ok = wrap(name, 3.4, inner, maxlines=2)
        if ok:
            num, nfs = (wide, 3.1) if tw(wide, 3.1) <= inner else (tight, 3.0)
            if tw(num, nfs) > inner:
                num, nfs = tight, 2.9
            blk = 0.050 * len(lines) + 0.046
            ty = (ytop + ybot) / 2 + blk / 2
            ax.text(x + w / 2, ty, "\n".join(lines), fontsize=3.4, ha="center",
                    va="top", color="white", linespacing=1.12)
            ax.text(x + w / 2, ty - 0.050 * len(lines) - 0.008, num,
                    fontsize=nfs, ha="center", va="top", color="#ffffff",
                    alpha=.88)
        else:                                  # too narrow: leader label above
            ly = ytop + 0.030 + lead_level * 0.056
            cx = x + w / 2
            lab = f"{name}  {tight}"
            lw_ = tw(lab, 3.2)
            ha, lxx = "center", cx
            if cx + lw_ / 2 > RIGHT:           # keep the label on the page
                ha, lxx = "right", RIGHT
            elif cx - lw_ / 2 < LEFT:
                ha, lxx = "left", LEFT
            ax.plot([cx, cx], [ytop + 0.004, ly - 0.004], color=MIDGREY, lw=.4)
            if ha == "right":
                ax.plot([lxx - lw_ / 2, cx], [ly - 0.004] * 2, color=MIDGREY,
                        lw=.4)
            ax.text(lxx, ly, lab, fontsize=3.2, ha=ha, va="bottom",
                    color=MIDGREY)
            lead_level = 1 - lead_level
        x += w + GAP

ax.text(0.03, 0.062, "Preference acts are reviews, decisions, votes, follows, "
        "citations, likes and retweets; tweet and Reddit rows are lower bounds.",
        fontsize=3.7, va="center", color=MIDGREY)

out = os.path.join(HERE, "datagrid_alt3.pdf")
fig.savefig(out)
fig.savefig(out.replace(".pdf", ".png"), dpi=200)
print("wrote", out)
