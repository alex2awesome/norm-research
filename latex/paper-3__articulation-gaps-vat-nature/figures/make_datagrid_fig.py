#!/usr/bin/env python3
"""Dataset landscape grid (Table 1), compact version (2026-09-23).

Every dataset shows the same two facts -- labeled texts (big) and recorded
preference acts (small) -- in a domain x preference-channel grid.  Changes from
the previous uniform version (kept as make_datagrid_fig_v_uniform_20260923.py.bak,
output datagrid_fig_pre20260923b.pdf):
  * no per-domain totals under the column heads;
  * Fiction and Humor cells are condensed: gatekeeper "removals" (WP + long-form
    subs; r/Jokes + humor subs) and "book deals" (RoyalRoad + Kindle Scout);
    curation "magazine picks" (Reedsy, RR magazine, Wigleaf; Style Invitational,
    McSweeney's) and "awards" (Reddit awards; #HashtagWars);
  * the two New Yorker caption rows are excluded (retired from the paper).

Data: creativepreferences_inventory_counts.csv (44 rows, one per appendix-inventory
dataset; texts = inventory n, acts = human preference acts counted from the raw
files on 2026-09-23; 'LLM-derived label' rows have 0 acts and are marked with a
star).
"""
import csv
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
ACC = "#46237a"
DARK = "#333d4d"
GREEN = "#369661"

FIELDS = ["Coding", "Math", "Law & policy", "Academia", "Journalism", "Fiction", "Humor"]
TTYPES = ["software patches;\nforum answers", "proofs; forum answers",
          "patent applications;\npublic comments; law forum", "scientific abstracts",
          "news & press releases", "short stories", "jokes & sketches"]
CHANNELS = ["gatekeeper verdict", "expert curation", "community/crowd"]
ROWS = ["gatekeeper\nverdict", "expert\ncuration", "community\n/ crowd"]
DEFS = ["a decision-maker\naccepts or rejects\nthe text",
        "editors or judges\nselect the best\ntexts from a pool",
        "readers vote,\nfollow or engage;\nsignals are aggregated"]

# retired from the paper entirely (never in a main-text table)
DROP = {"Caption-contest finalists (New Yorker)", "Crowd-loved captions (New Yorker)"}

# condensed entries: (display name, constituent-list line, constituent dataset names)
MERGE = {
    ("Fiction", "gatekeeper verdict"): [
        ("removals", "WP · long-form subs",
         ["WritingPrompts mod-removals", "Macro-norm removals (long-form subs)"]),
        ("book deals", "RoyalRoad · Kindle Scout",
         ["Book deals (RoyalRoad market pickup)", "Kindle Scout publisher acceptance"]),
    ],
    ("Humor", "gatekeeper verdict"): [
        ("removals", "r/Jokes · humor subs",
         ["r/Jokes mod-removals", "Macro-norm removals (humor subs)"]),
    ],
    ("Fiction", "expert curation"): [
        ("magazine picks", "Reedsy · RR · Wigleaf",
         ["Reedsy winner/shortlist", "RoyalRoad Community Magazine", "Curated-venue pick (Wigleaf Top 50)"]),
        ("awards", "Reddit best-of", ["Reddit awards / best-of (WP)"]),
    ],
    ("Humor", "expert curation"): [
        ("magazine picks", "Style Invitational · McSweeney's",
         ["Style Invitational tiers", "McSweeney's archive"]),
        ("awards", "#HashtagWars", ["#HashtagWars staff picks"]),
    ],
}

# short display names for the remaining inventory rows
SHORT = {
    "GitHub PR merged": "GitHub PR\nmerged",
    "Stack Overflow accepted answer": "SO accepted\nanswer",
    "mathlib PR merged": "mathlib PR\nmerged",
    "Math.SE accepted answer": "Math.SE\naccepted",
    "Patent application granted": "patent\ngranted",
    "Comment received a response": "N&C:\nresponse",
    "ICLR accept/reject": "ICLR\naccept",
    "Editorial pickup (press releases)": "press\npickup",
    "SNL cut-for-time": "SNL\ncut-for-time",
    "Competition editorial-approach match": "competition\neditorial*",
    "Stack Overflow bounty award": "SO bounty",
    "Release-highlight picks": "release\nhighlights",
    "AoPS editorial approach": "AoPS\napproach*",
    "Math.SE bounty award": "Math.SE\nbounty",
    "Comment: change made": "N&C:\nchange made",
    "Best-paper awards": "best-paper\nawards",
    "Spotlight/oral pick": "spotlight/\noral",
    "Homepage placement": "homepage\nplacement",
    "Stack Overflow answer votes": "SO answer\nvotes",
    "PR linked-issue reactions": "PR issue\nreactions",
    "Math.SE answer votes": "Math.SE\nvotes",
    "Comment co-signing": "N&C:\nco-signing",
    "Law SE answer votes": "Law SE\nvotes",
    "Citation percentile": "citations",
    "Tweet engagement": "tweet\nengagement",
    "BBC most-read": "BBC\nmost-read",
    "Story upvotes (WritingPrompts)": "WP story\nupvotes",
    "RoyalRoad follower counts": "RR\nfollowers",
    "Joke upvotes (r/Jokes)": "joke\nupvotes",
}


def fmt(n):
    if n >= 1e6:
        return f"{n/1e6:.1f}M" if n < 1e7 else f"{n/1e6:.0f}M"
    if n >= 1e3:
        return f"{n/1e3:.1f}k" if n < 1e4 else f"{n/1e3:.0f}k"
    return f"{n:,}"


rows = [r for r in csv.DictReader(open(os.path.join(HERE, "creativepreferences_inventory_counts.csv")))
        if r["dataset"] not in DROP]
byname = {r["dataset"]: r for r in rows}

# build display entries: {"name", "sub", "texts", "acts", "llm"}
grid = {(f, c): [] for f in FIELDS for c in CHANNELS}
merged = set()
for key, specs in MERGE.items():
    for name, sub, members in specs:
        rs = [byname[m] for m in members]
        merged.update(members)
        grid[key].append({"name": name, "sub": sub,
                          "texts": sum(int(r["texts"]) for r in rs),
                          "acts": sum(int(r["judgments"]) for r in rs), "llm": False})
for r in rows:
    if r["dataset"] in merged:
        continue
    grid[(r["domain"], r["channel"])].append({
        "name": SHORT.get(r["dataset"], r["dataset"]), "sub": None,
        "texts": int(r["texts"]), "acts": int(r["judgments"]),
        "llm": r["judgment_type"] == "LLM-derived label"})

plt.rcParams.update({"font.size": 10, "axes.linewidth": .6,
                     "font.family": "serif", "mathtext.fontset": "dejavuserif"})

ENTRY_H = .74
LINE_H = .17


def entry_h(e):
    extra = e["name"].count("\n") + (1 if e["sub"] else 0)
    return ENTRY_H + extra * LINE_H


ROW_HS = [max(sum(entry_h(e) for e in grid[(f, c)]) for f in FIELDS) + .3 for c in CHANNELS]
TOP = sum(ROW_HS)

fig, ax = plt.subplots(figsize=(14.4, 1.1 * TOP + 1.4))

# column heads: domain, text type
for ci, (f, tt) in enumerate(zip(FIELDS, TTYPES)):
    ax.text(ci, TOP + .42, f, ha="center", fontsize=12.5, fontweight="bold", color="#222222")
    ax.text(ci, TOP + .18, tt, ha="center", fontsize=6.4, color="black", linespacing=.95)

# row labels with definition boxes
ytop = TOP
for ri, lab in enumerate(ROWS):
    yc = ytop - ROW_HS[ri] / 2
    ax.text(-1.05, yc + .42, lab, ha="center", va="center", fontsize=15.5, color="black", linespacing=.9)
    bx, by, bw, bh = -1.68, yc - .68, 1.26, .64
    ax.add_patch(FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0.015,rounding_size=0.07",
                                facecolor="#e9f3ec", edgecolor=GREEN, linewidth=.8, zorder=1))
    ax.text(bx + bw / 2, by + bh / 2, DEFS[ri], ha="center", va="center", fontsize=7.4,
            color="#1f5c3a", linespacing=1.15, zorder=2)
    ax.axhline(ytop, color="#e2e2e2", lw=.5, zorder=0, xmin=.035)
    ytop -= ROW_HS[ri]


def draw_entry(x, y, e):
    nl = e["name"].count("\n")
    ax.text(x, y, e["name"], ha="center", va="top", fontsize=10.2, color="black",
            fontweight="bold", linespacing=.95)
    yy = y - .27 - nl * LINE_H
    if e["sub"]:
        ax.text(x, yy + .03, e["sub"], ha="center", va="top", fontsize=6.4, color=DARK,
                style="italic")
        yy -= LINE_H
    ax.text(x, yy, f"{e['texts']:,}", ha="center", va="top", fontsize=14.2,
            fontweight="bold", color=ACC)
    acts = "LLM-labelled" if e["llm"] else f"{fmt(e['acts'])} preference acts"
    ax.text(x, yy - .29, acts, ha="center", va="top", fontsize=6.2, color=DARK)


ytop = TOP
for ri, ch in enumerate(CHANNELS):
    for ci, f in enumerate(FIELDS):
        cell = sorted(grid[(f, ch)], key=lambda e: -e["texts"])
        if not cell:
            ax.text(ci, ytop - ROW_HS[ri] / 2, "—", ha="center", va="center",
                    fontsize=17, color="black")
            continue
        block_h = sum(entry_h(e) for e in cell)
        yk = ytop - (ROW_HS[ri] - block_h) / 2 - .04
        for e in cell:
            draw_entry(ci, yk, e)
            yk -= entry_h(e)
    ytop -= ROW_HS[ri]

ax.text(-1.7, -.42, "* label assigned by an LLM judge against a human editorial; no human act counted.  "
        "acts = recorded preference acts (reviews, decisions, votes, follows, citations, likes); "
        "tweet and Reddit rows are lower bounds.",
        ha="left", va="top", fontsize=6.4, color=DARK)

ax.set_xlim(-1.8, 6.6)
ax.set_ylim(-.75, TOP + .7)
ax.axis("off")
fig.tight_layout(pad=.3)
out = os.path.join(HERE, "datagrid_fig.pdf")
fig.savefig(out, bbox_inches="tight")
fig.savefig(out.replace(".pdf", ".png"), dpi=170, bbox_inches="tight")
tx = sum(int(r["texts"]) for r in rows)
ac = sum(int(r["judgments"]) for r in rows)
print("wrote", out, f"| shown: {len(rows)} datasets, {tx:,} texts, {ac:,} acts")
