"""Row helpers for the per-task review figures of 2026-11-23 (fig_all_tasks_overview, fig_human_baseline,
fig_pick_symmetry_and_percentiles, fig_other_outcomes). Used only by those scripts; _common.py is left as it is.

Task names: the dictionaries of methods/taste_decomposition/rung2/pools_ext/summarize_ext.py (NAME, LEG), with
abbreviations spelled out ("N&C" = notice and comment, "subs" = subreddits, "PR" = pull request).
Fields: the key of each task in the result files ("domain"); the first three pools take theirs from summarize_ext.LEG.
"""
import numpy as np
from _common import FIELDS, FIELD_ORDER, FIELD_NAME, INK, MID, RULE

NAME = {"peer_verdict": "ICLR accept/reject", "press_verdict": "Editorial pickup (press releases)", "hashtagwars_verdict": "#HashtagWars staff picks",
        "aops_curation": "AoPS editorial approach", "nc_responded": "Notice and comment: received a response", "nc_outcome": "Notice and comment: rule change made",
        "nc_agree": "Notice and comment: agency agreed", "peer_curation": "Spotlight/oral pick", "peer_revealed": "Citation percentile",
        "so_accepted": "Stack Overflow accepted answer", "so_votes": "Stack Overflow answer votes", "so_bounty": "Stack Overflow bounty award",
        "mathse_accepted_verdict": "Math.SE accepted answer", "bbc_mostread": "BBC most-read", "journalism_tweets": "Tweet engagement",
        "homepage_curation_storygrouped": "Homepage placement", "cw_wigleaf_curation": "Wigleaf Top 50", "kindle_scout": "Kindle Scout publisher accept",
        "rr_community": "RoyalRoad follower count", "chandra_cw_v2": "Macro-norm removals (4 long-form subreddits)", "jokes_removal_v2": "r/Jokes moderator removal",
        "chandra_humor_v2": "Macro-norm removals (5 humor subreddits)", "si_v2": "Style Invitational tiers",
        "nc_cosign": "Notice and comment: comment co-signing", "mathse_bounty": "Math.SE bounty award", "peer_bestpaper": "Best-paper award",
        "code_v3": "GitHub pull request merged", "law_se": "Law.SE accepted answer", "reedsy_contest": "Reedsy contest shortlist",
        "compet_editorial": "Competition editorial approach", "wp_award": "WritingPrompts awards", "patent_outcome": "Patent granted",
        # the first three pools (pool_plane_genonly.json) and the human-only tasks of the route-2 item sets
        "CW402": "Story upvotes (WritingPrompts)", "jokes": "Joke upvotes (r/Jokes)", "mathse": "Math.SE answer votes",
        "cw_community": "Story upvotes (WritingPrompts)", "jokes_community": "Joke upvotes (r/Jokes)", "mathse_vote_score": "Math.SE answer votes"}
FIRST3 = {"CW402": "Fiction", "jokes": "Humor", "mathse": "Math"}            # summarize_ext.LEG
RETIRED = ("caption", "newyorker", "new_yorker")                              # New Yorker caption tasks are retired: never plotted


def keep(key):
    """False for a retired task (New Yorker captions)."""
    return not any(s in key.lower() for s in RETIRED)


def layout(rows, field_of, sort_key=None, gap=.9):
    """rows: task keys; field_of: key -> field key of the result files. Returns (keys in plot order, y of each, groups)
    where groups = [(field key, first y, last y)] in FIELDS order; rows within a field are sorted by sort_key (ascending)."""
    order, ys, groups, y = [], [], [], 0.
    for f in FIELD_ORDER:
        ks = [k for k in rows if field_of(k) == f]
        if not ks:
            continue
        if sort_key is not None:
            ks = sorted(ks, key=sort_key)
        y0 = y
        for k in ks:
            order.append(k); ys.append(y); y += 1
        groups.append((f, y0, y - 1)); y += gap
    assert len(order) == len(rows), sorted(set(rows) - set(order))
    return order, np.array(ys), groups


def shade(ax, groups):
    """very light band behind every other field (the bands() of _common, on first and last row of each field)"""
    for i, (_, a, b) in enumerate(groups):
        if i % 2 == 0:
            ax.axhspan(a - .5, b + .5, color="#f4f4f4", lw=0, zorder=0)


def field_labels(ax, groups, x=-.02, ha="right", fs=6.5):
    """field names beside the rows (x in axes coordinates) with a thin bracket"""
    tr = ax.get_yaxis_transform()
    for f, a, b in groups:
        ax.text(x, (a + b) / 2, FIELD_NAME[f], transform=tr, ha=ha, va="center", fontsize=fs, color=INK, rotation=0, clip_on=False)
        bx = x + (.012 if ha == "right" else -.012)
        ax.plot([bx, bx], [a - .35, b + .35], transform=tr, color=INK, lw=.5, clip_on=False)
