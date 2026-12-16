#!/usr/bin/env python3
"""Master table of Paper 3 (tab:master-results), typed from
latex/paper-3__articulation-gaps-vat-nature/main.tex as it stood on 2026-12-13 (lines 842-881), plus the scored
population of each row from results/audit_table_b3000.csv. Imported by the other gap_*_20261213.py scripts.

The table has 31 scored rows in 7 fields (a 32nd, patents, is withdrawn). 28 rows carry a full model and a gap; the
three rows without one are RoyalRoad market pickup and SNL cut-for-time (both at chance, footnote 0) and RoyalRoad
Magazine pick (no full model). The 28 are the units of every analysis here.

Two gap conventions exist in the repo's own scripts; both are computed:
  nested  full = max(T, VAT), articulated = max(V, VA, +mined)   (artic_verif_predict_20261208.py, "as Figure 1";
          the table's caption: "the full model used for every gap and share is max(T, VAT)"; app:master-results:
          "the gap between the best instrument and the best fully-articulated instrument")
  plain   full = VAT if it exists else T, articulated = VA          (human_plane_vs_fig1_gap_20261122.py)
"""
import csv
from pathlib import Path

TD = Path(__file__).resolve().parent.parent
FIELDS = ["Coding", "Math", "Law & policy", "Academia", "Journalism", "Creative writing", "Humor"]   # order of the master table
# key, field, task label (audit-table spelling), channel, V, VA, +mined, T, VAT
ROWS = [
    ("code_v3", "Coding", "GitHub PR merged", "verdict", .550, .631, .638, None, .692),
    ("so_accepted", "Coding", "Stack Overflow accepted answer", "verdict", .639, .733, None, .743, .764),
    ("compet_editorial", "Coding", "Competition editorial-approach", "curated", .743, .734, None, .724, .737),
    ("so_bounty", "Coding", "Stack Overflow bounty award", "curated", .739, .787, None, .804, .811),
    ("so_votes", "Coding", "Stack Overflow answer votes", "community", .638, .710, None, .723, .728),
    ("mathse_accepted_verdict", "Math", "Math.SE accepted answer", "verdict", .591, .632, .618, .644, .630),
    ("aops_curation", "Math", "AoPS editorial approach", "curated", .708, .771, .772, .781, .785),
    ("mathse_bounty", "Math", "Math.SE bounty award", "curated", .691, .714, None, .733, .738),
    ("mathse_vote_score", "Math", "Math.SE answer votes", "community", .575, .611, .640, .654, .688),
    ("nc_responded", "Law & policy", "N\\&C: received response", "verdict", .711, .775, .791, .817, .832),
    ("nc_outcome", "Law & policy", "N\\&C: rule change made", "curated", .591, .612, .616, .624, .636),
    ("peer_verdict", "Academia", "ICLR accept/reject", "verdict", None, .654, .668, .777, .747),
    ("peer_curation", "Academia", "Spotlight/oral pick", "curated", .531, .529, .589, .594, .639),
    ("peer_revealed", "Academia", "Citation percentile", "community", .695, .655, .724, .884, .888),
    ("press_verdict", "Journalism", "Editorial pickup (press releases)", "verdict", .653, .658, .749, .774, .750),
    ("homepage_curation_storygrouped", "Journalism", "Homepage placement", "curated", .643, .729, None, .740, .740),
    ("bbc_mostread", "Journalism", "BBC most-read", "community", .672, .737, .778, .823, .817),
    ("journalism_tweets", "Journalism", "Tweet engagement", "community", .542, .600, None, .643, .646),
    ("kindle_scout", "Creative writing", "Kindle Scout publisher accept", "verdict", .612, .744, None, .744, .792),
    ("cw_wigleaf_curation", "Creative writing", "Wigleaf Top 50", "curated", .573, .605, None, .559, .593),
    ("cw_community", "Creative writing", "Story upvotes (WritingPrompts)", "community", .609, .650, .665, .792, .790),
    ("rr_community", "Creative writing", "RoyalRoad follower count", "community", .610, .632, None, .699, .698),
    ("chandra_cw_v2", "Creative writing", "Macro-norm removals (4 long-form subs)", "verdict", .551, .606, None, .889, .889),
    ("jokes_removal_v2", "Humor", "r/Jokes moderator removal", "verdict", .603, .904, None, .922, .923),
    ("chandra_humor_v2", "Humor", "Macro-norm removals (5 humor subs)", "verdict", .561, .714, None, .816, .816),
    ("hashtagwars_verdict", "Humor", "\\#HashtagWars staff picks", "curated", .569, .529, .703, .732, .706),
    ("si_v2", "Humor", "Style Invitational tiers", "curated", .596, .601, None, .624, None),
    ("jokes_community", "Humor", "Joke upvotes", "community", .634, .689, .721, .747, .760),
]
EXCLUDED = {"cw_royalroad_verdict": "RoyalRoad market pickup: at chance (footnote 0), full model .486 on a 142-row test split against VA .566 on 1,274 rows",
            "snl": "SNL cut-for-time: at chance, no full model", "rr_magazine": "RoyalRoad Magazine pick: no full model", "patents": "withdrawn"}
KEYS = [r[0] for r in ROWS]
mx = lambda *xs: max(x for x in xs if x is not None)


def master():
    """key -> dict(field, task, channel, V, VA, mined, T, VAT, full, art, gap (nested), gap_plain, n, pos, groups)"""
    aud = {r["task"]: r for r in csv.DictReader(open(TD / "results" / "audit_table_b3000.csv"))}
    out = {}
    for k, f, t, ch, V, VA, M, T, VAT in ROWS:
        a = aud[t]; num = lambda s: float(s) if s not in ("", None) else None
        full, art = mx(T, VAT), mx(V, VA, M)
        full_p = VAT if VAT is not None else T
        out[k] = dict(field=f, task=t.replace("\\", ""), channel=ch, V=V, VA=VA, mined=M, T=T, VAT=VAT, full=full, art=art, gap=full - art,
                      full_col="T" if (VAT is None or (T is not None and T >= VAT)) else "VAT", art_col=max([(v, n) for v, n in ((V, "V"), (VA, "VA"), (M, "+mined")) if v is not None])[1],
                      full_plain=full_p, gap_plain=full_p - VA, share_tacit=(full - art) / (full - .5),
                      n=num(a["n_scored"]), positives=num(a["positives"]), groups=num(a["groups"]))
    return out


if __name__ == "__main__":
    m = master()
    for k, d in m.items():
        print(f"{d['field']:17s} {d['task'][:38]:38s} full {d['full']:.3f} ({d['full_col']:3s}) art {d['art']:.3f} ({d['art_col']:6s}) gap {d['gap']:+.3f} plain {d['gap_plain']:+.3f} n {d['n']} pos {d['positives']} groups {d['groups']}")
    print(len(m), "rows")
