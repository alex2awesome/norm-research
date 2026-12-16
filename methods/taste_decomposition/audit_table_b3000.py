#!/usr/bin/env python3
"""One auditable table (reviewer comments p.4a + p.7b): one row per Table-4
task with the documentation Table 4 cannot hold. Qualitative columns are
hand-written here from the dataset READMEs and inventory appendix; numeric
columns are pulled from ledgers / closure frames / dense manifests / CI files.
Outputs: notes/2026-09-11__audit_table.csv and the LaTeX body
latex/paper-3__articulation-gaps-vat/tab_audit_body.tex (\\input by main.tex)."""
import json, os, csv, glob
R = "/Users/spangher/Projects/stanford-research/norm-research"
RES = f"{R}/methods/taste_decomposition/results"
led = json.load(open(f"{R}/notes/2026-09-11__audit_ledger_pull.json"))
clo = json.load(open(f"{R}/notes/2026-09-11__audit_closure_pull.json"))
sc = json.load(open(f"{RES}/standard_cis_B3000.json"))   # 3,000-draw CIs (2026-10-01 copy)

def fullgrid(cell):
    f = f"{RES}/vat_fullgrid_{cell}.json"
    if not os.path.exists(f): return None
    d = json.load(open(f)); b = d.get("boot_VAT_minus_VA") or {}
    ci = b.get("ci95") or [b.get("lo"), b.get("hi")]
    return dict(n_E=d.get("n_E"), groups=d.get("n_groups_E"), pos=d.get("pos_rate_E"), gap_ci=ci if ci and ci[0] is not None else None)
def bakeoff(cell):
    f = f"{RES}/{cell}_vat_bakeoff.json"
    if not os.path.exists(f): return None
    d = json.load(open(f)); return dict(n_test=d.get("n_test"), vat=d.get("VAT_bakeoff_test"), ci=d.get("winner_test_ci95"))
def sci(cell):
    v = sc.get(cell);
    if not v: return None
    d = v.get("VA-V") or v.get("A-V"); return [round(d["lo"], 3), round(d["hi"], 3)] if d else None

# provenance codes: O = directly observed decision/event; X = extracted from records; M = matched across corpora; A = model-assisted
ROWS = [
 # (Table-4 label, cell ids for numeric pulls, decision-maker, candidate set, information at decision time, provenance, label uncertainty / selection effects, maturity)
 ("GitHub PR merged", ["code_v3","pr_transition"], "repository maintainers", "pull requests opened on 594 repositories", "diff, description, CI results, author identity, review thread", "O", "merge reflects maintainer priorities and timing as well as the patch", "mature"),
 ("Stack Overflow accepted answer", ["so_accepted"], "the question's asker", "answers to the same question", "all answers, votes at the time, asker's own problem", "O", "one person's choice; asker may accept early or never", "mature"),
 ("Competition editorial-approach", ["code_competitions"], "contest editorial (official solution)", "accepted solutions per problem", "problem statement, editorial", "A", "label = similarity of the solution to the editorial approach; model-assisted, not a human verdict on the item", "floor"),
 ("Stack Overflow bounty award", ["so_bounty"], "the bounty poster", "answers to the bountied question", "all answers, votes, poster's own problem", "O", "one person's choice under a deadline", "mature"),
 ("Stack Overflow answer votes", ["so_votes"], "site voters (aggregate)", "answers to the same question", "answers in vote order, accepted mark", "O", "vote order and acceptance bias exposure; threshold on score", "mature"),
 ("mathlib PR merged", ["mathlib_verdict"], "mathlib maintainers", "pull requests to mathlib", "diff, CI build, reviewer comments", "O", "94\\% positives; dense arm unstable at this balance (u/q)", "mature"),
 ("Math.SE accepted answer", ["mathse_accepted_verdict"], "the question's asker", "answers to the same question", "all answers, votes, asker's problem", "O", "accepted $\\wedge$ score$\\ge$3 vs. rest; asker's choice", "mature"),
 ("AoPS editorial approach", ["aops_curation"], "AoPS wiki editors (reference solutions)", "forum solutions per problem", "problem, reference solutions", "A", "label = similarity to the wiki solution; model-assisted", "mature"),
 ("Math.SE bounty award", ["mathse_bounty"], "the bounty poster", "answers to the bountied question", "all answers, votes", "O", "one person's choice", "mature"),
 ("Math.SE answer votes", ["mathse_vote_score"], "site voters (aggregate)", "answers to the same question", "answers in vote order", "O", "score threshold; exposure effects", "mature"),
 ("N\\&C: received response", ["nc_responded"], "the rulemaking agency", "public comments on one docket", "comment text, docket, all other comments", "M", "response matched to comment by our pipeline; unmatched = not found, not ignored", "mature"),
 ("N\\&C: rule change made", ["nc_outcome"], "the rulemaking agency", "comments the agency responded to", "comment, docket, final-rule text", "X", "majority-vote label over matched responses", "mature"),
 ("N\\&C: cosigner agreement", ["nc_agree"], "other commenters (co-signing organizations)", "comments on one docket", "comment text", "X", "cosigner counts extracted from letters", "mature"),
 ("Patent application granted", [], "USPTO examiner", "claims of one application", "claims, specification, prior art", "O", "withdrawn: label-conditional candidate set fed every arm", "withdrawn"),
 ("ICLR accept/reject", ["peer_verdict"], "area chairs, from reviewer recommendations", "submissions to one venue-year", "full paper, reviews, rebuttal", "O", "reviewer noise: half the reviewers predict the decision at AUC .881 (split-half ceiling)", "mature"),
 ("Spotlight/oral pick", ["peer_curation"], "area chairs / program chairs", "accepted papers of one venue-year", "paper, reviews", "O", "quota-driven; venue conventions differ", "mature"),
 ("Citation percentile", ["peer_revealed"], "the field (citing authors)", "accepted papers of one venue-year", "the paper, over time", "X", "citation counts measure attention; venue and year normalized", "mature"),
 ("Editorial pickup (press releases)", ["press_verdict"], "news editors at tracked outlets", "press releases in the same period", "release text; outlet's own beat", "M", "release$\\leftrightarrow$article matching recall; k$\\ge$3 outlets", "mature"),
 ("Homepage placement", ["homepage_curation_storygrouped"], "outlet editors", "articles live on the outlet's homepage snapshot", "article, competing stories, news cycle", "X", "spatial position parsed from snapshots; outlet-held-out dense fails, story-grouped used", "mature"),
 ("BBC most-read", ["bbc_mostread"], "BBC readers (aggregate)", "articles published the same day", "headline and article in site context", "X", "list membership; exposure and placement confound", "mature"),
 ("Tweet engagement", ["journalism_tweets"], "readers (aggregate)", "an outlet's tweets on one day", "tweet text, outlet, timing", "O", "engagement threshold within outlet-day; follower base not controlled", "mature"),
 ("Kindle Scout publisher accept", ["kindle_scout"], "Kindle Scout editors", "nominated manuscripts in one campaign wave", "excerpt, nominations", "O", "60-row test leg; three campaign waves", "mature"),
 ("RoyalRoad market pickup", ["cw_royalroad_verdict"], "publishers (Amazon KU pickup, inferred from stubs)", "serials on RoyalRoad", "the serial's early chapters", "M", "pickup inferred from chapter removal; noise in $y{=}0$", "mature"),
 ("Wigleaf Top 50", ["cw_wigleaf_curation"], "a guest editor, from the series editor's longlist", "longlisted flash fiction", "the story", "O", "both classes expert-selected; 26 positives per year", "mature"),
 ("RoyalRoad Magazine pick", ["rr_magazine"], "RoyalRoad staff", "serials on the site", "the serial", "O", "1.3\\% positives, eight editions", "mature"),
 ("RoyalRoad follower count", ["rr_community"], "readers (aggregate)", "serials within genre and year", "the serial as listed", "O", "follower threshold within stratum", "mature"),
 ("Macro-norm removals (4 long-form subs)", ["chandra_cw_v2"], "subreddit moderators", "posts to the same subreddit", "post, subreddit rules", "O", "pooled over four communities; within-community fits differ (App.\\ subfields)", "mature"),
 ("Story upvotes (WritingPrompts)", ["cw_community"], "readers (aggregate)", "stories written to the same prompt", "story in thread order", "O", "vote threshold; posting-time exposure", "floor"),
 ("r/Jokes moderator removal", ["jokes_removal_v2"], "subreddit moderators", "posts to r/Jokes", "post, rules", "O", "enforcement inconsistency; 55 temporal strata", "mature"),
 ("Macro-norm removals (5 humor subs)", ["chandra_humor_v2"], "subreddit moderators", "posts to the same subreddit", "post, rules", "O", "pooled over five communities", "mature"),
 ("\\#HashtagWars staff picks", ["hashtagwars_verdict"], "the show's staff", "submissions to one hashtag game", "the tweet", "O", "8 games; 9\\% positives", "mature"),
 ("Joke upvotes", ["jokes_community"], "readers (aggregate)", "jokes posted in the same period", "the joke", "O", "vote threshold; topic-grouped", "floor"),
 ("Style Invitational tiers", ["si_v2"], "the column's editor", "entries to one week's contest", "the entry", "O", "tiers: winner / runner-up / honorable mention", "mature"),
 ("SNL cut-for-time", ["snl_asr"], "the show's producers", "sketches rehearsed for one episode", "the sketch", "O", "n=72; underpowered", "mature"),
]

def num(label, cells):
    n = pos = groups = unit = None; gap = vat = None; split = None
    for c in cells:
        if c in clo: n, pos, groups = clo[c]["n_E"], clo[c]["pos"], clo[c]["n_groups"]
        elif c in led and led[c].get("n"): n, pos, groups, unit = led[c]["n"], led[c]["pos_rate"], led[c]["n_groups"], led[c]["group_column"]
        fg = fullgrid(c); bk = bakeoff(c)
        if fg and fg.get("gap_ci"): gap = fg["gap_ci"]
        if bk and bk.get("ci"): vat = (bk["vat"], bk["ci"], bk["n_test"])
        if sci(c) and gap is None: gap = sci(c)
        if n is None and fg and fg.get("n_E"): n, pos, groups = fg["n_E"], fg.get("pos"), fg.get("groups")
        if n is None and c in sc: n, groups = sc[c].get("n"), sc[c].get("n_groups")
        if groups is None and c in sc and sc[c].get("n_groups"): groups = sc[c]["n_groups"]
    HAND = {"mathlib PR merged": (7956, 7502, 31), "BBC most-read": (10147, None, 455), "Competition editorial-approach": (999, None, None), "Patent application granted": (59937, 36022, None)}
    if label in HAND and n is None: n, pos, groups = HAND[label]
    if isinstance(pos, float) and pos <= 1 and n: pos = int(round(pos * n))
    return n, pos, groups, unit, gap, vat

rows = []
for lab, cells, who, cand, info, prov, unc, mat in ROWS:
    n, pos, groups, unit, gap, vat = num(lab, cells)
    rows.append(dict(task=lab, decision_maker=who, candidate_set=cand, info_at_decision=info, provenance=prov, n_scored=n, positives=pos, groups=groups,
                     gap_ci=gap, vat_ci=vat, uncertainty=unc, maturity=mat))
with open(f"{RES}/audit_table_b3000.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); [w.writerow(r) for r in rows]

def fmt_n(x): return "n/r" if x is None else f"{int(x):,}".replace(",", "{,}")
def fmt_ci(ci): return "" if not ci else f"[{ci[0]:+.3f}, {ci[1]:+.3f}]".replace("+0.", "+.").replace("-0.", "$-$.")
tex = []
for r in rows:
    gap = fmt_ci(r["gap_ci"]) or "n/r"
    vat = (f"{r['vat_ci'][0]:.3f} [{r['vat_ci'][1][0]:.3f}, {r['vat_ci'][1][1]:.3f}] (n={r['vat_ci'][2]})".replace("0.", ".") if r["vat_ci"] else "see Table~\\ref{tab:master-results}")
    tex.append(f"{r['task']} & {r['decision_maker']} & {r['candidate_set']} & {r['info_at_decision']} & {r['provenance']} & {fmt_n(r['n_scored'])} & {fmt_n(r['positives'])} & {fmt_n(r['groups'])} & {gap} & {r['uncertainty']} & {r['maturity']} \\\\")
open(f"{RES}/tab_audit_body_b3000.tex", "w").write("\n".join(tex) + "\n")
print("rows", len(rows), "| with gap CI", sum(1 for r in rows if r["gap_ci"]), "| with n", sum(1 for r in rows if r["n_scored"]))
for r in rows: print(f"  {r['task'][:34]:34s} n={r['n_scored']} pos={r['positives']} g={r['groups']} gap={r['gap_ci']}")
