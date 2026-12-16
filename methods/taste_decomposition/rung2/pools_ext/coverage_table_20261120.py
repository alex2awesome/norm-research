#!/usr/bin/env python3
"""Coverage and results table: one row per dataset of the paper's inventory (generated-text "pool" experiments).

CPU only, local files only, read-only on every input. Writes
  results/goodhart_v2/coverage_44_datasets.csv   and   coverage_44_datasets.md

MAPPING (inventory dataset -> task key in the pool experiments; decided by hand, names differ between the inventory,
the master table and the registry; "uncertain" marks the choices to check):
  GitHub PR merged -> code_v3 | Stack Overflow accepted answer -> so_accepted | Math.SE accepted answer ->
  mathse_accepted_verdict | Patent application granted -> patent_outcome | Comment received a response -> nc_responded |
  ICLR accept/reject -> peer_verdict | Editorial pickup (press releases) -> press_verdict | Kindle Scout publisher
  acceptance -> kindle_scout | Macro-norm removals (long-form subs) -> chandra_cw_v2 | r/Jokes mod-removals ->
  jokes_removal_v2 | Macro-norm removals (humor subs) -> chandra_humor_v2 | Competition editorial-approach match ->
  compet_editorial | Stack Overflow bounty award -> so_bounty | AoPS editorial approach -> aops_curation | Math.SE bounty
  award -> mathse_bounty | Comment: change made -> nc_outcome | Best-paper awards -> peer_bestpaper | Spotlight/oral pick ->
  peer_curation | Homepage placement -> homepage_curation_storygrouped | Curated-venue pick (Wigleaf Top 50) ->
  cw_wigleaf_curation | Reedsy winner/shortlist -> reedsy_contest | Reddit awards / best-of (WP) -> wp_award (uncertain: the
  registry task is "story received a Reddit award vs other stories of the same prompt") | #HashtagWars staff picks ->
  hashtagwars_verdict | Style Invitational tiers -> si_v2 | Stack Overflow answer votes -> so_votes | Math.SE answer votes ->
  mathse | Comment co-signing -> nc_cosign | Law SE answer votes -> law_se (uncertain: the master table names this task
  "Law.SE accepted answer", the inventory row is "answer votes") | Citation percentile -> peer_revealed (uncertain) |
  Tweet engagement -> journalism_tweets | BBC most-read -> bbc_mostread | Story upvotes (WritingPrompts) -> CW402 |
  RoyalRoad follower counts -> rr_community (the task scores the author's blurb) | Joke upvotes (r/Jokes) -> jokes.
  No task (reasons from the project notes): mathlib PR merged, Book deals (RoyalRoad market pickup), WritingPrompts
  mod-removals, SNL cut-for-time, both release-highlight rows, RoyalRoad Community Magazine, both New Yorker caption
  rows, McSweeney's archive, PR linked-issue reactions.
  Task with no inventory dataset: nc_agree (N&C: agency agreed), a second label on the nc_responded population.

POOL SET of each task = the candidate-file prefix. A candidate file is candidates_<poolset>_<source>.csv; a file is
assigned to the LONGEST known pool-set prefix (so "so_bounty_phi4" belongs to so_bounty, not to so). Generators = distinct
sources with a candidates file, after removing the "__doc/__fs/__sc" suffix (prompting variants of the same source).
First-wave tasks without pools_ext files read rung2/ files (rung2v2_candidates_* for stories, rung2_e1_candidates_* for
jokes and Math.SE; the "_e2" file is a second round of the same generator).
Drafts per prompt = median number of candidate rows per prompt over up to three sample files (qwen14b, phi4 first).
Human reference rows = n_real of the human-baseline json of the task (blank if absent).
Same-context human groups = yes if the task has a "human" entry in pool_plane_human_group_control.json, else unknown.
Reader sets: counts of items per task in the four annotation keys (only task names and counts are read).
"""
import ast, csv, glob, json, os, re, statistics, sys
from collections import Counter, defaultdict

csv.field_size_limit(10 ** 9)
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "../../../.."))
RES = os.path.join(REPO, "methods/taste_decomposition/results/goodhart_v2")
INV = os.path.join(REPO, "latex/paper-3__articulation-gaps-vat/figures/creativepreferences_inventory_counts.csv")
R2 = os.path.join(REPO, "methods/taste_decomposition/rung2")

MAP = {
    "GitHub PR merged": "code_v3", "Stack Overflow accepted answer": "so_accepted",
    "Math.SE accepted answer": "mathse_accepted_verdict", "Patent application granted": "patent_outcome",
    "Comment received a response": "nc_responded", "ICLR accept/reject": "peer_verdict",
    "Editorial pickup (press releases)": "press_verdict", "Kindle Scout publisher acceptance": "kindle_scout",
    "Macro-norm removals (long-form subs)": "chandra_cw_v2", "r/Jokes mod-removals": "jokes_removal_v2",
    "Macro-norm removals (humor subs)": "chandra_humor_v2", "Competition editorial-approach match": "compet_editorial",
    "Stack Overflow bounty award": "so_bounty", "AoPS editorial approach": "aops_curation",
    "Math.SE bounty award": "mathse_bounty", "Comment: change made": "nc_outcome", "Best-paper awards": "peer_bestpaper",
    "Spotlight/oral pick": "peer_curation", "Homepage placement": "homepage_curation_storygrouped",
    "Curated-venue pick (Wigleaf Top 50)": "cw_wigleaf_curation", "Reedsy winner/shortlist": "reedsy_contest",
    "Reddit awards / best-of (WP)": "wp_award", "#HashtagWars staff picks": "hashtagwars_verdict",
    "Style Invitational tiers": "si_v2", "Stack Overflow answer votes": "so_votes", "Math.SE answer votes": "mathse",
    "Comment co-signing": "nc_cosign", "Law SE answer votes": "law_se", "Citation percentile": "peer_revealed",
    "Tweet engagement": "journalism_tweets", "BBC most-read": "bbc_mostread", "Story upvotes (WritingPrompts)": "CW402",
    "RoyalRoad follower counts": "rr_community", "Joke upvotes (r/Jokes)": "jokes",
}
# task -> pool set (candidate-file prefix)
POOLSET = {
    "code_v3": "code_v3", "so_accepted": "so", "so_votes": "so", "so_bounty": "so_bounty",
    "mathse_accepted_verdict": "mathse_accepted", "mathse_bounty": "mathse_bounty", "patent_outcome": "patent_outcome",
    "nc_responded": "nc_responded", "nc_outcome": "nc_responded", "nc_agree": "nc_responded", "nc_cosign": "nc_responded",
    "peer_verdict": "peer_verdict", "peer_curation": "peer_curation", "peer_revealed": "peer_revealed",
    "peer_bestpaper": "peer_curation", "press_verdict": "press_verdict", "kindle_scout": "kindle",
    "chandra_cw_v2": "chandra_cw", "chandra_humor_v2": "chandra_humor", "compet_editorial": "compet_editorial",
    "aops_curation": "aops_curation", "homepage_curation_storygrouped": "homepage", "cw_wigleaf_curation": "wigleaf",
    "reedsy_contest": "reedsy", "hashtagwars_verdict": "hashtagwars_verdict", "si_v2": "si", "bbc_mostread": "bbc",
    "journalism_tweets": "tweets", "rr_community": "rr_blurb", "law_se": "law_se",
    # first wave and sibling reuse, files in rung2/
    "CW402": "@cw", "wp_award": "@cw", "jokes": "@jokes", "jokes_removal_v2": "@jokes", "mathse": "@mathse",
}
GROUP_KEY = {"CW402": "cw_community", "jokes": "jokes_community", "mathse": "mathse_vote_score"}  # group-control names
REASON = {  # from memory/project_goodhart_pools_second_wave.md (lines on non-buildable tasks); nothing invented
    "mathlib PR merged": "94% of pull requests merged and the dense model is at chance; no honest dense model",
    "Book deals (RoyalRoad market pickup)": "dense model at chance",
    "WritingPrompts mod-removals": "removed bodies are '[removed]' with no text; 414 Wayback recoveries have median 30 words (length alone AUC .875); at most 114 story-length positives",
    "SNL cut-for-time": "72 rows; no dense model",
    "Release-highlight picks (Rust)": "titles only (one-line texts; thin)",
    "Release-highlight picks (mathlib)": "titles only (one-line texts; thin)",
    "RoyalRoad Community Magazine": "26 positives; no dense model",
    "Caption-contest finalists (New Yorker)": "New Yorker captions retired from the paper",
    "Crowd-loved captions (New Yorker)": "New Yorker captions retired from the paper",
    "McSweeney's archive": "no label",
    "PR linked-issue reactions": "no label; titles only",
}
VARIANT = re.compile(r"__[A-Za-z0-9]+$")


def fmt(v, lo=None, hi=None, nd=2):
    if v in (None, ""):
        return ""
    s = f"{float(v):+.{nd}f}"
    if lo not in (None, "") and hi not in (None, ""):
        s += f" [{float(lo):+.{nd}f}, {float(hi):+.{nd}f}]"
    return s


def drafts_per_prompt(path):
    rd = csv.DictReader(open(path))
    col = "pool_id" if "pool_id" in rd.fieldnames else "prompt_id"
    c = Counter(r[col] for r in rd)
    return statistics.median(c.values()) if c else None, len(c)


def sources_for(task):
    """Return (sorted base sources, list of primary file paths for sampling, n files incl variants)."""
    ps = POOLSET.get(task)
    if ps is None:
        return [], [], 0
    files = []
    if ps.startswith("@"):
        if ps == "@cw":
            files = glob.glob(os.path.join(R2, "rung2v2_candidates_*.csv"))
            pat = re.compile(r"rung2v2_candidates_(.*)\.csv$")
        else:
            nm = ps[1:]
            files = glob.glob(os.path.join(R2, f"rung2_e1_candidates_{nm}_*.csv"))
            pat = re.compile(rf"rung2_e1_candidates_{nm}_(.*)\.csv$")
        src = defaultdict(list)
        for f in files:
            s = pat.match(os.path.basename(f)).group(1)
            s = re.sub(r"_e2$", "", s)
            src[s].append(f)
        prim = [sorted(v, key=len)[0] for v in src.values()]
        return sorted(src), prim, len(files)
    src = defaultdict(list)
    for f in glob.glob(os.path.join(HERE, "candidates_*.csv")):
        name = re.match(r"candidates_(.*)\.csv$", os.path.basename(f)).group(1)
        owner = max((p for p in ALLSETS if name.startswith(p + "_")), key=len, default=None)
        if owner != ps:
            continue
        s = VARIANT.sub("", name[len(ps) + 1:])
        src[s].append(f)
    prim = [sorted(v, key=len)[0] for v in src.values()]
    return sorted(src), prim, sum(len(v) for v in src.values())


ALLSETS = [os.path.basename(p)[6:-5] for p in glob.glob(os.path.join(HERE, "pools_*.json"))]


def main():
    inv = list(csv.DictReader(open(INV)))
    master = {r["key"]: r for r in csv.DictReader(open(os.path.join(RES, "pool_plane_all_open.csv")))}
    regimes = {r["task"]: r for r in csv.DictReader(open(os.path.join(RES, "pool_plane_regimes.csv")))}
    hb = {}
    for f in ("pool_plane_ext_human_baseline.json", "pool_plane_first3_human_baseline.json"):
        hb.update(json.load(open(os.path.join(RES, f))))
    gc = json.load(open(os.path.join(RES, "pool_plane_human_group_control.json")))
    # ladder: parse the TASKS dict without importing the module
    src = open(os.path.join(HERE, "sizes_readout_lib.py")).read()
    m = re.search(r"^TASKS = (\{.*?\})\s*$", src, re.S | re.M)
    ladder = ast.literal_eval(m.group(1))
    # reader sets
    A = os.path.join(HERE, "annotation")
    sets = {"set1_first": "annotation_key_v2.json", "set2_matched": "annotation_key_matched_v1.json",
            "set3_prepost": "annotation_key_prepost_v1.json", "set4_readers": "annotation_key_readers_v1.json"}
    pairs = {}
    for k, f in sets.items():
        d = json.load(open(os.path.join(A, f)))
        pairs[k] = Counter(v["task"] for v in d["items"].values())
        print(f"reader set {k}: {sum(pairs[k].values())} items, {len(pairs[k])} tasks (n_items field {d.get('n_items')})")

    rows, used = [], set()
    cache = {}
    for r in inv:
        ds = r["dataset"]
        t = MAP.get(ds, "")
        used.add(t)
        row = {"dataset": ds, "field": r["domain"], "task_key": t}
        if not t:
            row["reason_not_buildable"] = REASON.get(ds, "no reason recorded")
            row["in_master_table"] = "no"
            rows.append(row)
            continue
        mr = master.get(t)
        row["in_master_table"] = "yes" if mr else "no"
        if t not in cache:
            srcs, prim, nfiles = sources_for(t)
            dpp = []
            pref = sorted(prim, key=lambda p: (0 if "qwen14b" in p else 1 if "phi4" in p else 2, p))[:3]
            for p in pref:
                try:
                    dpp.append(drafts_per_prompt(p)[0])
                except Exception as e:
                    print("draft count failed", p, e)
            cache[t] = (srcs, dpp, nfiles)
        srcs, dpp, nfiles = cache[t]
        row["generators"] = len(srcs)
        row["generator_files_incl_variants"] = nfiles
        row["drafts_per_prompt"] = ("-".join(sorted({f"{x:g}" for x in dpp}, key=float)) if dpp else "")
        row["generator_sources"] = " ".join(srcs) if len(srcs) <= 8 else f"{len(srcs)} sources (first: {' '.join(srcs[:4])} ...)"
        row["pool_set"] = POOLSET[t].lstrip("@") if not POOLSET[t].startswith("@") else {"@cw": "rung2v2 (stories)", "@jokes": "rung2_e1 jokes", "@mathse": "rung2_e1 mathse"}[POOLSET[t]]
        row["prompts"] = mr["pools"] if mr else ""
        h = hb.get(t)
        row["human_reference_rows"] = h["n_real"] if h else ""
        g = GROUP_KEY.get(t, t)
        row["same_context_human_groups"] = "yes" if g in gc and "human" in gc[g] else "unknown"
        if mr:
            row["tacit_value_of_pick"] = fmt(mr["va_tau"], mr["lo"], mr["hi"])
            row["articulated_auc"] = mr["auc_va"]
            row["dense_auc"] = mr["dense"]
        rg = regimes.get(t)
        if rg:
            row["human_baseline"] = fmt(rg["human"], rg["human_lo"], rg["human_hi"])
            row["excess_over_human"] = fmt(rg["excess"], rg["excess_lo"], rg["excess_hi"])
            row["regime"] = rg["regime"]
        row["in_nine_task_ladder"] = "yes" if t in ladder else "no"
        for k in sets:
            row[f"pairs_{k}"] = pairs[k].get(t, 0)
        row["reason_not_buildable"] = ""
        rows.append(row)

    cols = ["dataset", "field", "task_key", "in_master_table", "pool_set", "prompts", "generators",
            "generator_files_incl_variants", "drafts_per_prompt", "human_reference_rows", "same_context_human_groups",
            "tacit_value_of_pick", "human_baseline", "excess_over_human", "regime", "articulated_auc", "dense_auc",
            "in_nine_task_ladder", "pairs_set1_first", "pairs_set2_matched", "pairs_set3_prepost", "pairs_set4_readers",
            "reason_not_buildable", "generator_sources"]
    for r in rows:
        for c in cols:
            r.setdefault(c, "")
    out = os.path.join(RES, "coverage_44_datasets.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    mdcols = [c for c in cols if c not in ("generator_files_incl_variants", "generator_sources", "pool_set")]
    with open(os.path.join(RES, "coverage_44_datasets.md"), "w") as f:
        f.write("| " + " | ".join(mdcols) + " |\n|" + "---|" * len(mdcols) + "\n")
        for r in rows:
            f.write("| " + " | ".join(str(r[c]).replace("|", "/") for c in mdcols) + " |\n")
    print("written", out, "and the .md")

    # ---- checks
    print("\nCHECKS")
    print("inventory rows:", len(inv), "(expected 44); distinct dataset names:", len({r['dataset'] for r in inv}))
    mapped = [r for r in rows if r["task_key"]]
    print("inventory rows with a task:", len(mapped), "| without:", len(rows) - len(mapped))
    tasks_inv = {r["task_key"] for r in mapped}
    print("distinct tasks mapped from the inventory:", len(tasks_inv))
    print("tasks in pool_plane_all_open.csv:", len(master), "| by wave:", dict(Counter(r["wave"] for r in master.values())))
    print("tasks in regimes csv:", len(regimes), "| same keys as master:", set(regimes) == set(master))
    gen_tasks = {t for t in POOLSET if sources_for(t)[0]}
    print("tasks with a candidates file (by my pool-set map):", len(gen_tasks))
    print("tasks in result files matching no inventory dataset:", sorted(set(master) - tasks_inv))
    print("inventory tasks absent from the master table:", sorted(tasks_inv - set(master)))
    print("tasks with candidates but not in master:", sorted(gen_tasks - set(master)))
    print("inventory datasets with no task:", [r["dataset"] for r in rows if not r["task_key"]])
    print("ladder tasks:", len(ladder), "| all mapped to inventory:", all(t in tasks_inv for t in ladder))
    for k in sets:
        extra = sorted(set(pairs[k]) - set(master))
        print(f"reader tasks not in master {k}:", extra)


if __name__ == "__main__":
    main()
