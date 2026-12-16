#!/usr/bin/env python3
"""Cross-task gap anatomy (prereg notes/2026-09-20__gap-anatomy-crosstask-prereg.md).
One row per Table-4 task with a full model; gap = max(T, VAT) - max(VA, mined) as printed in Table 4 (main.tex
tab:master-results, 2026-09-20). Decision-structure codes are hand-coded from the audit table's decision-maker column
(tab:audit); the source phrase is kept beside each code. Instrument / population covariates are computed from local
artifacts where they exist and left missing otherwise.
Output: results/residual_battery/gap_anatomy.json + gap_anatomy_table.csv + gap_anatomy.md
"""
from __future__ import annotations

import csv
import gzip
import json
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kruskal, spearmanr

HERE = Path(__file__).resolve().parent
TD = HERE.parent
REPO = TD.parents[1]
FUSION = TD / "fusion"
RESULTS = TD / "results" / "residual_battery"
DEC = REPO / "outputs" / "residual_battery" / "deciders"
RESULTS.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(20260920)

# ----------------------------------------------------------------------------- Table 4 (as printed)
# (task, field, channel, V, VA, mined, T, VAT, flag, cell_key)   None = n/c, n/r, u/q, blank
T4 = [
 ("GitHub PR merged", "coding", "verdict", .550, .631, .638, None, .692, "", "code_v3"),
 ("SO accepted answer", "coding", "verdict", .639, .733, None, .743, .764, "", "so_accepted"),
 ("Competition editorial-approach", "coding", "curated", .743, .754, None, .724, .754, "nonstandard_T", "code_competitions"),
 ("SO bounty award", "coding", "curated", .739, .787, None, .804, .811, "", "so_bounty"),
 ("SO answer votes", "coding", "community", .638, .710, None, .723, .728, "", "so_votes"),
 ("Math.SE accepted answer", "math", "verdict", .591, .632, .618, .644, .630, "", "mathse_accepted_verdict"),
 ("AoPS editorial approach", "math", "curated", .708, .771, .772, .781, .785, "", "aops_curation"),
 ("Math.SE bounty award", "math", "curated", .691, .714, None, .733, .738, "", "mathse_bounty"),
 ("Math.SE answer votes", "math", "community", .575, .611, .640, .654, .688, "", "mathse_vote_score"),
 ("N&C received response", "law", "verdict", .711, .775, .791, .817, .832, "", "nc_responded"),
 ("N&C rule change", "law", "curated", .591, .612, .616, .624, .636, "", "nc_outcome"),
 ("ICLR accept/reject", "academia", "verdict", None, .654, .668, .777, .747, "", "peer_verdict"),
 ("Spotlight/oral pick", "academia", "curated", .531, .529, .589, .594, .639, "", "peer_curation"),
 ("Citation percentile", "academia", "community", .695, .655, .724, .884, .888, "", "peer_revealed"),
 ("Editorial pickup (press)", "journalism", "verdict", .653, .681, .744, .774, .771, "", "press_verdict"),
 ("Homepage placement", "journalism", "curated", .643, .729, None, .740, .740, "", "homepage_curation_storygrouped"),
 ("BBC most-read", "journalism", "community", .672, .737, .778, .823, .817, "", "bbc_mostread"),
 ("Tweet engagement", "journalism", "community", .542, .600, None, .643, .646, "", "journalism_tweets"),
 ("Kindle Scout accept", "creative", "verdict", .612, .744, None, .744, .792, "pilot_n726", "kindle_scout"),
 ("Wigleaf Top 50", "creative", "curated", .573, .605, None, .559, .593, "", "wigleaf"),
 ("Story upvotes", "creative", "community", .609, .650, .665, .792, .790, "", "cw_community"),
 ("RoyalRoad followers", "creative", "community", .610, .632, None, .699, .698, "weak_anchor", "rr_community"),
 ("Macro-norm removals (4 subs)", "creative", "verdict", .551, .606, None, .889, .889, "pooled_subs", "chandra_cw_v2"),
 ("r/Jokes moderator removal", "humor", "verdict", .603, .904, None, .922, .923, "", "jokes_removal_v2"),
 ("Macro-norm removals (5 subs)", "humor", "verdict", .561, .714, None, .816, .816, "pooled_subs", "chandra_humor_v2"),
 ("#HashtagWars staff picks", "humor", "curated", .569, .529, .703, .732, .706, "", "hashtagwars_verdict"),
 ("Style Invitational tiers", "humor", "curated", .596, .601, None, .624, None, "no_VAT", "si_v2"),
 ("Joke upvotes", "humor", "community", .634, .689, .721, .747, .760, "", "jokes_community"),
]

# ----------------------------------------------------------------------------- decision structure (hand-coded)
# n_deciders: 1 one person / 2 panel, institution, staff / 3 anonymous aggregate
# accountable: must justify the decision (1 / .5 / 0); rule_governed: posted rules or formal procedure (1 / .5 / 0)
# label_type: 0 quality verdict on the item / 1 social outcome accumulated over many people
# expertise: 0 anonymous crowd / 1 peer or community member / 2 domain expert or institution
CODES = {  # task: (n_deciders, accountable, rule_governed, label_type, expertise, source phrase from tab:audit)
 "GitHub PR merged": (2, .5, .5, 0, 2, "repository maintainers; diff, CI results, review thread"),
 "SO accepted answer": (1, 0, 0, 0, 1, "the question's asker; one person's choice"),
 "Competition editorial-approach": (2, 0, 0, 0, 2, "contest editorial (official solution); label = similarity to the editorial"),
 "SO bounty award": (1, 0, 0, 0, 1, "the bounty poster; one person's choice under a deadline"),
 "SO answer votes": (3, 0, 0, 1, 0, "site voters (aggregate); threshold on score"),
 "Math.SE accepted answer": (1, 0, 0, 0, 1, "the question's asker; asker's choice"),
 "AoPS editorial approach": (2, 0, 0, 0, 2, "AoPS wiki editors (reference solutions); label = similarity to the wiki solution"),
 "Math.SE bounty award": (1, 0, 0, 0, 1, "the bounty poster; one person's choice"),
 "Math.SE answer votes": (3, 0, 0, 1, 0, "site voters (aggregate); score threshold"),
 "N&C received response": (2, 1, 1, 0, 2, "the rulemaking agency; response matched to comment"),
 "N&C rule change": (2, 1, 1, 0, 2, "the rulemaking agency; majority-vote label over matched responses"),
 "ICLR accept/reject": (2, 1, 0, 0, 2, "area chairs, from reviewer recommendations"),
 "Spotlight/oral pick": (2, 0, 0, 0, 2, "area chairs / program chairs; quota-driven"),
 "Citation percentile": (3, 0, 0, 1, 2, "the field (citing authors); citation counts measure attention"),
 "Editorial pickup (press)": (2, 0, 0, 0, 2, "news editors at tracked outlets; k>=3 outlets"),
 "Homepage placement": (2, 0, 0, 0, 2, "outlet editors; spatial position parsed from snapshots"),
 "BBC most-read": (3, 0, 0, 1, 0, "BBC readers (aggregate); exposure and placement confound"),
 "Tweet engagement": (3, 0, 0, 1, 0, "readers (aggregate); engagement threshold within outlet-day"),
 "Kindle Scout accept": (2, 0, 0, 0, 2, "Kindle Scout editors; nominated manuscripts"),
 "Wigleaf Top 50": (1, 0, 0, 0, 2, "a guest editor, from the series editor's longlist"),
 "Story upvotes": (3, 0, 0, 1, 0, "readers (aggregate); vote threshold; posting-time exposure"),
 "RoyalRoad followers": (3, 0, 0, 1, 0, "readers (aggregate); follower threshold within stratum"),
 "Macro-norm removals (4 subs)": (2, .5, 1, 0, 1, "subreddit moderators; post, subreddit rules"),
 "r/Jokes moderator removal": (2, .5, 1, 0, 1, "subreddit moderators; post, rules"),
 "Macro-norm removals (5 subs)": (2, .5, 1, 0, 1, "subreddit moderators; post, rules"),
 "#HashtagWars staff picks": (2, 0, 0, 0, 2, "the show's staff; 9% positives"),
 "Style Invitational tiers": (1, 0, 0, 0, 2, "the column's editor; tiers"),
 "Joke upvotes": (3, 0, 0, 1, 0, "readers (aggregate); vote threshold; topic-grouped"),
}
N_POS = {  # (n, positives) from tab:audit; None where n/r
 "GitHub PR merged": (11452, 9205), "SO accepted answer": (16001, 5972), "Competition editorial-approach": (999, None),
 "SO bounty award": (23498, 7103), "SO answer votes": (12202, 6391), "Math.SE accepted answer": (2600, 992),
 "AoPS editorial approach": (5202, 3503), "Math.SE bounty award": (23972, 8503), "Math.SE answer votes": (2326, 1166),
 "N&C received response": (1904, 1454), "N&C rule change": (1417, 638), "ICLR accept/reject": (1244, 569),
 "Spotlight/oral pick": (1571, 392), "Citation percentile": (478, 253), "Editorial pickup (press)": (605, 303),
 "Homepage placement": (12998, 6507), "BBC most-read": (10147, None), "Tweet engagement": (31129, None),
 "Kindle Scout accept": (726, None), "Wigleaf Top 50": (1568, 404), "Story upvotes": (7008, 3516),
 "RoyalRoad followers": (3604, 1888), "Macro-norm removals (4 subs)": (64788, 32394), "r/Jokes moderator removal": (18879, None),
 "Macro-norm removals (5 subs)": (73268, 36634), "#HashtagWars staff picks": (924, 80), "Style Invitational tiers": (8063, 1518),
 "Joke upvotes": (3163, 1547),
}
# instrument covariates from the battery (jokes, citations done; cw pending) and the Tier-1/2 audits (K, V)
BATTERY = {"jokes_community": dict(icc_para=.83, icc_frame=.81, c1_share=.40, f_share=.70, holistic_auc=.727),
           "peer_revealed": dict(icc_para=.688, icc_frame=.80, c1_share=.24, f_share=.87, holistic_auc=.835),
           "cw_community": dict(holistic_auc=.607)}
K_A = {"code_v3": 83, "so_accepted": 40, "so_bounty": 40, "so_votes": 40, "mathse_accepted_verdict": 52, "aops_curation": 44,
       "mathse_bounty": 32, "mathse_vote_score": 64, "nc_responded": 265, "nc_outcome": 226, "peer_verdict": 210, "peer_curation": 227,
       "peer_revealed": 222, "press_verdict": 67, "homepage_curation_storygrouped": 29, "bbc_mostread": 14, "journalism_tweets": 14,
       "kindle_scout": 45, "wigleaf": None, "cw_community": 129, "rr_community": 45, "chandra_cw_v2": 45, "jokes_removal_v2": 47,
       "chandra_humor_v2": 47, "hashtagwars_verdict": 86, "si_v2": 33, "jokes_community": 97, "code_competitions": 139}
N_V = {"jokes_community": 27, "cw_community": 15, "peer_verdict": 17, "peer_revealed": 17, "peer_curation": 17, "press_verdict": 88,
       "hashtagwars_verdict": 20, "mathse_accepted_verdict": 28, "mathse_vote_score": 28, "nc_responded": 27, "nc_outcome": 27,
       "aops_curation": 24, "code_v3": 36}


def local_bank_stats(cell):
    """N/A share of the judged bank and median item length, from local artifacts; None when absent."""
    na = length = None
    z = FUSION / "t0_rows" / f"{cell}.npz"
    if z.exists() and cell in N_V:
        arr = np.load(z, allow_pickle=True)["VA_raw"].astype(float)
        A = arr[:, N_V[cell]:]
        if cell == "nc_responded":
            A = arr[:, 27:27 + 198]
        na = float(np.isnan(A).mean())
        tx = FUSION / "t0_rows" / f"{cell}.texts.jsonl.gz"
        if tx.exists():
            L = []
            with gzip.open(tx, "rt", encoding="utf-8") as fh:
                for line in fh:
                    L.append(len(json.loads(line)["text"]))
            length = float(np.median(L))
    else:
        shards = {"mathse_bounty": REPO / "outputs/va_gemma_banks_mathse_bounty", "so_bounty": REPO / "outputs/va_gemma_banks_so_bounty",
                  "rr_community": REPO / "outputs/va_gemma_banks_scaleupC"}.get(cell)
        if shards and shards.exists():
            Xs = [np.load(f, allow_pickle=True)["X"].astype(float) for f in sorted(shards.glob(f"{cell}_shard*.npz"))]
            if Xs:
                na = float(np.isnan(np.vstack(Xs)).mean())
        pops = {"mathse_bounty": (REPO / "datasets/math-se/mathse_bounty/population.csv.gz", "text"),
                "so_bounty": (REPO / "datasets/stackoverflow-votes/so_bounty/population.csv.gz", "text"),
                "so_accepted": (REPO / "datasets/stackoverflow-votes/va/population.csv.gz", "text"),
                "so_votes": (REPO / "datasets/stackoverflow-votes/va/population.csv.gz", "text")}.get(cell)
        if pops and pops[0].exists():
            length = float(pd.read_csv(pops[0], usecols=[pops[1]])[pops[1]].astype(str).str.len().median())
    return na, length


def decider_stats(task):
    """Distinct deciders and concentration (Herfindahl of decisions per decider) where identity exists."""
    try:
        if task in ("Math.SE bounty award", "SO bounty award"):
            f = DEC / ("mathse_bounty_offerer.csv" if task.startswith("Math") else "so_bounty_offerer.csv")
            ids = [r["offerer_user_id"] for r in csv.DictReader(open(f)) if r["offerer_user_id"]]
        elif task == "SO accepted answer":
            ids = pd.read_csv(DEC / "so_askers.csv").asker_user_id.dropna().astype(str).tolist()
        elif task == "Math.SE accepted answer":
            pop = pd.read_csv(REPO / "datasets/math-stackexchange/v2_va/population.csv.gz", usecols=["question_id"])
            own = {int(r["post_id"]): r["owner_user_id"] for r in csv.DictReader(open(DEC / "mathse_posts.csv")) if r["post_type"] == "1"}
            ids = [own[q] for q in pop.question_id.drop_duplicates().astype(int) if own.get(q)]
        else:
            return None, None
        c = pd.Series(ids).value_counts(normalize=True)
        return int(len(c)), float((c ** 2).sum())
    except Exception:
        return None, None


def perm_p(x, y, rho, n_perm=5000):
    x = np.asarray(x, float); y = np.asarray(y, float); cnt = 0
    for _ in range(n_perm):
        r = spearmanr(x, RNG.permutation(y)).correlation
        if abs(r) >= abs(rho):
            cnt += 1
    return (cnt + 1) / (n_perm + 1)


def sp(df, a, b):
    m = df[a].notna() & df[b].notna()
    if m.sum() < 8 or df.loc[m, a].nunique() < 2 or df.loc[m, b].nunique() < 2:
        return {"rho": None, "p": None, "n": int(m.sum())}
    rho = spearmanr(df.loc[m, a], df.loc[m, b]).correlation
    return {"rho": round(float(rho), 3), "p": round(perm_p(df.loc[m, a], df.loc[m, b], rho), 4), "n": int(m.sum())}


def partial_sp(df, y, x, controls):
    m = df[[y, x] + controls].notna().all(axis=1)
    if m.sum() < 10:
        return {"rho": None, "n": int(m.sum())}
    R = df.loc[m, [y, x] + controls].rank()
    Z = np.column_stack([np.ones(m.sum()), R[controls].values])
    def resid(v):
        beta, *_ = np.linalg.lstsq(Z, v, rcond=None); return v - Z @ beta
    ry, rx = resid(R[y].values), resid(R[x].values)
    rho = spearmanr(ry, rx).correlation
    return {"rho": round(float(rho), 3), "p": round(perm_p(ry, rx, rho), 4), "n": int(m.sum()), "controls": controls}


def loo_r2(df, y, xs):
    m = df[[y] + xs].notna().all(axis=1)
    R = df.loc[m, [y] + xs].rank(); Y = R[y].values; X = np.column_stack([np.ones(m.sum()), R[xs].values])
    preds = np.zeros(len(Y))
    for i in range(len(Y)):
        tr = np.arange(len(Y)) != i
        beta, *_ = np.linalg.lstsq(X[tr], Y[tr], rcond=None); preds[i] = X[i] @ beta
    ss_res = ((Y - preds) ** 2).sum(); ss_tot = ((Y - Y.mean()) ** 2).sum()
    beta, *_ = np.linalg.lstsq(X, Y, rcond=None); fit = X @ beta
    return {"xs": xs, "n": int(m.sum()), "loo_r2": round(float(1 - ss_res / ss_tot), 3), "in_sample_r2": round(float(1 - ((Y - fit) ** 2).sum() / ss_tot), 3)}


def main():
    t0 = time.time()
    rows = []
    for task, field, ch, V, VA, mined, T, VAT, flag, cell in T4:
        full = max(x for x in (T, VAT) if x is not None)
        va_best = max(x for x in (VA, mined) if x is not None)
        nd, acc, rule, lt, exp_, src = CODES[task]
        n, pos = N_POS[task]
        na, length = local_bank_stats(cell)
        ndec, hhi = decider_stats(task)
        b = BATTERY.get(cell, {})
        rows.append(dict(task=task, field=field, channel=ch, cell=cell, flag=flag, V=V, VA=VA, mined=mined, T=T, VAT=VAT,
                         full=full, VA_best=va_best, gap=round(full - va_best, 3), rel_gap=round((full - va_best) / (full - .5), 3),
                         n_deciders=nd, accountable=acc, rule_governed=rule, label_outcome=lt, expertise=exp_, decider_source=src,
                         n=n, pos_rate=(pos / n if pos else None), log_n=np.log10(n), K=K_A.get(cell), n_V=N_V.get(cell),
                         na_share=na, item_len_med=length, n_distinct_deciders=ndec, decider_hhi=hhi,
                         label_reliability=(.881 if cell == "peer_verdict" else None),
                         icc_para=b.get("icc_para"), c1_share=b.get("c1_share"), f_share=b.get("f_share"), holistic_auc=b.get("holistic_auc")))
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "gap_anatomy_table.csv", index=False)
    out = {"prereg": "notes/2026-09-20__gap-anatomy-crosstask-prereg.md", "n_tasks": len(df), "coverage": {c: int(df[c].notna().sum()) for c in
           ("na_share", "item_len_med", "n_distinct_deciders", "K", "icc_para", "pos_rate")}}
    A = ["n_deciders", "accountable", "rule_governed", "label_outcome", "expertise"]
    B = ["log_n", "pos_rate", "item_len_med", "n_distinct_deciders", "decider_hhi"]
    C = ["K", "na_share", "n_V"]
    subsets = {"all": df, "no_pooled_flags": df[~df.flag.isin(["pooled_subs", "nonstandard_T", "no_VAT"])]}
    for name, d in subsets.items():
        res = {"n": len(d), "spearman_gap": {c: sp(d, "gap", c) for c in A + B + C},
               "spearman_relgap": {c: sp(d, "rel_gap", c) for c in A + C}}
        ctrl = [c for c in C if d[c].notna().sum() >= 20]
        res["partial_on_instrument"] = {c: partial_sp(d, "gap", c, ctrl) for c in A}
        res["kruskal_channel"] = {k: (round(float(v), 4)) for k, v in zip(("H", "p"), kruskal(*[g.gap.values for _, g in d.groupby("channel")]))}
        res["channel_medians"] = d.groupby("channel").gap.median().round(3).to_dict()
        res["n_deciders_medians"] = d.groupby("n_deciders").gap.median().round(3).to_dict()
        # within-field paired contrasts: community minus best single/panel verdict, and minus curation
        wf = {}
        for f, g in d.groupby("field"):
            com = g[g.channel == "community"].gap; ver = g[g.channel == "verdict"].gap; cur = g[g.channel == "curated"].gap
            wf[f] = {"community_median": (round(float(com.median()), 3) if len(com) else None), "verdict_median": (round(float(ver.median()), 3) if len(ver) else None),
                     "curated_median": (round(float(cur.median()), 3) if len(cur) else None),
                     "community_minus_verdict": (round(float(com.median() - ver.median()), 3) if len(com) and len(ver) else None),
                     "community_minus_curated": (round(float(com.median() - cur.median()), 3) if len(com) and len(cur) else None)}
        res["within_field"] = wf
        cmv = [v["community_minus_verdict"] for v in wf.values() if v["community_minus_verdict"] is not None]
        cmc = [v["community_minus_curated"] for v in wf.values() if v["community_minus_curated"] is not None]
        res["within_field_summary"] = {"community_minus_verdict": {"n_fields": len(cmv), "n_positive": int(sum(x > 0 for x in cmv)), "median": round(float(np.median(cmv)), 3)},
                                       "community_minus_curated": {"n_fields": len(cmc), "n_positive": int(sum(x > 0 for x in cmc)), "median": round(float(np.median(cmc)), 3)}}
        # leave-one-field-out for the family-A associations
        lofo = {}
        for c in A:
            vals = {}
            for f in d.field.unique():
                r = sp(d[d.field != f], "gap", c); vals[f] = r["rho"]
            lofo[c] = {"min": min(v for v in vals.values() if v is not None), "max": max(v for v in vals.values() if v is not None), "per_field": vals}
        res["leave_one_field_out"] = lofo
        # small OLS on ranks, LOO R2: A-family combos vs instrument vs both (<= 3 covariates)
        ols = {}
        ols["label_outcome"] = loo_r2(d, "gap", ["label_outcome"])
        ols["n_deciders"] = loo_r2(d, "gap", ["n_deciders"])
        ols["label_outcome+accountable"] = loo_r2(d, "gap", ["label_outcome", "accountable"])
        if d["na_share"].notna().sum() >= 15:
            ols["na_share"] = loo_r2(d, "gap", ["na_share"])
            ols["na_share+K"] = loo_r2(d, "gap", ["na_share", "K"])
            ols["label_outcome+na_share"] = loo_r2(d, "gap", ["label_outcome", "na_share"])
            ols["label_outcome+na_share+K"] = loo_r2(d, "gap", ["label_outcome", "na_share", "K"])
        res["ols_rank_loo"] = ols
        out[name] = res
    out["runtime_sec"] = time.time() - t0
    (RESULTS / "gap_anatomy.json").write_text(json.dumps(out, indent=1, default=float))
    # markdown
    md = ["# Cross-task gap anatomy — results (2026-09-20)\n", f"n tasks = {len(df)}; coverage: {out['coverage']}\n",
          "| task | field | channel | gap | rel gap | n_dec | acct | rule | outcome | expert | K | NA share | flag |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in df.sort_values("gap", ascending=False).itertuples():
        md.append(f"| {r.task} | {r.field} | {r.channel} | {r.gap:+.3f} | {r.rel_gap:+.3f} | {r.n_deciders} | {r.accountable} | {r.rule_governed} | {r.label_outcome} | {r.expertise} | {r.K} | {'' if pd.isna(r.na_share) else round(r.na_share, 3)} | {r.flag} |")
    for name in subsets:
        res = out[name]
        md.append(f"\n## Subset: {name} (n={res['n']})\n")
        md.append("| covariate | family | Spearman rho (gap) | p | n | partial on instrument | rel-gap rho |"); md.append("|---|---|---|---|---|---|---|")
        for c in A + B + C:
            r = res["spearman_gap"][c]; pr = res["partial_on_instrument"].get(c, {}); rg = res["spearman_relgap"].get(c, {})
            fam = "A" if c in A else ("B" if c in B else "C")
            md.append(f"| {c} | {fam} | {r['rho']} | {r['p']} | {r['n']} | {pr.get('rho', '')} (p {pr.get('p', '')}, n {pr.get('n', '')}) | {rg.get('rho', '')} |")
        md.append(f"\nchannel medians: {res['channel_medians']}; Kruskal-Wallis {res['kruskal_channel']}; n_deciders medians: {res['n_deciders_medians']}")
        md.append(f"\nwithin-field: community − verdict positive in {res['within_field_summary']['community_minus_verdict']['n_positive']}/{res['within_field_summary']['community_minus_verdict']['n_fields']} fields (median {res['within_field_summary']['community_minus_verdict']['median']}); community − curated positive in {res['within_field_summary']['community_minus_curated']['n_positive']}/{res['within_field_summary']['community_minus_curated']['n_fields']} (median {res['within_field_summary']['community_minus_curated']['median']})")
        md.append("\n| field | community | verdict | curated |"); md.append("|---|---|---|---|")
        for f, v in res["within_field"].items():
            md.append(f"| {f} | {v['community_median']} | {v['verdict_median']} | {v['curated_median']} |")
        md.append("\nleave-one-field-out rho range: " + "; ".join(f"{c} [{v['min']}, {v['max']}]" for c, v in res["leave_one_field_out"].items()))
        md.append("\n| rank-OLS model | n | LOO R² | in-sample R² |"); md.append("|---|---|---|---|")
        for k, v in res["ols_rank_loo"].items():
            md.append(f"| {k} | {v['n']} | {v['loo_r2']} | {v['in_sample_r2']} |")
    (RESULTS / "gap_anatomy.md").write_text("\n".join(md))
    print("\n".join(md))
    print(f"\n-> {RESULTS / 'gap_anatomy.json'} ({out['runtime_sec']:.0f}s)")


if __name__ == "__main__":
    main()
