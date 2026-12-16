#!/usr/bin/env python3
"""Look at the LABEL DATA behind each task (2026-09-20: the shape of the votes).
For every task whose raw score is on this machine: the distribution of the raw score (votes, citations,
followers, pickup count, reviewer recommendations), how the binary label was cut from it, how much of the
score varies inside a context group vs between groups, and how many raters stand behind a label.
Exploratory (no prereg). Output: results/residual_battery/label_shape.json + label_shape.md
"""
from __future__ import annotations

import ast
import gzip
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TD = HERE.parent
REPO = TD.parents[1]
RESULTS = TD / "results" / "residual_battery"
GAPS = pd.read_csv(RESULTS / "gap_anatomy_table.csv").set_index("cell").gap.to_dict()


def gini(x):
    x = np.sort(np.asarray(x, float)); x = x - x.min() if x.min() < 0 else x
    n = len(x); s = x.sum()
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * s)) if s > 0 else float("nan")


def shape(score, group=None, label=None, name="", note=""):
    s = pd.Series(score, dtype=float); s = s[s.notna()]
    q = s.quantile([.01, .1, .25, .5, .75, .9, .99]).round(2).tolist()
    ls = np.log1p(s.clip(lower=0))
    out = dict(task=name, n=int(len(s)), q01_q99=q, mean=round(float(s.mean()), 2), share_le0=round(float((s <= 0).mean()), 3),
               share_le1=round(float((s <= 1).mean()), 3), log_sigma=round(float(ls.std()), 3), gini=round(gini(s.clip(lower=0)), 3),
               top1pct_share=round(float(np.sort(s.clip(lower=0))[::-1][: max(1, len(s) // 100)].sum() / max(s.clip(lower=0).sum(), 1e-9)), 3),
               skew=round(float(s.skew()), 2), note=note)
    if group is not None:
        g = pd.Series(group).astype(str); df = pd.DataFrame({"s": ls.values, "g": g.values[: len(ls)]})
        gm = df.groupby("g").s.transform("mean"); within = float(((df.s - gm) ** 2).sum()); total = float(((df.s - df.s.mean()) ** 2).sum())
        sizes = df.groupby("g").size()
        out.update(n_groups=int(df.g.nunique()), items_per_group_median=float(sizes.median()), items_per_group_max=int(sizes.max()),
                   within_group_share_of_logscore_var=round(within / total, 3) if total > 0 else None)
    if label is not None:
        y = pd.Series(label).astype(float).values[: len(s)]
        pos, neg = s.values[y == 1], s.values[y == 0]
        out.update(pos_rate=round(float(np.mean(y)), 3), pos_median=float(np.median(pos)) if len(pos) else None, neg_median=float(np.median(neg)) if len(neg) else None,
                   class_median_ratio=round(float((np.median(pos) + 1) / (np.median(neg) + 1)), 2) if len(pos) and len(neg) else None,
                   class_overlap_auc=None)
        try:
            from sklearn.metrics import roc_auc_score
            out["class_overlap_auc"] = round(float(roc_auc_score(y, s.values)), 3)  # 1.0 = a clean threshold; <1 = label not a pure cut of this score
        except Exception:
            pass
    return out


def norm_title(t):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", str(t).lower())).strip()


def main():
    rows = []
    # ---- Stack Overflow votes / accepted (same population, two labels)
    so = pd.read_csv(REPO / "datasets/stackoverflow-votes/va/population.csv.gz", usecols=["row_id", "group", "Score", "q_median_score", "position", "n_answers_q", "y_vote", "y_accepted", "q_viewcount"])
    r = shape(so.Score, so.group, so.y_vote, "SO answer votes", "label = score above the question's median; Score = net votes"); r["cell"] = "so_votes"; rows.append(r)
    r = shape(so.Score, so.group, so.y_accepted, "SO accepted answer", "label = asker's accept; score shown for context"); r["cell"] = "so_accepted"
    r["accepted_is_top_scored_share"] = round(float((so.assign(top=so.groupby("group").Score.transform("max") == so.Score).query("y_accepted == 1").top).mean()), 3); rows.append(r)
    # ---- Math.SE votes / accepted
    ms = pd.read_csv(REPO / "datasets/math-stackexchange/v2_va/population.csv.gz", usecols=["row_id", "question_id", "score", "y_vote", "y_accepted", "accepted", "answer_position", "n_answers"])
    mv = ms[ms.y_vote.notna()]
    r = shape(mv.score, mv.question_id, mv.y_vote, "Math.SE answer votes", "label = score above the question median, ties dropped"); r["cell"] = "mathse_vote_score"; rows.append(r)
    r = shape(ms.score, ms.question_id, ms.y_accepted, "Math.SE accepted answer", "label = accepted and score>=3 vs rest"); r["cell"] = "mathse_accepted_verdict"
    r["accepted_is_top_scored_share"] = round(float((ms.assign(top=ms.groupby("question_id").score.transform("max") == ms.score).query("accepted == 1").top).mean()), 3); rows.append(r)
    # ---- bounties
    for cell, p, name in (("mathse_bounty", "datasets/math-se/mathse_bounty/population.csv.gz", "Math.SE bounty award"), ("so_bounty", "datasets/stackoverflow-votes/so_bounty/population.csv.gz", "SO bounty award")):
        b = pd.read_csv(REPO / p, usecols=["question_id", "answer_score", "judgement", "n_answers_on_q"])
        r = shape(b.answer_score, b.question_id, b.judgement, name, "label = the poster's award; answer_score = net votes for context"); r["cell"] = cell
        r["awarded_is_top_scored_share"] = round(float((b.assign(top=b.groupby("question_id").answer_score.transform("max") == b.answer_score).query("judgement == 1").top).mean()), 3); rows.append(r)
    # ---- citations (venue x year percentile)
    c = pd.read_csv(REPO / "datasets/peer-review/openalex_citations/openalex_citations_v2.csv.gz", usecols=["judgement", "percentile", "cited_by_count", "venue", "year"])
    c["vy"] = c.venue.astype(str) + "|" + c.year.astype(str)
    r = shape(c.cited_by_count, c.vy, c.judgement, "Citation percentile", "label = top quartile within venue x year vs bottom quartile (middle dropped)"); r["cell"] = "peer_revealed"; rows.append(r)
    # ---- story upvotes (E rows with recovered raw score)
    cw = pd.read_csv(REPO / "methods/taste_decomposition/closure/cw_community/cw_position_covariates.csv")
    r = shape(cw.raw_score, cw.link_id, cw.judgement, "Story upvotes", "label = comment score >= 10 (corpus balanced); raw_score recovered for 98% of E rows"); r["cell"] = "cw_community"; rows.append(r)
    # ---- RoyalRoad followers
    rr = pd.read_json(REPO / "datasets/creative-writing/royalroad_community_cell/rr_community_population.jsonl.gz", lines=True)
    r = shape(rr.followers, rr.stratum, rr.judgement, "RoyalRoad followers", "label = above the stratum (genre x year) median followers"); r["cell"] = "rr_community"; rows.append(r)
    r = shape(rr.views, rr.stratum, rr.judgement, "RoyalRoad views (context)", "same items, views instead of followers"); r["cell"] = "rr_community_views"; rows.append(r)
    # ---- press pickup count
    pr = pd.read_csv(REPO / "datasets/press-releases/press_release_modeling_dataset.csv.gz", usecols=["press_release_id", "news_article_id", "judgement", "press_release_company"])
    def cnt(x):
        try:
            v = ast.literal_eval(str(x)); return len(v) if isinstance(v, (list, tuple)) else (0 if pd.isna(x) else 1)
        except Exception:
            return 0 if pd.isna(x) else 1
    pr["k"] = pr.news_article_id.map(cnt)
    r = shape(pr.k, pr.press_release_company, pr.judgement.astype(int), "Editorial pickup (press): outlets picking up", "k = number of outlets that wrote the release up; the paper's verdict label uses k>=3 on a matched population"); r["cell"] = "press_verdict"; rows.append(r)
    # ---- jokes raw score via the awards metadata (join on created_utc to the E covariates)
    try:
        jm = pd.read_json(REPO / "datasets/humor/reddit_jokes/jokes_awards_metadata.jsonl.gz", lines=True)
        jc = pd.read_csv(REPO / "methods/taste_decomposition/closure/jokes_community/jokes_community_covariates.csv")
        jp = pd.read_csv(REPO / "datasets/humor/reddit_jokes/va/population.csv.gz", usecols=["row_id", "group", "judgement"])
        j = jc.merge(jp, on="row_id").dropna(subset=["created_utc"])
        jm["created_utc"] = jm.created_utc.astype(float); j["created_utc"] = j.created_utc.astype(float)
        m = j.merge(jm.drop_duplicates("created_utc")[["created_utc", "score", "ups", "upvote_ratio", "num_comments"]], on="created_utc", how="inner")
        r = shape(m.score, m.group, m.judgement, "Joke upvotes", f"label = top vs bottom quartile within (length x format x topic) stratum; joined {len(m)}/{len(j)} rows to reddit score via created_utc"); r["cell"] = "jokes_community"; rows.append(r)
    except Exception as e:
        rows.append(dict(task="Joke upvotes", cell="jokes_community", note=f"raw score join failed: {type(e).__name__}: {e}"))
    # ---- peer verdict: reviewer recommendations per paper
    rv = pd.read_csv(REPO / "datasets/peer-review/unified_reviews.csv.gz", usecols=["paper_id", "recommendation_normalized", "is_meta_review"])
    rv = rv[(~rv.is_meta_review.astype(bool)) & rv.recommendation_normalized.notna()]
    up = pd.read_csv(REPO / "datasets/peer-review/unified_papers.csv.gz", usecols=["paper_id", "venue", "title", "decision_unified"])
    per = rv.groupby("paper_id").recommendation_normalized.agg(["mean", "std", "count", "min", "max"]).reset_index().merge(up, on="paper_id")
    iclr = per[per.venue.astype(str).str.contains("ICLR")]
    dec = iclr.decision_unified.astype(str).str.lower()
    acc = dec.str.startswith("accept"); rej = dec.str.startswith("reject")
    lab = np.where(acc, 1, np.where(rej, 0, np.nan))
    ok = ~np.isnan(lab)
    r = shape(iclr["mean"], None, lab, "ICLR accept/reject: mean reviewer recommendation", "score = mean normalized recommendation over the paper's reviewers; label = venue decision"); r["cell"] = "peer_verdict"
    r.update(reviewers_per_paper_median=float(iclr["count"].median()), reviewer_std_median=round(float(iclr["std"].median()), 3),
             share_contested=round(float(((iclr["max"] >= 0.6) & (iclr["min"] <= 0.4)).mean()), 3),
             decision_vs_mean_rec_auc=r["class_overlap_auc"], n_decided=int(ok.sum())); rows.append(r)
    # ---- spotlight tiers and Style Invitational tiers (ordinal labels, no vote)
    for p, name, cell, col in (("datasets/peer-review/oral_spotlight/train.csv.gz", "Spotlight/oral (tier labels)", "peer_curation", "tier"), ("datasets/humor/style_invitational/va_v2/population.csv.gz", "Style Invitational (tier labels)", "si_v2", "tier")):
        d = pd.read_csv(REPO / p, usecols=lambda c: c in (col, "judgement", "group", "week_id", "venue_key", "y_top_tier"))
        rows.append(dict(task=name, cell=cell, n=int(len(d)), tier_counts=d[col].astype(str).value_counts().to_dict(), pos_rate=round(float(d[[c for c in d.columns if c in ("judgement", "y_top_tier")][0]].mean()), 3), note="ordinal tiers, no vote count"))
    for r in rows:
        r["gap"] = GAPS.get(r.get("cell"), None)
    (RESULTS / "label_shape.json").write_text(json.dumps(rows, indent=1, default=float))
    md = ["# Label shape per task (raw scores behind the binary labels)\n", "| task | gap | n | q01..q99 of raw score | share ≤0 | share ≤1 | log-σ | Gini | top-1% share | within-group var share | items/group (med, max) | pos median | neg median | class ratio | score→label AUC | extras |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if "q01_q99" not in r:
            md.append(f"| {r['task']} | {r.get('gap')} | {r.get('n')} | {r.get('tier_counts', r.get('note'))} | | | | | | | | | | | | |"); continue
        ex = {k: r[k] for k in ("accepted_is_top_scored_share", "awarded_is_top_scored_share", "reviewers_per_paper_median", "reviewer_std_median", "share_contested") if k in r}
        md.append(f"| {r['task']} | {r.get('gap')} | {r['n']} | {r['q01_q99']} | {r['share_le0']} | {r['share_le1']} | {r['log_sigma']} | {r['gini']} | {r['top1pct_share']} | {r.get('within_group_share_of_logscore_var', '')} | {r.get('items_per_group_median', '')}, {r.get('items_per_group_max', '')} | {r.get('pos_median', '')} | {r.get('neg_median', '')} | {r.get('class_median_ratio', '')} | {r.get('class_overlap_auc', '')} | {ex} |")
    (RESULTS / "label_shape.md").write_text("\n".join(md)); print("\n".join(md))


if __name__ == "__main__":
    main()
