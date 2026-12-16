#!/usr/bin/env python3
"""Relational criteria with corpus context, two more tasks (G3 of notes/2026-11-20__overnight_roadmap_for_opus.md; 2026-11-20).

Same design, prompt and conditions as relational_build.py (sim = similar items shown, none = no items, rand = random items; labels are never
shown; retrieval only chooses context); six relational criteria per task, written before any score was seen.
  cw_community   WritingPrompts story upvotes (fusion/t0_rows/cw_community, 7,008 rows). The population has no timestamps, so there is no time
                 order (as for #HashtagWars): context = other stories of the same population, stories for the SAME prompt first (most similar
                 first), then the most similar stories for other prompts; 6 stories, 70 words each; the item is cut at 250 words.
  peer_verdict   ICLR accept / reject (fusion/t0_rows/peer_verdict, 1,244 abstracts). Every item is matched to its submission year in
                 datasets/peer-review/berenslab-iclr-dataset/data/iclr26v1.parquet (all 1,244; first 12 words of the abstract). Context = the
                 6 most similar ICLR SUBMISSIONS (accepted and rejected alike) of strictly earlier years, title + 120 words; 2017 items have none.
-> jobs_<cell>.jsonl, context_<cell>.json, then jobs_<cell>.ready (judge_jobs.py on sk3; readout relational_readout.py <cell>)
  python3 residual_battery/relational/relational_build_v2_20261120.py [cell ...]
"""
import json, re, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import relational_build as RB  # noqa: E402   (prompt, cut, norm, e_rows, topk_earlier, the pilot's criteria)
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
rng = np.random.default_rng(20261120)
RB.CRIT["cw_community"] = ("a short story posted in reply to a writing prompt on r/WritingPrompts", "OTHER STORIES POSTED TO THE COMMUNITY (stories for the same prompt first)", [
    ("Same take as other stories", "The story takes the prompt in the same direction as one or more of the other stories shown (the same premise, twist or reading of the prompt). Score 1.0 when another story takes essentially the same direction; 0.5 when a related direction appears; 0.0 when no other story does."),
    ("Stands apart from the other stories", "The story's take on its prompt is clearly different from those of the other stories shown. Score 1.0 when no other story is close; 0.5 when one or two are somewhat close; 0.0 when several make the same move."),
    ("Better execution of a shared take", "Where another story shown takes a similar direction, this story executes it more vividly or more surprisingly. Score 1.0 when it is clearly the better execution; 0.5 when about equal; 0.0 when another story does it better; NA when no other story takes a similar direction."),
    ("The obvious first reading of the prompt", "The story makes the move on its prompt that stories reach for most often (the most literal or most expected reading). Score 1.0 when its reading is the most common one among the stories shown; 0.5 when it is a common move; 0.0 when few or none make it."),
    ("Familiar twist", "The story's turn or ending is one that the other stories shown also use. Score 1.0 when two or more other stories use the same turn; 0.5 when one does; 0.0 when none does."),
    ("Voice the others lack", "The story's narrative voice or form (point of view, register, structure) differs from all the other stories shown. Score 1.0 when no other story shares it; 0.5 when one does; 0.0 when several do.")])
RB.CRIT["peer_verdict"] = ("a paper submitted to the ICLR machine-learning conference (abstract)", "EARLIER ICLR SUBMISSIONS (submitted in earlier years)", RB.CRIT["peer_revealed"][2])
norm = RB.norm; key = lambda s, k=12: " ".join(norm(s).split()[:k])


def build(cell):
    ids, texts, groups = RB.e_rows(cell); n = len(ids); sims, rands = [None] * n, [None] * n
    if cell == "cw_community":
        story = [t.split("\n\nSTORY:", 1)[1].strip() if "\n\nSTORY:" in t else t for t in texts]
        X = TfidfVectorizer(stop_words="english", min_df=2, max_df=0.2, sublinear_tf=True, norm="l2", ngram_range=(1, 2), max_features=300000).fit_transform(story); g = np.array(groups)
        for i in range(n):
            s_ = (X[i] @ X.T).toarray()[0]; s_[i] = -9; same = np.flatnonzero((g == g[i]) & (np.arange(n) != i)); other = np.flatnonzero(g != g[i])
            sims[i] = (same[np.argsort(-s_[same])].tolist() + other[np.argsort(-s_[other])].tolist())[:6]; rands[i] = rng.choice(np.flatnonzero(np.arange(n) != i), 6, replace=False).tolist()
        pool_x = np.array(story, dtype=object); show = lambda j: RB.cut(pool_x[j], 70); item_of = lambda k: RB.cut(texts[k], 250)
    else:
        import pandas as pd
        d = pd.read_parquet(RB.REPO / "datasets/peer-review/berenslab-iclr-dataset/data/iclr26v1.parquet", columns=["year", "title", "abstract"]).dropna(subset=["abstract"])
        yr = {}
        for a_, y in zip(d.abstract.astype(str), d.year): yr.setdefault(key(a_), int(y))
        qt = np.array([yr.get(key(t), np.nan) for t in texts], float); print(f"[{cell}] years found for {np.isfinite(qt).sum()} of {n}", flush=True)
        pool_x = np.array((d.title.astype(str) + "\n" + d.abstract.astype(str)).tolist(), dtype=object); pool_t = d.year.astype(float).values
        p_text = np.array([key(a_, 20) for a_ in d.abstract.astype(str)], dtype=object); q_text = np.array([key(t, 20) for t in texts], dtype=object)
        vec = TfidfVectorizer(stop_words="english", min_df=2, max_df=0.1, sublinear_tf=True, norm="l2", max_features=200000).fit(pool_x)
        sims, rands = RB.topk_earlier(vec.transform(texts), vec.transform(pool_x), qt, pool_t, 6, q_text=q_text, p_text=p_text)
        show = lambda j: RB.cut(pool_x[j], 120); item_of = lambda k: RB.cut(texts[k], 400)
    jobs, ctxlog = [], {}
    for k, i in enumerate(ids):
        ctxs = {"sim": [show(j) for j in sims[k]] if sims[k] else None, "rand": [show(j) for j in rands[k]] if rands[k] else None}; ctxlog[i] = {"sim": sims[k], "rand": rands[k]}
        for c_, cr in enumerate(RB.CRIT[cell][2]):
            for cond in ("sim", "none", "rand"):
                if cond != "none" and ctxs[cond] is None: continue
                jobs.append({"id": f"{cell}|{k}|{c_}|{cond}", "cell": cell, "row": k, "crit": c_, "cond": cond, "prompt": RB.prompt(cell, item_of(k), None if cond == "none" else ctxs[cond], cr)})
    with open(HERE / f"jobs_{cell}.jsonl", "w") as f:
        for j in jobs: f.write(json.dumps(j) + "\n")
    json.dump({i: {k: (None if v is None else [int(x) for x in v]) for k, v in c.items()} for i, c in ctxlog.items()}, open(HERE / f"context_{cell}.json", "w"))
    (HERE / f"jobs_{cell}.ready").touch()
    print(f"[{cell}] rows {n}, with context {sum(1 for v in ctxlog.values() if v['sim'])}; jobs {len(jobs)}; median prompt chars {int(np.median([len(j['prompt']) for j in jobs]))}", flush=True)
    print(next(j for j in jobs if j["cond"] == "sim")["prompt"][:1800], "\n", flush=True)


if __name__ == "__main__":
    for c in (sys.argv[1:] or ["peer_verdict", "cw_community"]): build(c)
