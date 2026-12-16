#!/usr/bin/env python3
"""RUNG 2 E1 — pool specs for the two cells the paper names as designed-but-not-run:
joke upvotes (jokes_community) and Math.SE answer votes (mathse_vote). CPU, laptop.

Design (mirrors the creative-writing diverse pools, Addendum D / E2):
  jokes   : one pool per held-out REAL joke (dense_split eval/test) whose raw post has a
            title (setup) and a body (punchline). Prompt = the title; the pool = 18
            generated completions (3 families x 6 conditions) + the 1 real joke.
            300 pools in sha256("rung2-jokes|" + row_id) order.
  mathse  : one pool per held-out question (all its answers are in dense_split eval/test;
            the cell's vote label is within-question, so every question has >= 2 real
            answers). Prompt = question title (+ body, fetched from the Posts.xml dump on
            sk3 by rung2_mathse_bodies.py); the pool = 18 generated answers + all real
            answers. 150 pools in sha256("rung2-mathse|" + question_id) order.
Labels of the real items are written to a separate quarantined file (read only by the
readout). Outputs: rung2_pools_<cell>.json, rung2_pools_<cell>_labels.json,
rung2_mathse_qids.json (for the body fetch)."""
import csv, gzip, hashlib, json, sys
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent; REPO = HERE.parents[2]; CL = HERE.parent / "closure"
N_JOKES, N_MATH = 300, 150


def h(s):
    return hashlib.sha256(s.encode()).hexdigest()


def jokes():
    pop = pd.read_csv(CL / "jokes_community/jokes_community_population.csv")
    held = pop[pop.dense_split.isin(["eval", "test"])]
    raw = pd.read_csv(REPO / "datasets/humor/reddit_jokes_1m.csv.gz", compression=None,
                      usecols=["title", "selftext"], dtype=str, keep_default_na=False)
    raw["body"] = raw.selftext.str.strip().where(~raw.selftext.str.strip().isin(["[removed]", "[deleted]", "[deleted by user]"]), "")
    raw["title"] = raw.title.str.strip()
    raw["text"] = raw.title + raw.body.map(lambda b: (" " + b) if b else "")
    tmap = dict(zip(raw.text, zip(raw.title, raw.body)))
    rows = []
    for r in held.itertuples():
        m = tmap.get(str(r.text))
        if not m:
            continue
        title, body = m
        if not body or not (15 <= len(title) <= 300) or len(body) < 10:
            continue
        rows.append(dict(pool_id=str(r.id), prompt=title, real=[dict(id=str(r.id), text=str(r.text))], _y=int(r.judgement), _key=h("rung2-jokes|" + str(r.id))))
    rows.sort(key=lambda d: d["_key"]); pick = rows[:N_JOKES]
    labels = {p["real"][0]["id"]: p["_y"] for p in pick}
    for p in pick:
        p.pop("_y"); p.pop("_key")
    json.dump(dict(cell="jokes_community", n_pools=len(pick), n_heldout=int(len(held)), n_matched=len(rows), prompt_is="title (setup) of the real joke", pools=pick),
              open(HERE / "rung2_pools_jokes.json", "w"), indent=1)
    json.dump(labels, open(HERE / "rung2_pools_jokes_labels.json", "w"))
    print(f"[jokes] held-out {len(held)}, raw-matched with body {len(rows)}, pools {len(pick)}, pos rate {sum(labels.values())/len(labels):.3f}")


def mathse():
    pop = pd.read_csv(CL / "mathse_vote/mathse_vote_population.csv")
    held = pop[pop.dense_split.isin(["eval", "test"])]
    pools = []
    for qid, g in held.groupby("group"):
        if len(g) < 2:
            continue
        t = str(g.iloc[0].text); title = t.split("\n\nANSWER:\n", 1)[0].removeprefix("QUESTION: ").strip()
        real = [dict(id=str(r.id), text=str(r.text).split("\n\nANSWER:\n", 1)[1] if "\n\nANSWER:\n" in str(r.text) else str(r.text)) for r in g.itertuples()]
        pools.append(dict(pool_id=str(qid), prompt=title, body=None, real=real, _y={str(r.id): int(r.judgement) for r in g.itertuples()}, _key=h("rung2-mathse|" + str(qid))))
    pools.sort(key=lambda d: d["_key"]); pick = pools[:N_MATH]
    labels = {}
    for p in pick:
        labels.update(p.pop("_y")); p.pop("_key")
    json.dump(dict(cell="mathse_vote", n_pools=len(pick), n_heldout_questions=len(pools), prompt_is="question title (+ body from Posts.xml when fetched)", pools=pick),
              open(HERE / "rung2_pools_mathse.json", "w"), indent=1)
    json.dump(labels, open(HERE / "rung2_pools_mathse_labels.json", "w"))
    json.dump([p["pool_id"] for p in pick], open(HERE / "rung2_mathse_qids.json", "w"))
    print(f"[mathse] held-out questions {len(pools)}, pools {len(pick)}, real answers {len(labels)}, pos rate {sum(labels.values())/len(labels):.3f}")


if __name__ == "__main__":
    for c in (sys.argv[1:] or ["jokes", "mathse"]):
        {"jokes": jokes, "mathse": mathse}[c]()
