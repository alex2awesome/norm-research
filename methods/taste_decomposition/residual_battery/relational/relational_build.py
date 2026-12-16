#!/usr/bin/env python3
"""Relational criteria with corpus context: PILOT (2026-11-20; a one-hour pilot).

Question: part of what readers react to may be how an item relates to what the venue has already seen (a repost, a fresh turn on a
familiar premise, the pun every entry reaches for, a paper whose idea already exists). A criterion judged on one text alone cannot see
that. The corpus-memory ablation (residual_battery/corpus_memory_knn.py) gave the articulated model the LABELS of similar items; here the
judge instead reads the item next to similar EARLIER items (labels never shown) and scores stated relational criteria.

Cells (E-frame rows of fusion/t0_rows, the frame of corpus_memory_knn):
  jokes_community      pool = datasets/humor/reddit_jokes_1m.csv.gz (title + body, created_utc); context = the 8 most similar posts made
                       strictly before the item (term-frequency cosine; retrieval only chooses context)
  hashtagwars_verdict  pool = the other entries to the same hashtag (one episode; no time order); context = 8 most similar entries
  peer_revealed        pool = datasets/peer-review/openalex_citations/openalex_citations_v2.csv.gz, papers of strictly earlier years;
                       context = the 6 most similar (title + first 120 words of the abstract)
Conditions: sim (similar earlier items) | none (same criteria, no items shown) | rand (random earlier items from the same pool).
-> relational/jobs_<cell>.jsonl  ({id, cell, row, crit, cond, prompt}),  relational/context_<cell>.json (which items were shown)
  python3 residual_battery/relational/relational_build.py [cell ...]"""
import csv, gzip, json, re, sys
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
TD = Path(__file__).resolve().parents[2]; REPO = TD.parents[1]; OUT = Path(__file__).resolve().parent; F = TD / "fusion" / "t0_rows"
csv.field_size_limit(10 ** 9); rng = np.random.default_rng(20261120)
CRIT = {
 "jokes_community": ("a joke posted to the r/Jokes community", "EARLIER POSTS TO THE SAME COMMUNITY", [
  ("Repost of an earlier joke", "The joke is the same joke as one of the earlier posts: the same setup and punchline, possibly reworded. Score 1.0 when it is essentially a repost; 0.5 when it shares the punchline mechanism with a different setup, or the setup with a different punchline; 0.0 when no earlier post tells this joke."),
  ("Fresh turn on a familiar premise", "The joke takes a premise, character type or format that appears among the earlier posts and gives it a new, unexpected turn. Score 1.0 when the premise is familiar from the earlier posts and the turn is new; 0.5 when the turn is only partly new; 0.0 when the premise is unfamiliar or the turn is the familiar one."),
  ("Premise absent from earlier posts", "Neither the premise nor the punchline of the joke appears among the earlier posts. Score 1.0 when nothing similar appears; 0.5 when a loosely related joke appears; 0.0 when a closely similar joke appears."),
  ("Better telling of a known joke", "Where an earlier post tells a similar joke, this version is tighter, clearer or better timed. Score 1.0 when it is clearly the better telling; 0.5 when about equal; 0.0 when it is the weaker telling; NA when no earlier post tells a similar joke."),
  ("Shares a running reference or meme", "The joke uses a current event, meme or running format that several of the earlier posts also use. Score 1.0 when two or more earlier posts share the reference or format; 0.5 when one does; 0.0 when none does."),
  ("Worn-out template", "The joke uses a template that the earlier posts show to be heavily used (many earlier posts share its form). Score 1.0 when most of the earlier posts share its template; 0.5 when a few do; 0.0 when none do.")]),
 "hashtagwars_verdict": ("a tweet submitted to a hashtag game on a comedy show (viewers tweet jokes on one hashtag)", "OTHER ENTRIES TO THE SAME HASHTAG", [
  ("Idea shared with other entries", "The tweet's core idea (its pun, reference or twist) also appears in one or more of the other entries. Score 1.0 when another entry has essentially the same idea; 0.5 when a related idea appears; 0.0 when no other entry shares it."),
  ("Stands apart from the other entries", "The tweet's idea is clearly different from those of the other entries shown. Score 1.0 when no other entry is close; 0.5 when one or two are somewhat close; 0.0 when several entries make the same move."),
  ("Better execution of a shared idea", "Where other entries use the same idea, this tweet executes it more cleanly or more surprisingly. Score 1.0 when it is clearly the best execution among them; 0.5 when about equal; 0.0 when another entry does it better; NA when no other entry shares the idea."),
  ("The obvious first pun", "The tweet makes the pun or play on the hashtag that the entries reach for most often. Score 1.0 when its move is the most common one among the entries; 0.5 when it is a common move; 0.0 when few or no entries make it."),
  ("Unusual angle on the hashtag", "The tweet reads the hashtag from an angle that few or none of the other entries take. Score 1.0 when no other entry takes its angle; 0.5 when one or two do; 0.0 when many do."),
  ("Reference the others miss", "The tweet draws on a person, work, event or phrase that none of the other entries use. Score 1.0 when its central reference appears in no other entry; 0.5 when it appears in one; 0.0 when it appears in several or the tweet has no specific reference.")]),
 "peer_revealed": ("a machine-learning research paper (title and abstract)", "EARLIER PAPERS (published in earlier years)", [
  ("Contribution already in an earlier paper", "The paper's central contribution is already present in one of the earlier papers shown. Score 1.0 when an earlier paper makes essentially the same contribution; 0.5 when an earlier paper makes a closely related one; 0.0 when none does."),
  ("Opens a direction the earlier papers lack", "The paper proposes a problem, method or resource that none of the earlier papers addresses and that other work could build on. Score 1.0 when clearly so; 0.5 when partly; 0.0 when the earlier papers already cover it."),
  ("Incremental extension of one earlier paper", "The paper is a modest extension of a specific earlier paper shown (a new dataset, a small modification, a new setting). Score 1.0 when clearly so; 0.5 when partly; 0.0 when it is not an extension of any earlier paper shown."),
  ("Unifies or generalises earlier approaches", "The paper subsumes, unifies or generalises the approaches of several of the earlier papers. Score 1.0 when it covers two or more of them; 0.5 when one; 0.0 when none."),
  ("A shared resource for the earlier lines of work", "The paper offers a benchmark, dataset, tool or model that the lines of work of the earlier papers would all use. Score 1.0 when clearly so; 0.5 when for some of them; 0.0 when not."),
  ("Crowded problem", "Many of the earlier papers address the same problem as this paper. Score 1.0 when most of them do; 0.5 when a few do; 0.0 when none do.")])}


def prompt(cell, item, ctx, crit):
    what, head, _ = CRIT[cell]; name, desc = crit
    intro = (f"You are an experienced reader performing a measurement task. You are given ONE ITEM, {what}, and ONE criterion. "
             "Decide how strongly the item satisfies that criterion. Answer with EXACTLY ONE token:\n  1.0 = clearly satisfies the criterion\n  0.5 = partly, weakly, or borderline\n"
             "  0.0 = does not satisfy the criterion\n  NA = the criterion cannot be applied to this item\nDo not predict popularity, votes, awards, citations or dataset membership. Output only the token.\n\n")
    if ctx is None: c = f"{head}: not shown. Judge from your own knowledge of what such items usually are.\n\n"
    else: c = f"{head} (context only; judge the ITEM, not these):\n" + "\n".join(f"[{i + 1}] {x}" for i, x in enumerate(ctx)) + "\n\n"
    return intro + f"ITEM:\n{item}\n\n" + c + f"CRITERION: {name}\nDESCRIPTION: {desc}\n\nAnswer with one token:"


cut = lambda s, w: " ".join(str(s).split()[:w]) + (" ..." if len(str(s).split()) > w else "")
norm = lambda s: re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def e_rows(cell):
    z = np.load(F / f"{cell}.npz", allow_pickle=True); ids = [str(i) for i in z["ids"]]; txt = {}
    with gzip.open(F / f"{cell}.texts.jsonl.gz", "rt", encoding="utf-8") as fh:
        for l in fh: r = json.loads(l); txt[str(r["id"])] = r["text"]
    return ids, [txt[i] for i in ids], [str(g) for g in z["groups"]]


def topk_earlier(Q, P, q_time, p_time, k, exclude_text=None, q_text=None, p_text=None):
    """indices of the k most similar pool items strictly earlier than each query (cosine on L2-normalised tf-idf), and k random earlier ones"""
    sims, rands = [], []
    for s in range(0, Q.shape[0], 50):
        S = (Q[s:s + 50] @ P.T).toarray()
        for j in range(S.shape[0]):
            qi = s + j; ok = p_time < q_time[qi] if np.isfinite(q_time[qi]) else np.zeros(len(p_time), bool)
            if q_text is not None: ok &= p_text != q_text[qi]
            idx = np.flatnonzero(ok)
            if len(idx) < k: sims.append(None); rands.append(None); continue
            sims.append(idx[np.argsort(-S[j, idx])[:k]].tolist()); rands.append(rng.choice(idx, k, replace=False).tolist())
    return sims, rands


def build(cell):
    ids, texts, groups = e_rows(cell); ctx_sim, ctx_rand = [], []
    if cell == "jokes_community":
        cov = {r["row_id"]: r["created_utc"] for r in csv.DictReader(open(TD / "closure" / "jokes_community" / "jokes_community_covariates.csv"))}
        qt = np.array([float(cov[i]) if cov.get(i) else np.nan for i in ids])
        pool_t, pool_x = [], []
        with open(REPO / "datasets/humor/reddit_jokes_1m.csv.gz", newline="") as fh:   # plain CSV despite the name
            for r in csv.DictReader(fh):
                x = (str(r["title"]).strip() + "\n" + ("" if r["selftext"] in ("", "nan", "[removed]", "[deleted]") else str(r["selftext"]).strip())).strip()
                if len(x.split()) < 7: continue           # drop titles without a joke body and one-line junk posts
                try: pool_t.append(float(r["created_utc"])); pool_x.append(x)
                except ValueError: pass
        pool_t = np.array(pool_t); pool_x = np.array(pool_x, dtype=object); keepn = np.array([norm(x) for x in pool_x], dtype=object)
        vec = TfidfVectorizer(stop_words="english", min_df=3, max_df=0.05, ngram_range=(1, 2), sublinear_tf=True, norm="l2", max_features=400000).fit(pool_x)
        sims, rands = topk_earlier(vec.transform(texts), vec.transform(pool_x), qt, pool_t, 8, q_text=np.array([norm(x) for x in texts], dtype=object), p_text=keepn)
        show = lambda j: cut(pool_x[j], 70); k = 8
    elif cell == "hashtagwars_verdict":
        vec = TfidfVectorizer(min_df=1, sublinear_tf=True, norm="l2", ngram_range=(1, 2)).fit(texts); X = vec.transform(texts); g = np.array(groups); sims, rands = [], []
        for i in range(len(ids)):
            idx = np.flatnonzero((g == g[i]) & (np.arange(len(ids)) != i)); s_ = (X[i] @ X[idx].T).toarray()[0]
            sims.append(idx[np.argsort(-s_)[:8]].tolist()); rands.append(rng.choice(idx, min(8, len(idx)), replace=False).tolist())
        show = lambda j: cut(texts[j], 60)
    else:
        import pandas as pd
        c = pd.read_csv(REPO / "datasets/peer-review/openalex_citations/openalex_citations_v2.csv.gz", usecols=["title", "text", "year"]).dropna(subset=["title", "year"])
        yr = {}
        for t, y in zip(c.title, c.year): yr.setdefault(norm(t), int(y))
        qt = np.array([yr.get(norm(i), yr.get(norm(texts[n].split("\n")[0]), np.nan)) for n, i in enumerate(ids)], float)
        pool_x = np.array(c.text.astype(str).tolist(), dtype=object); pool_t = c.year.astype(float).values
        vec = TfidfVectorizer(stop_words="english", min_df=2, max_df=0.1, sublinear_tf=True, norm="l2", max_features=200000).fit(pool_x)
        sims, rands = topk_earlier(vec.transform(texts), vec.transform(pool_x), qt, pool_t, 6)
        show = lambda j: cut(pool_x[j], 120)
        print(f"[{cell}] item years found for {np.isfinite(qt).sum()} of {len(ids)}", flush=True)
    jobs, ctxlog = [], {}
    for n, (i, x) in enumerate(zip(ids, texts)):
        item = cut(x, 400 if cell == "peer_revealed" else 250)
        ctxs = {"none": [], "sim": [show(j) for j in sims[n]] if sims[n] else None, "rand": [show(j) for j in rands[n]] if rands[n] else None}
        ctxlog[i] = {"sim": sims[n], "rand": rands[n]}
        for k_, cr in enumerate(CRIT[cell][2]):
            for cond in ("sim", "none", "rand"):
                if cond != "none" and ctxs[cond] is None: continue
                jobs.append({"id": f"{cell}|{n}|{k_}|{cond}", "cell": cell, "row": n, "crit": k_, "cond": cond, "prompt": prompt(cell, item, None if cond == "none" else ctxs[cond], cr)})
    with open(OUT / f"jobs_{cell}.jsonl", "w") as f:
        for j in jobs: f.write(json.dumps(j) + "\n")
    json.dump(ctxlog, open(OUT / f"context_{cell}.json", "w"))
    nctx = sum(1 for v in ctxlog.values() if v["sim"]); print(f"[{cell}] rows {len(ids)}, with context {nctx}; jobs {len(jobs)}; median prompt chars {int(np.median([len(j['prompt']) for j in jobs]))}", flush=True)
    j = next(j for j in jobs if j["cond"] == "sim"); print(j["prompt"][:2200], "\n", flush=True)


if __name__ == "__main__":
    for c in (sys.argv[1:] or ["hashtagwars_verdict", "peer_revealed", "jokes_community"]): build(c)
