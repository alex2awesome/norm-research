#!/usr/bin/env python3
"""Normalise the downloaded benchmark files into one JSONL per benchmark (side study, 2026-11-15).

  python3 -I _code/prepare_benchmarks.py <external_benchmarks dir>   ->  _prepared/<name>.jsonl

Each line: id, group (the unit inside which options are compared: abstract pair, problem, question, headline test),
y (ground truth: 1/0 or a grade or a click rate), meta, and the text parts (question / problem / title, answer /
solution / abstract / headline). Sub-samples are drawn by a stable hash so reruns give the same items.
"""
import glob, hashlib, json, os, sys
import pandas as pd
R = sys.argv[1]; OUT = os.path.join(R, "_prepared"); os.makedirs(OUT, exist_ok=True)
h = lambda s: hashlib.sha1(str(s).encode()).hexdigest()


def write(name, rows):
    with open(os.path.join(OUT, name + ".jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    g = {}
    for r in rows:
        g.setdefault(r["group"], []).append(r)
    print(f"{name:26s} items {len(rows):5d}  groups {len(g):5d}  per group median {sorted(len(v) for v in g.values())[len(g) // 2]}")


# BrainBench: the published abstract against the same abstract with its result altered by experts
d = pd.read_parquet(glob.glob(os.path.join(R, "brainbench/data/*.parquet"))[0]); rows = []
for k, r in enumerate(d.itertuples()):
    for lab, t in ((1, r.original_abstract), (0, r.incorrect_abstract)):
        rows.append(dict(id=f"brainbench_{k:03d}_{'orig' if lab else 'alt'}", group=r.doi, y=lab, meta=dict(section=r.journal_section), abstract=str(t).strip()))
write("brainbench", rows)

# CodeJudgeBench, code-generation subset: a response that passes the tests against one that fails, same problem and generator
rows = []
for f in sorted(glob.glob(os.path.join(R, "codejudgebench/codegen/*.parquet"))):
    gen = os.path.basename(f).split("-0000")[0]; d = pd.read_parquet(f)
    d = d.assign(_h=[h(f"cjb|{gen}|{q}") for q in d.question_id]).sort_values("_h").head(100)
    for r in d.itertuples():
        for lab, t in ((1, r.pos_response), (0, r.neg_response)):
            rows.append(dict(id=f"cjb_{gen}_{r.question_id}_{'pos' if lab else 'neg'}", group=f"{gen}|{r.question_id}", y=lab,
                             meta=dict(generator=gen, platform=r.platform, difficulty=r.difficulty, contest_date=str(r.contest_date)[:10]),
                             title=str(r.question_title).strip(), question=str(r.question_content).strip(), answer=str(t).strip()))
write("codejudgebench_codegen", rows)

# ProofBench: olympiad proofs written by three models, graded 0-7 by experts; and 16 proofs per problem from one model
rows = []
for split in ("train", "best_of_n"):
    d = pd.read_parquet(os.path.join(R, f"proofbench/data/{split}-00000-of-00001.parquet"))
    for k, r in enumerate(d.itertuples()):
        rows.append(dict(id=f"proofbench_{split}_{k:04d}", group=f"{split}|{r.problem_id}", y=float(r.expert_rating), meta=dict(split=split, generator=r.generator, problem_id=r.problem_id),
                         problem=str(r.problem).strip(), solution=str(r.model_solution).strip()))
write("proofbench", rows)

# Open Proof Corpus: model-written proofs with human correctness verdicts; problems that have both a correct and an incorrect proof
d = pd.concat([pd.read_parquet(os.path.join(R, f"open_proof_corpus/data/{s}-00000-of-00001.parquet")).assign(src=s) for s in ("generic", "best_of_n")])
d = d[(d.problem_issue.fillna("").astype(str).str.len() == 0)].copy()
d["yv"] = [float(sum(float(x) for x in s) / len(s)) if len(s) else float("nan") for s in d.score]
d = d[d.yv.isin([0.0, 1.0])]
keep = d.groupby("problem_id").yv.transform(lambda v: v.nunique() == 2); d = d[keep]
pid = sorted(d.problem_id.unique(), key=lambda p: h("opc|" + p)); rows = []
for p in pid:
    sub = d[d.problem_id == p]
    sub = sub.assign(_h=[h(f"opc|{p}|{m}|{t}") for m, t in zip(sub.model_id, sub.timestamp)]).sort_values("_h")
    sub = pd.concat([sub[sub.yv == 1].head(3), sub[sub.yv == 0].head(3)])
    for k, r in enumerate(sub.itertuples()):
        rows.append(dict(id=f"opc_{p}_{k}", group=p, y=float(r.yv), meta=dict(model=r.model_id, competition=r.competition, split=r.src), problem=str(r.problem).strip(), solution=str(r.solution).strip()))
    if len(rows) >= 1200:
        break
write("open_proof_corpus", rows)

# Upworthy exploratory set: headline variants of one story shown at random; click rate per headline within a test
u = pd.read_csv(os.path.join(R, "upworthy/upworthy-archive-exploratory-packages-03.12.2020.csv"), index_col=0)
u = u[~((u.created_at >= "2013-06-01") & (u.created_at < "2014-02-01"))]          # window with a known randomisation problem
a = u.groupby(["clickability_test_id", "headline"], as_index=False).agg(impressions=("impressions", "sum"), clicks=("clicks", "sum"), created=("created_at", "min"))
a = a[a.impressions >= 1000]; n = a.groupby("clickability_test_id").headline.transform("size"); a = a[n >= 2]
tests = sorted(a.clickability_test_id.unique(), key=lambda t: h("upworthy|" + t))[:1000]; rows = []
for t in tests:
    sub = a[a.clickability_test_id == t]
    for k, r in enumerate(sub.itertuples()):
        rows.append(dict(id=f"upworthy_{t}_{k}", group=t, y=float(r.clicks / r.impressions), meta=dict(impressions=int(r.impressions), clicks=int(r.clicks), created=str(r.created)[:10]), headline=str(r.headline).strip()))
write("upworthy", rows)
