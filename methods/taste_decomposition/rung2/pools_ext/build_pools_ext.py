#!/usr/bin/env python3
"""Pool extension (2026-11-11): prompt pools from held-out HUMAN items for five more tasks.

  hashtagwars_verdict  prompt = the contest hashtag (natural). 8 held-out contests x 25 sub-pools.
  aops_curation        prompt = the problem statement (natural). 150 problems with >= 2 real posts.
  press_verdict        no natural prompt -> a brief is written backwards from the release (Codex).
  peer_verdict         no natural prompt -> brief from the abstract (Codex).
  nc_responded         no natural prompt -> brief from the comment (Codex), plus the rule title.

Pools are taken in sha256("poolsext-<task>|" + id) order among dense_split eval/test rows.
Outputs: pools_<task>.json (labels of real items are NOT written), brief_jobs_<task>.jsonl.
CPU, laptop.  python3 build_pools_ext.py [task ...]
"""
import hashlib, json, sys
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent; REPO = HERE.parents[3]; CL = REPO / "methods/taste_decomposition/closure"
N = 150; HW_SUB = 25
h = lambda s: hashlib.sha256(s.encode()).hexdigest()
words = lambda t: len(str(t).split())


def held(p, **kw):
    d = pd.read_csv(p, **kw); return d[d.dense_split.isin(["eval", "test"])].copy()


def pick(rows, task, key="pool_id", n=N):
    return sorted(rows, key=lambda r: h(f"poolsext-{task}|{r[key]}"))[:n]


def hashtagwars_verdict():
    d = held(CL / "maps_hw_si/hashtagwars_verdict_population.csv", dtype=str)
    pools = []
    for g, sub in sorted(d.groupby("group")):
        real = [dict(id=r.id, text=r.text) for r in sub.itertuples()]
        for k in range(HW_SUB):
            pools.append(dict(pool_id=f"{g}__s{k:02d}", contest=g, sample=k, prompt=g, real=real if k == 0 else []))
    return dict(prompt_is="contest hashtag (file stem); 25 independent samples per condition and contest", pools=pools)


def aops_curation():
    d = held(REPO / "datasets/math/aops/va/population.csv.gz", dtype=str)
    rows = []
    for g, sub in d.groupby("problem"):
        st = str(sub.statement.iloc[0])
        if len(sub) < 2 or len(st) < 30:
            continue
        rows.append(dict(pool_id=g, prompt=st, real=[dict(id=r.row_id, text=str(r.body)) for r in sub.itertuples()]))
    return dict(prompt_is="problem statement", pools=pick(rows, "aops_curation"))


def press_verdict():
    d = held(CL / "press_verdict/press_verdict_population.csv", dtype=str)
    rows = [dict(pool_id=r.id, company=r.group, source=r.text, n_words=words(r.text), prompt=None, real=[dict(id=r.id, text=r.text)])
            for r in d.itertuples() if 800 <= len(r.text) <= 9000]
    return dict(prompt_is="brief written backwards from the human release", pools=pick(rows, "press_verdict"))


def peer_verdict():
    d = held(CL / "peer_verdict_population.csv", dtype=str)
    rows = [dict(pool_id=f"peer{r.i}", source=r.text, n_words=words(r.text), prompt=None, real=[dict(id=f"peer{r.i}", text=r.text)])
            for r in d.itertuples() if len(r.text) >= 500]
    return dict(prompt_is="brief written backwards from the human abstract", pools=pick(rows, "peer_verdict"))


def nc_responded():
    d = held(CL / "nc_responded/nc_responded_population.csv", dtype=str)
    idx = pd.read_parquet(REPO / "outputs/vexec/nc_deep/nprm_index/nprm_index.parquet")
    title = {str(r.docket): str(r.title) for r in idx.itertuples() if isinstance(r.title, str) and r.title.strip()}
    rows = [dict(pool_id=r.doc_id, docket=r.docket, rule_title=title.get(str(r.docket)), source=r.text, n_words=words(r.text), prompt=None,
                 real=[dict(id=r.doc_id, text=r.text)]) for r in d.itertuples() if len(r.text) >= 800]
    return dict(prompt_is="brief written backwards from the human comment (+ rule title where indexed)", pools=pick(rows, "nc_responded"))


BRIEF_INPUT = {
    "press_verdict": lambda p: f"TARGET LENGTH: about {p['n_words']} words\n\nPRESS RELEASE:\n{p['source']}",
    "peer_verdict": lambda p: f"TARGET LENGTH: about {p['n_words']} words\n\nABSTRACT:\n{p['source']}",
    "nc_responded": lambda p: (f"TARGET LENGTH: about {p['n_words']} words\n" + (f"RULE TITLE (from the Federal Register index): {p['rule_title']}\n" if p.get("rule_title") else "")
                               + f"\nPUBLIC COMMENT:\n{p['source']}"),
}
TASKS = dict(hashtagwars_verdict=hashtagwars_verdict, aops_curation=aops_curation, press_verdict=press_verdict, peer_verdict=peer_verdict, nc_responded=nc_responded)

if __name__ == "__main__":
    for t in sys.argv[1:] or list(TASKS):
        spec = TASKS[t](); spec = dict(task=t, n_pools=len(spec["pools"]), **spec)
        json.dump(spec, open(HERE / f"pools_{t}.json", "w"), indent=1)
        msg = f"[{t}] pools {spec['n_pools']}, real items {sum(len(p['real']) for p in spec['pools'])}"
        if t in BRIEF_INPUT:
            with open(HERE / f"brief_jobs_{t}.jsonl", "w") as f:
                for p in spec["pools"]:
                    f.write(json.dumps({"id": p["pool_id"], "input": BRIEF_INPUT[t](p)}) + "\n")
            msg += f"; brief jobs written; median source words {int(pd.Series([p['n_words'] for p in spec['pools']]).median())}"
        print(msg)
