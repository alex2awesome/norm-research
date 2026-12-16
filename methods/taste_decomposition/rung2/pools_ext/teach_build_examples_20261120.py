#!/usr/bin/env python3
"""Teach experiment, step 1 (CPU, laptop, 2026-11-20): the example pairs a checkpoint reads before writing advice.

Pairs = the chosen text and a text that was not chosen for one context (same question / contest prompt), from held-out rows of the task's
full model, EXCLUDING (i) every context that is a writing prompt of the first 50 pools of the pool set (the recipient writes for those),
(ii) every row of the 400 reference rows, (iii) every row used in the recognition pairs (recognize/pairs_<task>.jsonl).
Two example sets per task (k = 0, 1), disjoint. Pairs per set: 8 (Stack Overflow), 6 (Math.SE), 2 (Reedsy; stories are long).
Texts are cut at CAP characters.
  python3 teach_build_examples_20261120.py  ->  teach/examples_<task>.json  {task, sets: [[{context, chosen, other, ids}], ...]}
"""
import collections, csv, hashlib, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[3]; OUT = HERE / "teach"; OUT.mkdir(exist_ok=True); sys.path.insert(0, str(HERE))
import gen_spec as G  # noqa: E402
csv.field_size_limit(10 ** 9); h = lambda s: hashlib.sha256(s.encode()).hexdigest()
SPEC = {"so_accepted": ("datasets/stackoverflow-votes/so_accepted/dense_standard_so_accepted_qtrunc/split", "row_id", "\n\nANSWER:\n", "so", 8, 3000),
        "mathse_bounty": ("datasets/math-se/mathse_bounty/dense_standard_mathse_bounty/split", "row_id", "\n\nANSWER:\n", "mathse_bounty", 6, 3500),
        "reedsy_contest": ("datasets/creative-writing/reedsy_prompts/dense_standard/split", "id", "\n\nSTORY: ", "reedsy", 2, 12000)}
for task, (d, idc, sep, ps, n, cap) in SPEC.items():
    refs = {r["id"] for r in csv.DictReader(open(HERE / f"select_scores_{task}__open.csv")) if r["pool_id"] == "__ref__"}
    rec = {x[k]["id"] for x in map(json.loads, open(HERE / "recognize" / f"pairs_{task}.jsonl")) for k in ("chosen", "other")}
    pools = G.load_pools(ps)[:50]; pool_text = " ".join(" ".join(str(v) for v in p.values()) for p in pools)
    G_ = collections.defaultdict(list)
    for split in ("eval", "test"):
        for r in csv.DictReader(open(REPO / d / f"{split}.csv")):
            if sep not in r["text"] or r[idc] in refs or r[idc] in rec: continue
            ctx, body = r["text"].split(sep, 1); ctx, body = ctx.strip(), body.strip()
            if body: G_[ctx].append(dict(id=r[idc], y=int(r["judgement"]), text=body))
    cands = []
    for ctx, rows in G_.items():
        core = ctx.split("\n\nQUESTION BODY:")[0].replace("QUESTION TITLE: ", "").replace("QUESTION: ", "").replace("PROMPT: ", "").strip()[:80]
        if core and core in pool_text: continue                       # the context is one of the recipient's writing prompts
        W = [x for x in rows if x["y"] == 1]; L = [x for x in rows if x["y"] == 0]
        if W and L:
            w = min(W, key=lambda x: h(x["id"])); l = min(L, key=lambda x: h(x["id"])); cands.append((ctx, w, l))
    cands.sort(key=lambda c: h(f"teach|{task}|{c[1]['id']}|{c[2]['id']}"))
    if task == "reedsy_contest":                                        # one pair per contest week at most is not needed; keep stories under the cap
        cands = [c for c in cands if len(c[1]["text"]) <= cap and len(c[2]["text"]) <= cap]
    sets = [[dict(context=c[0][:cap], chosen=c[1]["text"][:cap], other=c[2]["text"][:cap], ids=[c[1]["id"], c[2]["id"]]) for c in cands[k * n:(k + 1) * n]] for k in (0, 1)]
    json.dump(dict(task=task, poolset=ps, sets=sets), open(OUT / f"examples_{task}.json", "w"), ensure_ascii=False, indent=1)
    print("%-16s contexts with both outcomes and not a writing prompt: %4d; sets of %d pairs: %s characters" % (task, len(cands), n, [sum(len(x["context"]) + len(x["chosen"]) + len(x["other"]) for x in s) for s in sets]))
