#!/usr/bin/env python3
"""Recognition by checkpoint, step 1 (CPU, laptop): pairs of two HUMAN texts of one context with different revealed outcomes (2026-11-20).

Rows: the held-out rows (eval + test split files) of the task's full model, so the full model never trained on them and the criteria
model's cross-fitted score exists for them. A pair = the chosen text (label 1) and a text that was not chosen (label 0) for the SAME
context: answers to one question (Stack Overflow accepted answer, Math.SE bounty), stories for one contest prompt (Reedsy shortlist).
Pairs are taken in hash order: one pair per question; up to four per contest prompt. At most 500 pairs per task.

  python3 recognize_build_pairs.py   ->  recognize/pairs_<task>.jsonl
  one line: {pid, task, group, context, chosen: {id, split, row, text}, other: {id, split, row, text}}
  (split, row) = position in the split file = position in the full model's preds_<split>.csv, used by recognize_readout.py.
"""
import collections, csv, hashlib, json
from pathlib import Path
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[3]; OUT = HERE / "recognize"; OUT.mkdir(exist_ok=True)
csv.field_size_limit(10 ** 9); h = lambda s: hashlib.sha256(s.encode()).hexdigest()
N, CAP = 500, 16000
#       task -> (split directory, id column, separator between context and text, pairs per context)
SPEC = {"so_accepted": ("datasets/stackoverflow-votes/so_accepted/dense_standard_so_accepted_qtrunc/split", "row_id", "\n\nANSWER:\n", 1),
        "mathse_bounty": ("datasets/math-se/mathse_bounty/dense_standard_mathse_bounty/split", "row_id", "\n\nANSWER:\n", 1),
        "reedsy_contest": ("datasets/creative-writing/reedsy_prompts/dense_standard/split", "id", "\n\nSTORY: ", 4)}
for task, (d, idc, sep, per) in SPEC.items():
    G = collections.defaultdict(list); n_rows = 0
    for split in ("eval", "test"):
        for k, r in enumerate(csv.DictReader(open(REPO / d / f"{split}.csv"))):
            n_rows += 1
            if sep not in r["text"]: continue
            ctx, body = r["text"].split(sep, 1); body = body.strip()
            if not body: continue
            # the context of a pair is the text in front of the separator: the question, or the contest prompt (a contest week has several prompts)
            G[(r["group"], h(ctx)[:12])].append(dict(id=r[idc], split=split, row=k, text=body[:CAP], y=int(r["judgement"]), ctx=ctx.strip()))
    cands = []
    for g, rows in G.items():
        P = [(a, b) for a in rows if a["y"] == 1 for b in rows if b["y"] == 0 and b["text"] != a["text"]]
        P.sort(key=lambda ab: h(f"{task}|{ab[0]['id']}|{ab[1]['id']}")); used = set(); k = 0
        for a, b in P:                                   # within a context no text is used twice
            if k >= per: break
            if a["id"] in used or b["id"] in used: continue
            used |= {a["id"], b["id"]}; k += 1; cands.append((g, a, b))
    cands.sort(key=lambda c: h(f"{task}|pair|{c[1]['id']}|{c[2]['id']}")); keep = cands[:N]
    with open(OUT / f"pairs_{task}.jsonl", "w") as f:
        for g, a, b in keep:
            f.write(json.dumps(dict(pid=h(f"{task}|{a['id']}|{b['id']}")[:12], task=task, group="|".join(g), context=a["ctx"],
                                    chosen={k: a[k] for k in ("id", "split", "row", "text")}, other={k: b[k] for k in ("id", "split", "row", "text")}), ensure_ascii=False) + "\n")
    L = sorted(len(a["text"]) + len(b["text"]) + len(a["ctx"]) for _, a, b in keep)
    print("%-16s held-out rows %5d, contexts %4d, contexts with both outcomes %4d, pairs available %5d, written %3d over %3d contexts; characters per pair median %d, largest %d"
          % (task, n_rows, len(G), sum(1 for r in G.values() if {x["y"] for x in r} == {0, 1}), len(cands), len(keep), len({g for g, _, _ in keep}), L[len(L) // 2], L[-1]))
