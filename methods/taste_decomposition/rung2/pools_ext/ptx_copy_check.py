#!/usr/bin/env python3
"""Pre- vs post-trained generators: do document-prompt candidates copy the human examples shown in their prompt? (2026-11-18)

The document-style prompt (doc_spec.build, variant D) shows K or 2K human items of the task as records before the open record.
For every candidate of every <model>__doc source: the examples that were in ITS prompt are rebuilt exactly as doc_spec.build
picks them, and the candidate is compared with each:
  overlap   share of the candidate's 6-word sequences that also occur in one of its examples (maximum over the examples)
  copy      overlap >= 0.25, or (headlines and tweets, too short for 6-word sequences) the same words as an example
Also, as copies_of_human_original.json for the size ladder: the same comparison against the human original of the prompt
itself (best-paper abstracts, the two headline tasks).
  python3 ptx_copy_check.py [--merge] -> copies_of_exemplars_ptx.json (candidate ids flagged), prints a table by model and prompt;
  --merge adds the flagged ids to copies_of_human_original.json (the list the readouts drop by default)
"""
import csv, glob, json, re, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent.parent / "fusion"))
import doc_spec as DS, gen_spec as G
csv.field_size_limit(10 ** 9)
norm = lambda s: re.findall(r"[a-z0-9]+", s.lower())
grams = lambda w, n=6: {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}
SHORT = {"hashtagwars_verdict", "bbc", "homepage"}; POOLSETS = ["hashtagwars_verdict", "bbc", "homepage", "patent_outcome", "so", "mathse_bounty", "peer_curation", "reedsy"]


def picked(ps, p, sample):
    """the examples of doc_spec.build(ps, p, sample, 'D'), as texts"""
    k = (2 if ps in DS.LONG else 1) * DS.K[ps]; E = [e for e in DS.exemplars(ps) if e["key"] != DS.pkey(ps, p)]
    if ps == "hashtagwars_verdict":
        by = {}; [by.setdefault(e["key"], []).append(e) for e in E]; order = sorted(by, key=lambda c: DS.h(f"{p['pool_id']}|{sample}|{c}"))
        pick = [by[c][DS.h(f"{p['pool_id']}|{sample}|{c}|{j}") % len(by[c])] for j in range((k + len(order) - 1) // max(len(order), 1)) for c in order][:k]
    else:
        pick = sorted(E, key=lambda e: DS.h(f"docspec|{ps}|{p['pool_id']}|{sample}|{e['key']}"))[:k]
    return [e["text"] for e in pick]


res, flagged = {}, {}
for ps in POOLSETS:
    pools = {p["pool_id"]: p for p in DS.pools(ps)}; gp = {p["pool_id"]: p for p in G.load_pools(ps)}; cache = {}
    # __doc: document prompt, raw completion; __fs: the same document inside one chat message (doc_spec.fs_message), same examples for the same sample index
    for f in sorted(glob.glob(str(HERE / f"candidates_{ps}_*__doc.csv")) + glob.glob(str(HERE / f"candidates_{ps}_*__fs.csv"))):
        model = Path(f).stem[len(f"candidates_{ps}_"):]
        for r in csv.DictReader(open(f)):
            if not r["text"].strip() or r["pool_id"] not in pools: continue
            s = int(r["condition"].lstrip("s")); key = (r["pool_id"], s)
            if key not in cache: cache[key] = [(norm(t), grams(norm(t))) for t in picked(ps, pools[r["pool_id"]], s)]
            w = norm(r["text"]); g = grams(w)
            ov = max((len(g & eg) / len(g) for _, eg in cache[key]), default=0.) if g else 0.
            same = any(w == ew for ew, _ in cache[key]); cp = ov >= .25 or (ps in SHORT and same)
            src = gp.get(r["pool_id"], {}).get("source"); orig = False
            if src: sw = norm(src); orig = (w == sw) if ps in SHORT else (bool(g) and len(g & grams(sw)) / len(g) >= .25)
            e = res.setdefault(model, {}).setdefault(ps, dict(n=0, ov=0., copy=0, orig=0)); e["n"] += 1; e["ov"] += ov; e["copy"] += cp; e["orig"] += orig
            if cp or orig: flagged[r["cand_id"]] = dict(poolset=ps, why="copies an example of its prompt" if cp else "reproduces the human original of its prompt", overlap=round(ov, 3))
json.dump(flagged, open(HERE / "copies_of_exemplars_ptx.json", "w"), indent=0)
STAGE = {m: st for m, (_, st) in __import__("generate_doc").MODELS.items()} if False else {}
print("%-22s %6s  %-22s %s" % ("model__prompt", "n", "copies of an example", "by prompt set: copies of an example % (reproduces the prompt's human original %)"))
for m in sorted(res):
    T = res[m]; n = sum(e["n"] for e in T.values()); c = sum(e["copy"] for e in T.values())
    print("%-22s %6d  %5.2f%% (%d)%s  %s" % (m, n, 100 * c / n, c, " " * (10 - len(str(c))), "  ".join("%s %.1f (%.1f)" % (ps[:6], 100 * T[ps]["copy"] / T[ps]["n"], 100 * T[ps]["orig"] / T[ps]["n"]) for ps in POOLSETS if ps in T)))
print(f"\nflagged candidates: {len(flagged)} -> copies_of_exemplars_ptx.json")
if "--merge" in sys.argv:  # add the flagged ids to the exclusion list the readouts drop by default (entries are only ever added)
    cp = json.load(open(HERE / "copies_of_human_original.json")); n0 = len(cp)
    for k, v in flagged.items(): cp.setdefault(k, v)
    json.dump(cp, open(HERE / "copies_of_human_original.json", "w"), indent=0); print(f"copies_of_human_original.json: {n0} -> {len(cp)} ids")

