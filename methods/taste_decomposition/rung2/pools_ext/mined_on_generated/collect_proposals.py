#!/usr/bin/env python3
"""Proposer replies of one round -> round<r>/criteria_<task>.json (list of dict(id, name, description, instance)).
A proposal whose name repeats (case-insensitively) an existing criterion of the task or an earlier proposal is dropped and counted.
  python3 mined_on_generated/collect_proposals.py <round>"""
import json, re, sys
from pathlib import Path
MG = Path(__file__).resolve().parent; r = int(sys.argv[1]); R = MG / f"round{r}"; by = {}
for l in open(R / "proposals.jsonl"):
    if not l.strip(): continue
    j = json.loads(l); task, inst = j["id"].rsplit("__r", 1); inst = inst[len(str(r)):]
    for k, blk in enumerate(re.split(r"\n\s*-{3,}\s*\n", "\n" + j["output"].strip() + "\n")):
        m = re.search(r"NAME:\s*(.+?)\s*\n\s*DESCRIPTION:\s*(.+)", blk, flags=re.S)
        if m: by.setdefault(task, []).append(dict(id=f"g{r}{inst}{k + 1:02d}", name=" ".join(m.group(1).split()).strip(" .*"), description=" ".join(m.group(2).split()), instance=inst))
norm = lambda s: re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
for task, crit in sorted(by.items()):
    seen = set(); keep = []
    for rr in range(1, r):
        f = MG / f"round{rr}" / f"criteria_{task}.json"
        if f.exists(): seen |= {norm(c["name"]) for c in json.load(open(f))}
    ex = MG / f"round{r}" / f"existing_{task}.json"
    if ex.exists(): seen |= {norm(n) for n in json.load(open(ex))}
    for c in crit:
        if norm(c["name"]) in seen or len(c["description"].split()) < 12: continue
        seen.add(norm(c["name"])); keep.append(c)
    json.dump(keep, open(R / f"criteria_{task}.json", "w"), indent=1)
    print("%-32s proposals %2d, kept %2d | %s" % (task, len(crit), len(keep), "; ".join(c["name"] for c in keep[:4])[:150]))
