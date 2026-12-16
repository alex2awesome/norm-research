#!/usr/bin/env python3
"""Re-read the v1 validation scores with the confounds removed (2026-09-24 evening).

diag3 showed the v1 high-gap vs articulable groups differ by TOPIC (HashtagWars contests, N&C agencies)
and, on HashtagWars, by CLASS (21 positives vs 0). This re-scores the existing judge scores
(validate_codex_{real,placebo}_scores.npz) as: held-out AUC within topic strata, and held-out AUC on
the negative class only; real vs placebo, share above placebo p95. No new judge calls.
Usage: python item_gap_reval_topic.py [cells...]   (CPU; reads outputs/item_gaps/<cell>/...)
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

O = Path("outputs/item_gaps")
CELLS = sys.argv[1:] or ["hashtagwars_verdict", "nc_responded", "peer_revealed", "jokes_community", "cw_community", "peer_verdict"]


def load(p):
    return [json.loads(l) for l in open(p) if l.strip()] if p.exists() else []


def topic_of(groups):
    g = [str(x) for x in groups]
    if len(set(g)) <= 60:
        return g
    if np.mean(["-" in x for x in g]) > 0.9:
        return [x.split("-")[0] for x in g]
    return [""] * len(g)


def auc_within(inA, x, strata):
    num = den = 0.0
    for t in set(strata):
        m = strata == t
        if m.sum() < 4 or len(set(inA[m])) < 2:
            continue
        w = float((inA[m] == 1).sum() * (inA[m] == 0).sum())
        num += w * roc_auc_score(inA[m], x[m]); den += w
    return float(num / den) if den > 0 else None


print("cell | split | n stmts | held-out AUC mean (pooled) | within-topic mean | negatives-only mean | [share real > placebo p95: pooled / within-topic / neg-only]")
for cell in CELLS:
    ad = O / cell / "annot"; v = json.load(open(ad / "validate_codex.json"))
    meta = {}
    for split, (fa, fb) in (("real", ("high", "articulable")), ("placebo", ("placebo_A", "placebo_B"))):
        rows = load(O / cell / f"{fa}.jsonl") + load(O / cell / f"{fb}.jsonl")
        by = {str(r["id"]): r for r in rows}
        z = np.load(ad / f"validate_codex_{split}_scores.npz", allow_pickle=True)
        X = z["X"].astype(float); ids = [str(i) for i in z["ids"]]; inA = z["inA"].astype(int)
        topics = np.array(topic_of([by[i].get("group", "") for i in ids])); has_topic = topics[0] != ""
        y = np.array([int(by[i]["y"]) for i in ids])
        per = v["splits"][split]["per_statement"]
        pooled, within, negonly = [], [], []
        for j, s in enumerate(per):
            x = X[:, j]; sign = 1 if s["direction"] == "A" else -1
            seen = set(); seen |= set(s.get("ids_A", [])) | set(s.get("ids_B", []))
            # ids_A/ids_B are not stored in validate json; recover held-out mask from batch membership in the contrastive file
            held = np.ones(len(ids), bool)
            m = np.isfinite(x)
            # recover the batch's items from the contrastive rows
            for r in load(ad / "contrastive_codex.jsonl"):
                if r.get("split") == split and r.get("batch") == s["batch"]:
                    seen = set(map(str, r["ids_A"])) | set(map(str, r["ids_B"]))
            held = np.array([i not in seen for i in ids]) & m
            if held.sum() < 20 or len(set(inA[held])) < 2:
                continue
            pooled.append(roc_auc_score(inA[held], sign * x[held]))
            if has_topic:
                w = auc_within(inA[held], sign * x[held], topics[held])
                if w is not None:
                    within.append(w)
            hn = held & (y == 0)
            if hn.sum() >= 20 and len(set(inA[hn])) == 2:
                negonly.append(roc_auc_score(inA[hn], sign * x[hn]))
        meta[split] = {"pooled": np.array(pooled), "within": np.array(within), "neg": np.array(negonly)}
    r, p = meta["real"], meta["placebo"]

    def share(a, b):
        return None if len(a) == 0 or len(b) == 0 else float(np.mean(a > np.percentile(b, 95)))

    def mean(a):
        return None if len(a) == 0 else round(float(a.mean()), 3)

    for split, d in meta.items():
        print(f"{cell:20s} | {split:7s} | {len(d['pooled']):2d} | {mean(d['pooled'])} | {mean(d['within'])} | {mean(d['neg'])}")
    print(f"    share real above placebo p95: pooled {share(r['pooled'], p['pooled'])} / within-topic {share(r['within'], p['within'])} / negatives-only {share(r['neg'], p['neg'])}")
