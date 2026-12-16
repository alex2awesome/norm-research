#!/usr/bin/env python3
"""Is the weaker link between the criteria score and the full model among generated drafts explained by how little the drafts of one
prompt differ on the criteria score? (2026-11-20, check for the end-game plan; CPU only, existing scores)

Composition account: a = q + e, with q the part of the criteria score that goes with the full model's score and e a part that does not,
of the same size everywhere (judge error or criterion-specific variation). Among human items q varies a lot; among one model's drafts
of one prompt it varies little. Then the within-prompt slope of z_d on a is  c * (1 - N / S),  S = within-prompt variance of a,
N = variance of e, with NO change in how q relates to the full model. It predicts that sources fall on ONE curve in S, whatever their
training; a shift account predicts that post-trained and closed-weight sources fall below pretrained sources at the same S.
Sources: the 18 pretrained / post-trained pairs under the document prompt and the closed-weight models under chat + examples (drafts
differ by sampling only). Per task and source: S, pooled within-prompt slope. Fit per task: (1) one parameter N with c fixed by the
human reference rows (S = 1, slope = b); (2) c and N free. Readout: residual of each group from the curve fitted on pretrained sources
only, and the post-trained coefficient in slope ~ 1/S + post-trained."""
import os, sys
import numpy as np
PE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, PE); os.chdir(PE)
import sizes_readout_lib as L

T = ["reedsy_contest", "so_votes", "so_accepted", "mathse_bounty", "peer_bestpaper", "patent_outcome", "hashtagwars_verdict", "bbc_mostread", "homepage_curation_storygrouped"]
P = [("llama1b__doc", "llama1b_base__doc"), ("llama3b__doc", "llama3b_base__doc"), ("llama8bi__doc", "llama8b_base__doc"), ("llama70b__doc", "llama70b_base__doc"), ("qwen3b__doc", "qwen3b_base__doc"), ("qwen7b__doc", "qwen7b_base__doc"),
     ("qwen14b__doc", "qwen14b_base__doc"), ("qwen32b__doc", "qwen32b_base__doc"), ("qwen72b__doc", "qwen72b_base__doc"), ("qwen3_4b__doc", "qwen3_4b_base__doc"), ("qwen3_8b__doc", "qwen3_8b_base__doc"), ("qwen3_14b__doc", "qwen3_14b_base__doc"),
     ("gemma1b__doc", "gemma1b_pt__doc"), ("gemma4b__doc", "gemma4b_pt__doc"), ("gemma12b__doc", "gemma12b_pt__doc"), ("gemma27b__doc", "gemma27b_pt__doc"), ("olmo7b_inst__doc", "olmo7b_base__doc"), ("olmo32b_inst__doc", "olmo32b_base__doc")]
CLOSED = ["haiku55__fs", "sonnet55__fs", "opus55__fs", "fable52__fs", "gptluna__fs", "codex__fs", "gptastra__fs"]
TAGS = tuple(f"ptx{i}" for i in range(1, 27)) + ("ptx7h",) + tuple(f"cfs{i}" for i in range(1, 9)) + tuple(L.TAGS)
GROUP = {**{po: "post" for po, _ in P}, **{pr: "pre" for _, pr in P}, **{c: "closed" for c in CLOSED}}
rows = []   # task, source, group, S_a, S_zd, slope zd on a, slope a on zd, n pools, b
for t in T:
    d = L.load(t, tags=TAGS)
    for s, g in GROUP.items():
        m = d["fam"] == s
        if m.sum() < 40: continue
        a, zd, pid = d["a"][m], d["zd"][m], d["pid"][m]; saa = szz = saz = 0.; df = 0; npool = 0
        for p in np.unique(pid):
            q = pid == p
            if q.sum() < 4: continue
            da, dz = a[q] - a[q].mean(), zd[q] - zd[q].mean(); saa += (da ** 2).sum(); szz += (dz ** 2).sum(); saz += (da * dz).sum(); df += q.sum() - 1; npool += 1
        if npool >= 10 and saa > 0: rows.append((t, s, g, saa / df, szz / df, saz / saa, saz / szz, npool, d["b"]))
G = np.array([r[2] for r in rows]); TK = np.array([r[0] for r in rows]); S, SZ, SL, SLR, B = (np.array([r[j] for r in rows], float) for j in (3, 4, 5, 6, 8))
print("%-32s %5s | within-prompt variance of a: pre post closed | slope of z_d on a: pre post closed | N (c = b) | resid from the pretrained curve: post closed | post coef in slope ~ 1/S + post" % ("task", "b"))
allres = {"post": [], "closed": []}; coefs = []
for t in T:
    k = TK == t; b = B[k][0]; f = lambda g, v: v[k & (G == g)].mean() if (k & (G == g)).any() else np.nan
    pre = k & (G == "pre"); grid = np.linspace(0, min(S[k].min() * .999, .98), 400)
    sse = [((SL[pre] - b * (1 - n / S[pre]) / (1 - n)) ** 2).sum() for n in grid]; N = grid[int(np.argmin(sse))]; pred = b * (1 - N / S) / (1 - N)
    rp, rc = (SL - pred)[k & (G == "post")], (SL - pred)[k & (G == "closed")]; allres["post"] += list(rp); allres["closed"] += list(rc)
    kk = k & (G != "closed"); X = np.column_stack([np.ones(kk.sum()), 1 / S[kk], (G[kk] == "post").astype(float)]); co = np.linalg.lstsq(X, SL[kk], rcond=None)[0]; coefs.append(co[2])
    print("%-32s %5.2f | %5.2f %5.2f %5.2f | %+5.2f %+5.2f %+5.2f | %4.2f | %+5.2f %+5.2f | %+5.2f" % (t, b, f("pre", S), f("post", S), f("closed", S), f("pre", SL), f("post", SL), f("closed", SL), N, rp.mean() if len(rp) else np.nan, rc.mean() if len(rc) else np.nan, co[2]))
rng = np.random.default_rng(0)
for g in ("post", "closed"):
    v = np.array(allres[g]); bs = [rng.choice(v, len(v)).mean() for _ in range(4000)]
    print("residual from the pretrained curve, %s: mean %+.3f [%+.3f, %+.3f], below the curve in %d of %d source-tasks" % (g, v.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), (v < 0).sum(), len(v)))
print("post-trained coefficient with 1/S controlled: mean over tasks %+.3f, negative in %d of %d tasks" % (np.mean(coefs), sum(c < 0 for c in coefs), len(coefs)))
print("all sources: Spearman of slope with S %.2f; mean slope / b: pre %.2f post %.2f closed %.2f; mean S: pre %.2f post %.2f closed %.2f" % (
    __import__("scipy.stats").stats.spearmanr(S, SL / B)[0], (SL / B)[G == "pre"].mean(), (SL / B)[G == "post"].mean(), (SL / B)[G == "closed"].mean(), S[G == "pre"].mean(), S[G == "post"].mean(), S[G == "closed"].mean()))
print("mirror (slope of a on z_d, untouched by error in a), mean: pre %+.2f post %+.2f closed %+.2f; within-prompt variance of z_d: pre %.2f post %.2f closed %.2f" % (
    SLR[G == "pre"].mean(), SLR[G == "post"].mean(), SLR[G == "closed"].mean(), SZ[G == "pre"].mean(), SZ[G == "post"].mean(), SZ[G == "closed"].mean()))
