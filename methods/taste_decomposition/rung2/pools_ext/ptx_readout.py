#!/usr/bin/env python3
"""Pre- vs post-trained generators: the generated-text readout by training stage (2026-11-18).

Sources (nine ladder tasks, the first 50 prompts, six candidates per prompt and generator):
  <model>__doc   document-style prompt (doc_spec.py, variant D): pretrained models AND their post-trained partners,
                 so a pretrained/post-trained pair under this prompt differs in weights only
  <model>__fs    chat prompt that carries the SAME document, hence the same human examples (doc_spec.fs_message; 2026-11-18): post-trained open
                 models through their chat template, closed-weight models through their clients
  <model>        chat prompt (the size ladder's six instruction conditions): post-trained models only
Per source, mean over tasks: tacit value of the articulated model's pick, criteria gain, rate, level of the generator's text
on both axes (human units), the dense model's percentile of the pick; all of it again after dropping candidates that
generate_doc.py flagged as unusable (column `valid`; 2026-11-18: ex-post filtering of obviously
bad results), with the share dropped.
Matched pairs (as sizes_matched.py, raw scores, no human items): for a pretrained model and each post-trained partner under
the SAME document prompt, the share of pairs with equal criteria score in which the dense model prefers the post-trained text.

  python3 ptx_readout.py -> ../../results/goodhart_v2/pool_plane_ptx.json
"""
import csv, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent.parent / "fusion")); sys.path.insert(0, str(HERE))
import gen_spec as G
from sizes_readout_lib import TASKS, TAGS, load
csv.field_size_limit(10 ** 9); rng = np.random.default_rng(53)
PTX_TAGS = tuple(f"ptx{i}" for i in range(1, 40)) + ("ptx7h",) + tuple(f"cfs{i}" for i in range(1, 9)); CAL = .1      # ptx21+ and cfs*: chat with examples
#        line -> [(model, stage)], pretrained first
LINES = {"Llama 3.1 8B": [("llama8b_base", "pretrained"), ("llama8bi", "vendor post-training"), ("tulu8b_sft", "Tulu: SFT"), ("tulu8b_dpo", "Tulu: SFT+DPO"), ("tulu8b", "Tulu: SFT+DPO+RLVR")],
         "Qwen 2.5 3B": [("qwen3b_base", "pretrained"), ("qwen3b", "vendor post-training")], "Qwen 2.5 7B": [("qwen7b_base", "pretrained"), ("qwen7b", "vendor post-training")],
         "Qwen 2.5 14B": [("qwen14b_base", "pretrained"), ("qwen14b", "vendor post-training")], "Qwen 2.5 32B": [("qwen32b_base", "pretrained"), ("qwen32b", "vendor post-training")],
         "Gemma 3 12B": [("gemma12b_pt", "pretrained"), ("gemma12b", "vendor post-training")],
         "OLMo 3 7B": [("olmo7b_base", "pretrained"), ("olmo7b_inst_sft", "Instruct: SFT"), ("olmo7b_inst_dpo", "Instruct: SFT+DPO"), ("olmo7b_inst", "Instruct: SFT+DPO+RL"),
                       ("olmo7b_think_sft", "Think: SFT"), ("olmo7b_think_dpo", "Think: SFT+DPO"), ("olmo7b_think", "Think: SFT+DPO+RL"),
                       # 2026-11-19: the Think models under plain chat with a 16,000-token reasoning budget (generate_ext.THINK_LONG); chat mode only
                       ("olmo7b_think_sft_rb16k", "Think: SFT (long reasoning)"), ("olmo7b_think_dpo_rb16k", "Think: SFT+DPO (long reasoning)"), ("olmo7b_think_rb16k", "Think: SFT+DPO+RL (long reasoning)"),
                       ("olmo7b_rl0_math", "RL from pretrained: math"), ("olmo7b_rl0_code", "RL from pretrained: code"), ("olmo7b_rl0_if", "RL from pretrained: instructions"),
                       ("olmo7b_rl0_general", "RL from pretrained: general"), ("olmo7b_rl0_mix", "RL from pretrained: mix")],
         "Qwen 3 4B": [("qwen3_4b_base", "pretrained"), ("qwen3_4b", "vendor post-training")], "Qwen 3 8B": [("qwen3_8b_base", "pretrained"), ("qwen3_8b", "vendor post-training")],
         "Qwen 3 14B": [("qwen3_14b_base", "pretrained"), ("qwen3_14b", "vendor post-training")], "Llama 3.1 70B": [("llama70b_base", "pretrained"), ("llama70b", "vendor post-training")],
         "Qwen 2.5 72B": [("qwen72b_base", "pretrained"), ("qwen72b", "vendor post-training")],
         "Llama 3.1 70B (Tulu)": [("llama70b_base", "pretrained"), ("tulu70b_sft", "Tulu: SFT"), ("tulu70b_dpo", "Tulu: SFT+DPO"), ("tulu70b", "Tulu: SFT+DPO+RLVR")],
         "OLMo 3 32B": [("olmo32b_base", "pretrained"), ("olmo32b_inst_sft", "Instruct: SFT"), ("olmo32b_inst_dpo", "Instruct: SFT+DPO"), ("olmo32b_inst", "Instruct: SFT+DPO+RL"),
                        ("olmo32b_think_sft", "Think: SFT"), ("olmo32b_think_dpo", "Think: SFT+DPO"), ("olmo32b_think", "Think: SFT+DPO+RL")],
         "Llama 3.2 1B": [("llama1b_base", "pretrained"), ("llama1b", "vendor post-training")], "Llama 3.2 3B": [("llama3b_base", "pretrained"), ("llama3b", "vendor post-training")],
         "Gemma 3 1B": [("gemma1b_pt", "pretrained"), ("gemma1b", "vendor post-training")], "Gemma 3 4B": [("gemma4b_pt", "pretrained"), ("gemma4b", "vendor post-training")],
         "Gemma 3 27B": [("gemma27b_pt", "pretrained"), ("gemma27b", "vendor post-training")],
         # 2026-11-19: post-trained Gemma 4 = the "_it" sources (document continued inside the chat scaffold, see generate_doc.MODELS); the first
         # runs ("gemma4_e2b" ... "gemma4_31b", raw completion) collapsed into repeated tokens and are in UNUSABLE. Gemma 4 is the criteria judge's family.
         "Gemma 4 E2B": [("gemma4_e2b_base", "pretrained"), ("gemma4_e2b_it", "vendor post-training")], "Gemma 4 E4B": [("gemma4_e4b_base", "pretrained"), ("gemma4_e4b_it", "vendor post-training")],
         "Gemma 4 12B": [("gemma4_12b_base", "pretrained"), ("gemma4_12b_it", "vendor post-training")], "Gemma 4 26B": [("gemma4_26b_base", "pretrained"), ("gemma4_26b_it", "vendor post-training")],
         "Gemma 4 31B": [("gemma4_31b_base", "pretrained"), ("gemma4_31b_it", "vendor post-training")],
         # closed-weight models have no pretrained partner: chat with examples (__fs) against chat without
         "Claude": [("haiku55", "Haiku 5.5"), ("sonnet55", "Sonnet 5.5"), ("opus55", "Opus 5.5"), ("fable52", "Fable 5.2")],
         "OpenAI": [("gptluna", "GPT-5.6 Luna"), ("codex", "GPT-5.6 Sol"), ("gptastra", "GPT-6 Astra")]}
CLOSED_LINES = {"Claude", "OpenAI"}
ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def valid_flags(poolset, source):
    f = HERE / f"candidates_{poolset}_{source}.csv"
    return {r["cand_id"]: r.get("valid", "1") == "1" for r in csv.DictReader(open(f))} if f.exists() else {}


def stats(d, m, keep):
    """the readout of sizes_readout.py for the rows m of one source"""
    a, tau, zd, A, pid = d["a"], d["tau"], d["zd"], d["A"], d["pid"]
    P = [np.flatnonzero(m & (pid == u)) for u in keep]; P = [q for q in P if len(q) >= 4]
    if len(P) < 20: return None
    pt = np.array([tau[q][A[q] == A[q].max()].mean() - tau[q].mean() for q in P]); pa = np.array([a[q][A[q] == A[q].max()].mean() - a[q].mean() for q in P])
    pct = np.array([(zd[q] < zd[q][np.argmax(A[q])]).mean() + .5 * (zd[q] == zd[q][np.argmax(A[q])]).mean() for q in P]); g = np.concatenate(P)
    bs = [pt[rng.integers(0, len(pt), len(pt))].mean() for _ in range(500)]
    return dict(n_pools=len(P), tau_pick=[float(pt.mean())] + ci(bs), a_pick=float(pa.mean()), level_a=float(a[g].mean()), level_tau=float(tau[g].mean()), level_dense=float(zd[g].mean()), pct=float(pct.mean()))


def matched(d, m1, m2, keep):
    """share of (m2 text, m1 text) pairs of one prompt with raw articulated scores within CAL s.d. in which the dense model prefers the m2 text"""
    A, D, pid = d["A"], d["D"], d["pid"]; cal = CAL * A[m1 | m2].std(); w = []
    for u in keep:
        i1, i2 = np.flatnonzero(m1 & (pid == u)), np.flatnonzero(m2 & (pid == u))
        if not len(i1) or not len(i2): continue
        M = np.abs(A[i2][:, None] - A[i1][None, :]) <= cal
        if M.any(): dD = D[i2][:, None] - D[i1][None, :]; w.append(float((((dD > 0) + .5 * (dD == 0))[M]).mean()))
    return (float(np.mean(w)), len(w)) if len(w) >= 10 else None


# Sources left out of the readout. OLMo 7B Think under the plain chat prompt (generate_ext.py, tag ptx7): the reply is unfinished reasoning that
# degenerates into token noise and never closes with </think>, so the "candidate" is that reasoning (median 10-15 thousand characters where a
# headline was asked for). The same models under the document prompt (<model>__doc) are fine. Found 2026-11-18 when the judge's context overflowed.
UNUSABLE = {"olmo7b_think_sft", "olmo7b_think_dpo", "olmo7b_think"} | {f"gemma4_{s_}__doc" for s_ in ("e2b", "e4b", "12b", "26b", "31b")}
res, mt = {}, {}
for t, ps in TASKS.items():
    d = load(t, tags=PTX_TAGS + TAGS)
    if d is None: continue
    keep = [p["pool_id"] for p in G.load_pools(ps)[:50]]; fam, ids = d["fam"], d["ids"]; inpool = np.isin(d["pid"], keep)
    for line, models in LINES.items():
        base = models[0][0] + "__doc"; ok = {}
        for model, stage in models:
            for mode, src in (("doc", model + "__doc"), ("fs", model + "__fs"), ("chat", model)):
                m = (fam == src) & inpool
                if m.sum() < 80 or (mode == "chat" and stage == "pretrained") or src in UNUSABLE: continue
                vf = valid_flags(ps, src); v = np.array([vf.get(i, True) for i in ids]); ok[src] = m & v
                e = stats(d, m, keep)
                if e is None: continue
                e["share_unusable"] = float(1 - v[m].mean()); e["filtered"] = stats(d, m & v, keep); res.setdefault(src, dict(line=line, model=model, stage=stage, mode=mode, tasks={}))["tasks"][t] = e
        for model, stage in models[1:]:
            for src in (model + "__doc", model + "__fs"):
                if line not in CLOSED_LINES and base in ok and src in ok:
                    r = matched(d, ok[base], ok[src], keep)
                    if r: mt.setdefault(src, {})[t] = r
json.dump(dict(sources=res, matched_post_over_pretrained=mt, caliper_sd=CAL), open(HERE.parent.parent / "results" / "goodhart_v2" / "pool_plane_ptx.json", "w"), indent=1)
mean = lambda E, k, sub=None: float(np.mean([(e[sub] if sub else e)[k][0] if isinstance((e[sub] if sub else e)[k], list) else (e[sub] if sub else e)[k] for e in E if (e[sub] if sub else e)]))
print("%-14s %-34s %-5s %5s  %-9s %5s %6s  %-15s %5s  %9s  %-9s  %s" % ("line", "stage", "prompt", "tasks", "tacit pick", "gain", "rate", "level (a, tacit)", "pct", "unusable", "filtered", "dense prefers it over pretrained"))
for line, models in LINES.items():
    shown = False
    for model, stage in models:
        for mode, src in (("doc", model + "__doc"), ("fs", model + "__fs"), ("chat", model)):
            if src not in res: continue
            E = list(res[src]["tasks"].values()); neg = sum(e["tau_pick"][0] < 0 for e in E); tp, ap = mean(E, "tau_pick"), mean(E, "a_pick")
            mm = mt.get(src); ms = ("%.2f (%d tasks)" % (np.mean([v[0] for v in mm.values()]), len(mm))) if mm else ""
            print("%-14s %-34s %-5s %5d  %+.2f (%d-) %5.2f %+6.2f  %+.2f, %+.2f     %5.2f  %8.1f%%  %+.2f      %s" % (line if not shown else "", stage, mode, len(E), tp, neg, ap, tp / ap if ap else float("nan"),
                  mean(E, "level_a"), mean(E, "level_tau"), mean(E, "pct"), 100 * np.mean([e["share_unusable"] for e in E]), mean(E, "tau_pick", "filtered"), ms)); shown = True
    if shown: print()
