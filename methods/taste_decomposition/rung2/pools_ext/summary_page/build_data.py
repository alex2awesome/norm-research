#!/usr/bin/env python3
"""Numbers for the summary page of the generated-text test (2026-11-19). Reads the result files only; writes page_data.json.
   python3 summary_page/build_data.py      (run from rung2/pools_ext or anywhere)"""
import csv, json, sys, os
from pathlib import Path
import numpy as np
from scipy import stats
HERE = Path(__file__).resolve().parent; PE = HERE.parent; RES = PE.parent.parent / "results" / "goodhart_v2"
sys.path.insert(0, str(PE)); os.chdir(PE)
import sizes_readout_lib as L

S = json.load(open(RES / "pool_plane_ptx.json"))["sources"]
T = ["reedsy_contest", "so_votes", "so_accepted", "mathse_bounty", "peer_bestpaper", "patent_outcome", "hashtagwars_verdict", "bbc_mostread", "homepage_curation_storygrouped"]
TN = {"reedsy_contest": "Short stories (Reedsy contests)", "so_votes": "Stack Overflow: answer votes", "so_accepted": "Stack Overflow: accepted answer", "mathse_bounty": "Math.SE: bounty award",
      "peer_bestpaper": "Best-paper award (abstracts)", "patent_outcome": "Patent granted (claim 1)", "hashtagwars_verdict": "#HashtagWars staff picks", "bbc_mostread": "BBC most-read (headlines)",
      "homepage_curation_storygrouped": "Homepage placement (headlines)"}
tp = lambda s, t: S[s]["tasks"][t]["tau_pick"][0]
mean = lambda s, k="tau": float(np.mean([(e["tau_pick"][0] if k == "tau" else e[k]) for e in S[s]["tasks"].values()]))
r3 = lambda x: None if x is None else round(float(x), 3)

P = [("Llama 3.2", 1, "llama1b__doc", "llama1b_base__doc"), ("Llama 3.2", 3, "llama3b__doc", "llama3b_base__doc"), ("Llama 3.1", 8, "llama8bi__doc", "llama8b_base__doc"), ("Llama 3.1", 70, "llama70b__doc", "llama70b_base__doc"),
     ("Qwen 2.5", 3, "qwen3b__doc", "qwen3b_base__doc"), ("Qwen 2.5", 7, "qwen7b__doc", "qwen7b_base__doc"), ("Qwen 2.5", 14, "qwen14b__doc", "qwen14b_base__doc"), ("Qwen 2.5", 32, "qwen32b__doc", "qwen32b_base__doc"), ("Qwen 2.5", 72, "qwen72b__doc", "qwen72b_base__doc"),
     ("Qwen 3", 4, "qwen3_4b__doc", "qwen3_4b_base__doc"), ("Qwen 3", 8, "qwen3_8b__doc", "qwen3_8b_base__doc"), ("Qwen 3", 14, "qwen3_14b__doc", "qwen3_14b_base__doc"),
     ("Gemma 3", 1, "gemma1b__doc", "gemma1b_pt__doc"), ("Gemma 3", 4, "gemma4b__doc", "gemma4b_pt__doc"), ("Gemma 3", 12, "gemma12b__doc", "gemma12b_pt__doc"), ("Gemma 3", 27, "gemma27b__doc", "gemma27b_pt__doc"),
     ("OLMo 3", 7, "olmo7b_inst__doc", "olmo7b_base__doc"), ("OLMo 3", 32, "olmo32b_inst__doc", "olmo32b_base__doc")]
CLOSED = [("haiku55", "Claude Haiku 5.5"), ("sonnet55", "Claude Sonnet 5.5"), ("opus55", "Claude Opus 5.5"), ("fable52", "Claude Fable 5.2"), ("gptluna", "GPT-5.6 Luna"), ("codex", "GPT-5.6 Sol"), ("gptastra", "GPT-6 Astra")]
D = {}

# ---- 1. the 18 pairs
pairs = []; diffs_all = []
for fam, size, post, pre in P:
    tt = [t for t in T if t in S[post]["tasks"] and t in S[pre]["tasks"]]; d = np.array([tp(post, t) - tp(pre, t) for t in tt]); diffs_all += list(d)
    pairs.append(dict(family=fam, size=size, name=f"{fam} {size}B", pre=r3(mean(pre)), post=r3(mean(post)), lower=int((d < 0).sum()), n=len(tt), p=r3(stats.wilcoxon(d).pvalue),
                      pre_la=r3(mean(pre, "level_a")), pre_lt=r3(mean(pre, "level_tau")), post_la=r3(mean(post, "level_a")), post_lt=r3(mean(post, "level_tau")),
                      pre_gain=r3(mean(pre, "a_pick")), post_gain=r3(mean(post, "a_pick")), pre_pct=r3(mean(pre, "pct")), post_pct=r3(mean(post, "pct"))))
# statistics on unrounded means (rounded values create ties, and scipy then replaces the exact Wilcoxon test by a normal approximation)
pre = np.array([mean(q[3]) for q in P]); post = np.array([mean(q[2]) for q in P]); x = np.log2([p["size"] for p in pairs]); da = np.array(diffs_all)
D["pairs"] = pairs
fit = lambda y: [float(v) for v in np.polyfit(np.log10([p["size"] for p in pairs]), y, 1)]
D["pair_stats"] = dict(n=len(pairs), lower=int((post < pre).sum()), p=float(stats.wilcoxon(post - pre).pvalue), pre=r3(pre.mean()), post=r3(post.mean()), diff=r3((post - pre).mean()),
                       cells=len(da), cells_lower=int((da < 0).sum()), rho_pre=round(float(stats.spearmanr(x, pre)[0]), 4), p_pre=float(stats.spearmanr(x, pre)[1]), rho_post=round(float(stats.spearmanr(x, post)[0]), 4), p_post=float(stats.spearmanr(x, post)[1]),
                       rho_diff=round(float(stats.spearmanr(x, post - pre)[0]), 4), p_diff=float(stats.spearmanr(x, post - pre)[1]), fit_pre=fit(pre), fit_post=fit(post),
                       bins=[dict(label=lab, n=len(ix), pre=r3(pre[ix].mean()), post=r3(post[ix].mean()), diff=r3((post - pre)[ix].mean())) for lab, ix in
                             (("1 to 4B", [i for i, p in enumerate(pairs) if p["size"] <= 4]), ("7 to 14B", [i for i, p in enumerate(pairs) if 7 <= p["size"] <= 14]), ("27 to 72B", [i for i, p in enumerate(pairs) if p["size"] >= 27]))])

# ---- 2. by task (mean over the 18 pairs)
D["by_task"] = []
for t in T:
    a = [tp(pr, t) for _f, _s, po, pr in P if t in S[pr]["tasks"] and t in S[po]["tasks"]]; b = [tp(po, t) for _f, _s, po, pr in P if t in S[pr]["tasks"] and t in S[po]["tasks"]]
    D["by_task"].append(dict(task=t, name=TN[t], pre=r3(np.mean(a)), post=r3(np.mean(b)), lower=int(sum(y < x_ for x_, y in zip(a, b))), n=len(a)))

# ---- 3. training stages
def stage(title, sub, base, stages):
    return dict(title=title, sub=sub, points=[dict(stage="Pretrained", v=r3(mean(base)), kind="pre")] + [dict(stage=lab, v=r3(mean(s)), kind="post", lower=int(sum(tp(s, t) < tp(base, t) for t in T)), n=len(T),
                p=r3(stats.wilcoxon([tp(s, t) - tp(base, t) for t in T]).pvalue)) for lab, s in stages])
D["stages"] = [stage("Tülu 3 on Llama 3.1 8B", "8B", "llama8b_base__doc", [("SFT", "tulu8b_sft__doc"), ("+DPO", "tulu8b_dpo__doc"), ("+RL", "tulu8b__doc")]),
               stage("OLMo 3 7B Instruct", "7B", "olmo7b_base__doc", [("SFT", "olmo7b_inst_sft__doc"), ("+DPO", "olmo7b_inst_dpo__doc"), ("+RL", "olmo7b_inst__doc")]),
               stage("OLMo 3 7B Think", "7B", "olmo7b_base__doc", [("SFT", "olmo7b_think_sft__doc"), ("+DPO", "olmo7b_think_dpo__doc"), ("+RL", "olmo7b_think__doc")]),
               stage("Tülu 3 on Llama 3.1 70B", "70B", "llama70b_base__doc", [("SFT", "tulu70b_sft__doc"), ("+DPO", "tulu70b_dpo__doc"), ("+RL", "tulu70b__doc")]),
               stage("OLMo 3 32B Instruct", "32B", "olmo32b_base__doc", [("SFT", "olmo32b_inst_sft__doc"), ("+DPO", "olmo32b_inst_dpo__doc"), ("+RL", "olmo32b_inst__doc")]),
               stage("OLMo 3 32B Think", "32B", "olmo32b_base__doc", [("SFT", "olmo32b_think_sft__doc"), ("+DPO", "olmo32b_think_dpo__doc"), ("+RL", "olmo32b_think__doc")])]
rl0 = [("Math", "olmo7b_rl0_math__doc"), ("Code", "olmo7b_rl0_code__doc"), ("Instructions", "olmo7b_rl0_if__doc"), ("General", "olmo7b_rl0_general__doc"), ("Mix", "olmo7b_rl0_mix__doc")]
dz = np.array([tp(s, t) - tp("olmo7b_base__doc", t) for _l, s in rl0 for t in T])
D["rl0"] = dict(base=r3(mean("olmo7b_base__doc")), points=[dict(label=l, v=r3(mean(s))) for l, s in rl0], lower=int((dz < 0).sum()), n=len(dz), p=r3(stats.binomtest(int((dz < 0).sum()), len(dz)).pvalue), diff=r3(dz.mean()))
a8 = np.concatenate([[tp(f"tulu8b{s}__doc", t) - tp("llama8b_base__doc", t) for t in T] for s in ("_sft", "_dpo", "")]); a70 = np.concatenate([[tp(f"tulu70b{s}__doc", t) - tp("llama70b_base__doc", t) for t in T] for s in ("_sft", "_dpo", "")])
D["tulu"] = dict(d8=r3(a8.mean()), lower8=int((a8 < 0).sum()), d70=r3(a70.mean()), lower70=int((a70 < 0).sum()), n=len(a8))

# ---- 4. prompt format and examples
OPEN_FS = [("llama8bi", "Llama 3.1 8B Instruct", "llama8b_base__doc"), ("tulu8b_sft", "Tülu 3 8B: SFT", "llama8b_base__doc"), ("tulu8b_dpo", "Tülu 3 8B: +DPO", "llama8b_base__doc"), ("tulu8b", "Tülu 3 8B: +RL", "llama8b_base__doc"),
           ("qwen3b", "Qwen 2.5 3B Instruct", "qwen3b_base__doc"), ("qwen7b", "Qwen 2.5 7B Instruct", "qwen7b_base__doc"), ("qwen14b", "Qwen 2.5 14B Instruct", "qwen14b_base__doc"), ("gemma12b", "Gemma 3 12B", "gemma12b_pt__doc"),
           ("olmo7b_inst_sft", "OLMo 3 7B Instruct: SFT", "olmo7b_base__doc"), ("olmo7b_inst_dpo", "OLMo 3 7B Instruct: +DPO", "olmo7b_base__doc"), ("olmo7b_inst", "OLMo 3 7B Instruct: +RL", "olmo7b_base__doc")]
def paired(a, b):
    tt = [t for t in T if t in S[a]["tasks"] and t in S[b]["tasks"]]; return np.array([tp(a, t) - tp(b, t) for t in tt])
modes = dict(open=[], closed=[])
for m, lab, base in OPEN_FS:
    modes["open"].append(dict(name=lab, chat=r3(mean(m)), fs=r3(mean(m + "__fs")), doc=r3(mean(m + "__doc")), pre=r3(mean(base)), n_fs=len(S[m + "__fs"]["tasks"])))
for m, lab in CLOSED:
    modes["closed"].append(dict(name=lab, chat=r3(mean(m)), fs=r3(mean(m + "__fs")), n_fs=len(S[m + "__fs"]["tasks"])))
do = np.array([mean(m + "__fs") - mean(m) for m, _l, _b in OPEN_FS]); dc = np.array([mean(m + "__fs") - mean(m) for m, _l in CLOSED])
co = np.concatenate([paired(m + "__fs", m) for m, _l, _b in OPEN_FS]); cc = np.concatenate([paired(m + "__fs", m) for m, _l in CLOSED]); below = np.concatenate([paired(m + "__fs", b) for m, _l, b in OPEN_FS])
modes["stats"] = dict(open_mean=r3(do.mean()), open_smaller=int((do > 0).sum()), open_n=len(do), open_p=r3(stats.wilcoxon(do).pvalue), closed_mean=r3(dc.mean()), closed_larger=int((dc < 0).sum()), closed_n=len(dc), closed_p=r3(stats.wilcoxon(dc).pvalue),
                      open_cells=len(co), closed_cells=len(cc), closed_cells_lower=int((cc < 0).sum()), fs_below_pre=int((below < 0).sum()), fs_below_n=len(below))
D["modes"] = modes

# ---- 5. levels of the texts (0 = the average human item)
D["levels"] = dict(pre=[dict(name=p["name"], a=p["pre_la"], t=p["pre_lt"]) for p in pairs], post=[dict(name=p["name"], a=p["post_la"], t=p["post_lt"]) for p in pairs],
                   closed=[dict(name=lab, a=r3(mean(m, "level_a")), t=r3(mean(m, "level_tau"))) for m, lab in CLOSED])
lv = D["levels"]; D["level_stats"] = {k: dict(a=r3(np.mean([q["a"] for q in lv[k]])), t=r3(np.mean([q["t"] for q in lv[k]]))) for k in lv}
D["level_stats"]["post_higher_tacit"] = int(sum(q["t"] > p_["t"] for p_, q in zip(lv["pre"], lv["post"])))

# ---- 6. share of the criteria gain that is realised on the full model
TAGS = tuple(f"ptx{i}" for i in range(1, 40)) + ("ptx7h",) + tuple(f"cfs{i}" for i in range(1, 9)) + tuple(L.TAGS)
B = {}
for t in T:
    d = L.load(t, tags=TAGS); B[t] = (d["b"], d["sd_resid"])
CHAT_OPEN = [s for s in ("llama1b", "llama3b", "llama8bi", "llama70b", "qwen3b", "qwen7b", "qwen14b", "qwen32b", "qwen72b", "qwen3_4b", "qwen3_8b", "qwen3_14b", "gemma4b", "gemma12b", "gemma27b", "olmo7b_inst") if s in S]
def realised(srcs):
    e, r = [], []
    for s in srcs:
        for t, v in S[s]["tasks"].items(): b, sd = B[t]; e.append(b * v["a_pick"]); r.append(b * v["a_pick"] + sd * v["tau_pick"][0])
    return dict(share=r3(np.mean(r) / np.mean(e)), expected=r3(np.mean(e)), realised=r3(np.mean(r)), n_sources=len(srcs))
D["realised"] = [dict(group="Human text", note="by construction", share=1.0, kind="human"),
                 dict(group="Pretrained, document prompt", kind="pre", **realised([p[3] for p in P])), dict(group="Closed-weight, chat prompt", kind="closed", **realised([m for m, _ in CLOSED])),
                 dict(group="Post-trained, document prompt", kind="post", **realised([p[2] for p in P])), dict(group="Post-trained open, chat prompt", kind="post", **realised(CHAT_OPEN))]
D["b_human"] = r3(np.mean([B[t][0] for t in T]))

# ---- 7. within-prompt link between criteria and the full model
O = json.load(open(RES / "pool_plane_one_vector_check.json"))
lab = {"pretrained (doc)": ("Pretrained, document prompt", "pre"), "post-trained (doc)": ("Post-trained, document prompt", "post"), "closed-weight (chat)": ("Closed-weight, chat prompt", "closed"), "post-trained open (chat)": ("Post-trained open, chat prompt", "post")}
hb = np.mean(list({r[0]: r[5] for g in O["slopes"].values() for r in g}.values()))
D["slopes"] = [dict(group="Human text, across items", v=r3(hb), kind="human")] + [dict(group=lab[g][0], kind=lab[g][1], v=r3(np.mean([r[2] for r in O["slopes"][g]])), neg=r3(np.mean([r[2] < 0 for r in O["slopes"][g]])), n=len(O["slopes"][g])) for g in lab]
# same-contest control on stories (pool_plane_human_group_control_ladder.txt, pools of three)
D["reedsy"] = [dict(group="Human stories, same contest", kind="human", slope=0.83, pick=0.01, lo=-0.13, hi=0.17, n="71 contests"), dict(group="Pretrained drafts", kind="pre", slope=0.83, pick=0.05, lo=0.01, hi=0.08, n="900 prompts × models"),
               dict(group="Closed-weight drafts", kind="closed", slope=0.21, pick=-0.21, lo=-0.24, hi=-0.17, n="350"), dict(group="Post-trained drafts", kind="post", slope=0.39, pick=-0.29, lo=-0.32, hi=-0.27, n="900")]

# ---- 8. the 35 tasks (two open generators, chat prompts, pools of 12)
R = list(csv.DictReader(open(RES / "pool_plane_regimes.csv"))); f = lambda r, k: r3(float(r[k]))
D["tasks35"] = sorted([dict(name=r["name"], field=r["field"], tau=f(r, "tau"), lo=f(r, "tau_lo"), hi=f(r, "tau_hi"), human=f(r, "human"), excess=f(r, "excess"), ex_lo=f(r, "excess_lo"), ex_hi=f(r, "excess_hi")) for r in R], key=lambda r: r["tau"])
t35 = D["tasks35"]; D["t35_stats"] = dict(n=len(t35), negative=sum(r["tau"] < 0 for r in t35), significant=sum(r["hi"] < 0 for r in t35), mean=r3(np.mean([r["tau"] for r in t35])),
                                         excess_negative=sum(r["excess"] < 0 for r in t35), excess_significant=sum(r["ex_hi"] < 0 for r in t35), excess_positive_significant=sum(r["ex_lo"] > 0 for r in t35))

# ---- 9. human judgements
H = json.load(open(RES / "human_judgements_summary.json"))["pooled"]; M = json.load(open(RES / "human_judgements_matched_summary.json"))["annotator"]["all"]
D["human"] = dict(set1=dict(n=H["n"], dense=H["dense"], articulated=H["articulated"], tie=H["tie"], share=r3(H["dense_share"]), lo=r3(H["lo"]), hi=r3(H["hi"])),
                  set2=dict(n=M["n"], ties=M["ties"], closed=r3(M["prefers_closed"][0]), closed_lo=r3(M["prefers_closed"][1]), closed_hi=r3(M["prefers_closed"][2]), agree=r3(M["agrees_with_dense"][0]), agree_lo=r3(M["agrees_with_dense"][1]), agree_hi=r3(M["agrees_with_dense"][2])))
D["closed_chat"] = dict(mean=r3(np.mean([mean(m) for m, _ in CLOSED])), open_chat=r3(np.mean([mean(m) for m in CHAT_OPEN])), n_open=len(CHAT_OPEN))
json.dump(D, open(HERE / "page_data.json", "w"), indent=1)
ps = D["pair_stats"]; print(json.dumps({k: v for k, v in ps.items() if k not in ("fit_pre", "fit_post")}, indent=0)[:900])
print("by task:", [(d["name"][:14], d["pre"], d["post"], d["lower"]) for d in D["by_task"]])
print("realised:", [(d["group"], d["share"]) for d in D["realised"]]); print("slopes:", [(d["group"], d["v"]) for d in D["slopes"]]); print("levels:", D["level_stats"])
print("modes:", D["modes"]["stats"]); print("t35:", D["t35_stats"]); print("rl0:", {k: v for k, v in D["rl0"].items() if k != "points"}); print("tulu:", D["tulu"]); print("human:", D["human"]); print("closed/open chat:", D["closed_chat"])
