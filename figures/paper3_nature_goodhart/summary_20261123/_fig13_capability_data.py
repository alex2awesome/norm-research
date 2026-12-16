"""Data helper for fig13 panel d on a LATENT CAPABILITY axis (2026-11-28: a latent capability score on the x axis,
in the spirit of observational scaling laws, with every model that was run in d); not a figure. Reads score files, writes
_fig13_capability_data.json. The capability score itself is fitted by _fig13_capability_fit.py from public benchmark tables.

Every released model that wrote single drafts under the standard instruction conditions is one row, open and closed weights alike:
  level of a model on a task = mean over its candidate texts (a = articulated score, tau = tacit value, s.d. of the task's human reference items;
  plane of sizes_readout_lib.load), in the first 50 prompts, prompts with at least four candidates, copies of the human original dropped (the
  closed-weight models reproduce published abstracts on the best-paper task), at least MINP prompts.
  A model with two kinds of run (its size-ladder run and its single drafts in the team runs) is the mean of the two on a task: on shared tasks the two
  agree within about 0.1 s.d. (printed below as a check).
Not rows: post-training checkpoints (panel c), reasoning ladders (panel e), team outputs (panel f). Gemma 4 is the judge's family: kept apart.

Because models cover different tasks (9 to 35), the value shown for a model is its task-adjusted mean: least squares on level[model, task] =
task effect + model effect over the scored cells, reported at the mean task effect of all 35 tasks.
    python3 _fig13_capability_data.py   -> _fig13_capability_data.json
"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import _fig13_more_models_data as H
OUT = os.path.join(HERE, "_fig13_capability_data.json")
Q = ("a", "tau"); MINC = 4
# key -> label, group, line (family or vendor line), billions of parameters (None: not published), sources [(source, minimum prompts)]
M = lambda label, group, line, b, *src: dict(label=label, group=group, line=line, params_b=b, sources=list(src))
MODELS = {
    "llama1b": M("Llama 3.2 1B", "open", "Llama 3", 1, ("llama1b", 20)), "llama3b": M("Llama 3.2 3B", "open", "Llama 3", 3, ("llama3b", 20)),
    "llama8bi": M("Llama 3.1 8B", "open", "Llama 3", 8, ("llama8bi", 20)), "llama70b": M("Llama 3.1 70B", "open", "Llama 3", 70, ("llama70b", 20)),
    "qwen3b": M("Qwen 2.5 3B", "open", "Qwen 2.5", 3, ("qwen3b", 20)), "qwen7b": M("Qwen 2.5 7B", "open", "Qwen 2.5", 7, ("qwen7b", 20)),
    "qwen14b": M("Qwen 2.5 14B", "open", "Qwen 2.5", 14, ("qwen14b", 20), ("agdraft__qwen14b", 20)),
    "qwen32b": M("Qwen 2.5 32B", "open", "Qwen 2.5", 32, ("qwen32b", 20)), "qwen72b": M("Qwen 2.5 72B", "open", "Qwen 2.5", 72, ("qwen72b", 20)),
    "gemma4b": M("Gemma 3 4B", "open", "Gemma 3", 4, ("gemma4b", 20)), "gemma12b": M("Gemma 3 12B", "open", "Gemma 3", 12, ("gemma12b", 20)),
    "gemma27b": M("Gemma 3 27B", "open", "Gemma 3", 27, ("gemma27b", 20)),
    "phi4": M("Phi-4", "open", "Phi-4", 14, ("phi4", 20)),
    "tulu8b": M("Tulu 3 8B", "open", "Tulu 3", 8, ("tulu8b", 20)),      # the released (final) checkpoint in chat mode; its earlier post-training steps are panel c's
    "qwen3_4b": M("Qwen 3 4B", "open", "Qwen 3", 4, ("qwen3_4b", 20)), "qwen3_8b": M("Qwen 3 8B", "open", "Qwen 3", 8, ("qwen3_8b", 20)),
    "qwen3_14b": M("Qwen 3 14B", "open", "Qwen 3", 14, ("qwen3_14b", 20)),
    "gptoss_20b": M("gpt-oss 20B", "open", "gpt-oss", 20, ("gptoss_20b__eff_low", 8), ("agdraft__gptoss_20b_low", 8)),
    "gptoss_120b": M("gpt-oss 120B", "open", "gpt-oss", 120, ("gptoss_120b__eff_low", 8), ("agdraft__gptoss_120b_low", 8)),
    "olmo7b_inst": M("OLMo 3 7B", "open", "OLMo 3", 7, ("olmo7b_inst", 8), ("agdraft__olmo7b_inst", 8)),
    "olmo32b_inst": M("OLMo 3.1 32B", "open", "OLMo 3", 32, ("olmo32b_inst", 8), ("agdraft__olmo32b_inst", 8)),
    "gemma4_e2b": M("Gemma 4 E2B", "judge_family", "Gemma 4", 2, ("gemma4_e2b_it", 8), ("agdraft__gemma4_e2b_it", 8)),
    "gemma4_e4b": M("Gemma 4 E4B", "judge_family", "Gemma 4", 4, ("gemma4_e4b_it", 8), ("agdraft__gemma4_e4b_it", 8)),
    "gemma4_12b": M("Gemma 4 12B", "judge_family", "Gemma 4", 12, ("gemma4_12b_it", 8), ("agdraft__gemma4_12b_it", 8)),
    "gemma4_26b": M("Gemma 4 26B", "judge_family", "Gemma 4", 26, ("gemma4_26b_it", 8)),                      # no team runs
    "gemma4_31b": M("Gemma 4 31B", "judge_family", "Gemma 4", 31, ("gemma4_31b_it", 8), ("agdraft__gemma4_31b_it", 8)),
    "haiku55": M("Haiku 5.5", "closed", "Claude", None, ("haiku55", 20), ("agdraft__haiku55agent", 8)),
    "sonnet55": M("Sonnet 5.5", "closed", "Claude", None, ("sonnet55", 20), ("agdraft__sonnet55agent", 8)),
    "opus55": M("Opus 5.5", "closed", "Claude", None, ("opus55", 20), ("agdraft__opus55agent", 8)),
    "fable52": M("Fable 5.2", "closed", "Claude", None, ("fable52", 20)),
    "gpt56luna": M("GPT-5.6 Luna", "closed", "OpenAI", None, ("gptluna", 20)), "gpt56sol": M("GPT-5.6 Sol", "closed", "OpenAI", None, ("codex", 20)),
    "gpt6astra": M("GPT-6 Astra", "closed", "OpenAI", None, ("gptastra", 20)), "gpt6luna": M("GPT-6 Luna", "closed", "OpenAI", None, ("agdraft__gpt6lunaagent", 8)),
    "gpt61terra": M("GPT-6.1 Terra", "closed", "OpenAI", None, ("agdraft__gpt61terraagent", 8)),
    "gpt62sol": M("GPT-6.2 Sol", "closed", "OpenAI", None, ("agdraft__gpt62solagent", 8)),
    "gpt62astra": M("GPT-6.2 Astra", "closed", "OpenAI", None, ("agdraft__gpt62astraagent", 8)),
}
# closed-weight release lines in order of tier (the thin joining lines of the figure); open-weight families are ordered by parameters
CLOSED_LINES = {"Claude 5": ["haiku55", "sonnet55", "opus55", "fable52"], "GPT-5.6": ["gpt56luna", "gpt56sol"], "GPT-6": ["gpt6luna", "gpt6astra"], "GPT-6.1": ["gpt61terra"],
                "GPT-6.2": ["gpt62sol", "gpt62astra"]}
for _ln, _ks in CLOSED_LINES.items():
    for _i, _k in enumerate(_ks): MODELS[_k]["line"] = _ln; MODELS[_k]["rank"] = _i
for _k, _e in MODELS.items(): _e.setdefault("rank", _e["params_b"])
SMALLEST = {"haiku55", "gpt56luna", "gpt6luna"}                      # a vendor line's smallest model; open weights: 8B parameters or fewer
for k, e in MODELS.items(): e["small"] = (k in SMALLEST) if e["group"] == "closed" else e["params_b"] <= 8
MIN_TASKS = 5


def adjusted(Y):
    """Y: models x tasks with NaN for unscored cells -> model values at the mean task effect of all tasks (two-way additive least squares)"""
    nm, nt = Y.shape; ok = np.isfinite(Y); rows = np.argwhere(ok)
    A = np.zeros((len(rows) + 1, nm + nt)); b = np.zeros(len(rows) + 1)
    for i, (m, t) in enumerate(rows): A[i, m] = 1; A[i, nm + t] = 1; b[i] = Y[m, t]
    A[-1, :nm] = 1                                                    # identification: model effects sum to zero
    x = np.linalg.lstsq(A, b, rcond=None)[0]
    return x[:nm] + x[nm:].mean()


def main():
    tasks = list(H.PS); LV = {m: {} for m in MODELS}; SRCV = {}
    for t in tasks:
        D = H.load_task(t)
        for m, e in MODELS.items():
            got = []
            for src, minp in e["sources"]:
                v = D["vals"](src) or D["vals_plane"](src); P = [np.array(v[p], float) for p in v if len(v[p]) >= MINC]
                if len(P) < minp: continue
                x = np.concatenate(P); lv = [float(x[:, H.QI[q]].mean()) for q in Q]; got.append(lv + [len(P)]); SRCV.setdefault(src, {})[t] = lv
            if got: LV[m][t] = [float(np.mean([g[i] for g in got])) for i in range(2)] + [int(sum(g[2] for g in got)), len(got)]
        print("loaded", t, sum(t in LV[m] for m in MODELS), "models", flush=True)
    out = dict(tasks=tasks, task_field=H.FIELD, min_tasks=MIN_TASKS, models={}, pending={}, checks=[])
    keep_m = [m for m in MODELS if len(LV[m]) >= MIN_TASKS]
    for m in MODELS:
        if m not in keep_m: out["pending"][m] = "%d tasks scored" % len(LV[m])
    Y = {q: np.array([[LV[m][t][i] if t in LV[m] else np.nan for t in tasks] for m in keep_m]) for i, q in enumerate(Q)}
    ADJ = {q: adjusted(Y[q]) for q in Q}
    for j, m in enumerate(keep_m):
        e = MODELS[m]
        out["models"][m] = dict(label=e["label"], group=e["group"], line=e["line"], rank=e["rank"], params_b=e["params_b"], small=bool(e["small"]), sources=[s for s, _ in e["sources"]],
                                tasks=sorted(LV[m]), n_tasks=len(LV[m]), n_prompts=[min(v[2] for v in LV[m].values()), max(v[2] for v in LV[m].values())],
                                by_task={t: [round(v[0], 4), round(v[1], 4)] for t, v in LV[m].items()},
                                raw_mean={q: round(float(np.nanmean(Y[q][j])), 4) for q in Q}, adjusted={q: round(float(ADJ[q][j]), 4) for q in Q})
    # check: a model's two kinds of run on shared tasks
    for m, e in MODELS.items():
        if len(e["sources"]) == 2:
            s1, s2 = e["sources"][0][0], e["sources"][1][0]; ts = [t for t in SRCV.get(s1, {}) if t in SRCV.get(s2, {})]
            if ts:
                d = np.array([np.array(SRCV[s1][t]) - np.array(SRCV[s2][t]) for t in ts]).mean(0)
                out["checks"].append("%s: %s minus %s on %d shared tasks: articulated %+.2f, tacit %+.2f" % (e["label"], s1, s2, len(ts), d[0], d[1]))
    json.dump(out, open(OUT, "w"), indent=1); print("wrote", OUT); print(*out["checks"], sep="\n"); print("pending:", out["pending"])
    for m, e in out["models"].items(): print("%-14s %-6s tasks %2d  raw a %+.2f tau %+.2f   adjusted a %+.2f tau %+.2f" % (e["label"], e["group"], e["n_tasks"], e["raw_mean"]["a"], e["raw_mean"]["tau"], e["adjusted"]["a"], e["adjusted"]["tau"]))


if __name__ == "__main__":
    main()
