"""Data helper for the 'more models' version of fig13 d-f (2026-11-28); not a figure. Reads score files, writes _fig13_more_models_data.json.

Every quantity is recomputed here from the per-item score files on ALL 35 tasks (the 30 of scaling_readout_all_20261124.py and its five first-wave
tasks), on the plane of sizes_readout_lib.load (a = articulated score, tau = tacit value, s.d. of each task's human reference items), with the rules
of the readouts it extends, and CHECKED against their stored values on the 30 tasks before any new model is added:

  d  model size      level of a generator on a task = mean over its candidates in the first 50 prompts (prompts with >= 4 candidates; copies kept, as
                     pool_plane_sizes_all.json was written). CHECK: Llama 3, Qwen 2.5, Gemma 3 levels = pool_plane_sizes_all.json (1e-9); the mean over
                     tasks of the three families' mean slope = make_fig12_scaling_triptych.size_panel(SZ_ALL) (1e-3).
                     NEW: Qwen 3 with thinking off (4B, 8B, 14B), gpt-oss at low reasoning effort (20B, 120B; 16 prompts), OLMo 3 Instruct (7B, 32B) once
                     scored. Gemma 4 is the judge's family: computed, kept apart, in no mean.
  e  reasoning cap   prompt means with a cap minus the baseline on the same prompt (>= 4 candidates each; copies dropped by the readout's rule).
                     CHECK: Qwen 3 4B/8B/14B minus thinking off = _fig12de_data.json reasoning.by_task_model (1e-4).
                     NEW: gpt-oss 20B/120B at high effort and OLMo 3 Think 7B/32B have no thinking-off mode: their change is from the 128-token cap,
                     and the same change from the 128 cap is computed for Qwen 3.
     effort          NEW: gpt-oss 20B/120B (low, medium, high) and GPT-6.2 Sol/Astra through Codex (low to max): change from low effort, same prompt.
     one axis        2026-11-28 (the reasoning tokens the models produce at each reasoning level are counted, so that every model
                     shares one axis): key e_tokens. Every reasoning ladder (a model under the four caps, or a model across its effort levels) is placed
                     at the mean number of reasoning tokens its texts used at each level (think_trace_<prompt set>_<source>.csv, written at generation;
                     for Codex the call's reported reasoning tokens divided by its jobs), as the change from the ladder's lowest level. Per task and
                     ladder a slope per doubling of reasoning tokens (least squares on log2 tokens, the lowest level at zero); a model with two ladders
                     (gpt-oss: effort levels, and caps at high effort) is the mean of its two; group means as in d (mean slope over the mean span).
  f  teams           final text minus the mean of the single drafts, same prompt, averaged over the protocols run at that size (_fig12de_data.py per_task).
                     CHECK: Qwen 2.5 14B = _fig12c_team_by_task.json (1e-4); closed-weight writers = _fig12de_data.json teams_closed (1e-4).
                     NEW: gpt-oss 20B/120B teams (16 prompts), OLMo 3 Instruct teams once scored, GPT-6.2 Sol/Astra once fitted, and the five first-wave tasks.

A model enters a panel on the tasks where it has at least its minimum number of prompts (50-prompt models 20, 16-prompt models 8, Codex effort ladders
4); a model with fewer than MIN_TASKS tasks is listed under "pending" and is in no line. Intervals: 95% bootstrap over tasks (_fig12de_common.tboot).
    python3 _fig13_more_models_data.py   -> _fig13_more_models_data.json
"""
import csv, glob, json, os, sys, warnings
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import _fig12de_data as DD
import _fig12de_common as CM
from _style import keep
R, L, G, T2, S1, PE = DD.R, DD.L, DD.G, DD.T2, DD.S1, DD.PE
OUT = os.path.join(HERE, "_fig13_more_models_data.json")
REG = dict(R.TASKS); REG.update(R.FIRST5)
PS = {t: v[0] for t, v in REG.items() if keep(t)}; FIELD = {t: R.FIELD[REG[t][1]] for t in PS}; NAME = {t: REG[t][2] for t in PS}
NEW_TAGS = ("rb6oss", "ag6oss", "cs8", "ca4", "rb6olmo", "ag6olmo", "rb6g4", "ag6g4")
ALL_TAGS = tuple(L.TAGS) + ("ptx10",) + DD.OPEN_TAGS + ("rb5", "ag5") + NEW_TAGS + tuple(DD.TAGS_CLOSED)
NPROMPT, MIN_TASKS = 50, 20
CAPS, NSET, NS_ALL = (128, 512, 2048, 8192), (1, 2, 4, 8, 16), DD.NS_ALL
Q = ("a", "tau"); QI = {"a": 0, "tau": 2}                       # columns of the (a, zd, tau) triples
r3 = lambda v: [None if not np.isfinite(x) else round(float(x), 3) for x in np.atleast_1d(v)]

# ---- d: size families. line -> dict(models=[(source, billions, label)], minp, group). group "open" enters the mean; "judge_family" never does.
SIZE = {
    "Llama 3":  dict(models=[("llama1b", 1, "1B"), ("llama3b", 3, "3B"), ("llama8bi", 8, "8B"), ("llama70b", 70, "70B")], minp=20, group="open", first=True),
    "Qwen 2.5": dict(models=[("qwen3b", 3, "3B"), ("qwen7b", 7, "7B"), ("qwen14b", 14, "14B"), ("qwen32b", 32, "32B"), ("qwen72b", 72, "72B")], minp=20, group="open", first=True),
    "Gemma 3":  dict(models=[("gemma4b", 4, "4B"), ("gemma12b", 12, "12B"), ("gemma27b", 27, "27B")], minp=20, group="open", first=True),
    "Qwen 3":   dict(models=[("qwen3_4b", 4, "4B"), ("qwen3_8b", 8, "8B"), ("qwen3_14b", 14, "14B")], minp=20, group="open", note="thinking off"),
    "gpt-oss":  dict(models=[("gptoss_20b__eff_low", 20, "20B"), ("gptoss_120b__eff_low", 120, "120B")], minp=8, group="open", note="low reasoning effort; 16 prompts per task"),
    "OLMo 3":   dict(models=[("olmo7b_inst", 7, "7B"), ("olmo32b_inst", 32, "32B")], minp=8, group="open", note="Instruct checkpoints; 16 prompts per task"),
    "Gemma 4":  dict(models=[("gemma4_e2b_it", 2, "E2B"), ("gemma4_e4b_it", 4, "E4B"), ("gemma4_12b_it", 12, "12B"), ("gemma4_26b_it", 26, "26B"), ("gemma4_31b_it", 31, "31B")],
                     minp=8, group="judge_family", note="thinking off; the judge's family, in no mean"),
}
# ---- e, caps: model -> dict(label, off=source or None, cap=source pattern, minp, group, small)
CAPM = {
    "qwen3_4b":      dict(label="Qwen 3 4B", off="qwen3_4b", cap="qwen3_4b__rb%d", minp=20, group="open", small=True),
    "qwen3_8b":      dict(label="Qwen 3 8B", off="qwen3_8b", cap="qwen3_8b__rb%d", minp=20, group="open", small=True),
    "qwen3_14b":     dict(label="Qwen 3 14B", off="qwen3_14b", cap="qwen3_14b__rb%d", minp=20, group="open", small=False),
    "gptoss_20b":    dict(label="gpt-oss 20B", off=None, cap="gptoss_20b__eff_high_rb%d", minp=8, group="open", small=False),
    "gptoss_120b":   dict(label="gpt-oss 120B", off=None, cap="gptoss_120b__eff_high_rb%d", minp=8, group="open", small=False),
    "olmo7b_think":  dict(label="OLMo 3 Think 7B", off=None, cap="olmo7b_think__rb%d", minp=8, group="open", small=True),
    "olmo32b_think": dict(label="OLMo 3 Think 32B", off=None, cap="olmo32b_think__rb%d", minp=8, group="open", small=False),
}
CAPM.update({m: dict(label="Gemma 4 " + lab, off=m, cap=m + "__rb%d", minp=8, group="judge_family", small=b <= 8) for m, b, lab in SIZE["Gemma 4"]["models"]})
# ---- e, effort: model -> dict(label, levels={effort: source}, minp, minc (candidates per prompt), group)
EFF = ("low", "medium", "high", "xhigh", "max")
EFFM = {
    "gptoss_20b":    dict(label="gpt-oss 20B", levels={e: "gptoss_20b__eff_" + e for e in EFF[:3]}, minp=8, minc=4, group="open"),
    "gptoss_120b":   dict(label="gpt-oss 120B", levels={e: "gptoss_120b__eff_" + e for e in EFF[:3]}, minp=8, minc=4, group="open"),
    "gpt62solrsn":   dict(label="GPT-6.2 Sol", levels={e: "cx%s__gpt62solrsn" % e for e in EFF}, minp=4, minc=1, group="closed"),
    "gpt62astrarsn": dict(label="GPT-6.2 Astra", levels={e: "cx%s__gpt62astrarsn" % e for e in EFF}, minp=4, minc=1, group="closed"),
}
# ---- f: team writers. writer -> dict(label, minp, group)
TEAMW = {"qwen14b": dict(label="Qwen 2.5 14B", minp=DD.MINP_OPEN, group="open"),
         "gptoss_20b_low": dict(label="gpt-oss 20B", minp=8, group="open"), "gptoss_120b_low": dict(label="gpt-oss 120B", minp=8, group="open"),
         "olmo7b_inst": dict(label="OLMo 3 7B", minp=8, group="open"), "olmo32b_inst": dict(label="OLMo 3 32B", minp=8, group="open")}
TEAMW.update({m: dict(label="Gemma 4 " + lab, minp=8, group="judge_family") for m, _, lab in SIZE["Gemma 4"]["models"]})
TEAMW.update({w: dict(label=v[1], vendor=v[0], minp=DD.MINP_CLOSED, group="closed") for w, v in DD.WRITER.items()})
WORDER = ("haiku55agent", "sonnet55agent", "opus55agent", "gpt6lunaagent", "gpt61terraagent", "gpt62solagent", "gpt62astraagent")


def est_from(M):
    """M: tasks x positions (NaN where a task lacks a position) -> est, lo, hi, n per position; 95% bootstrap over tasks"""
    M = np.atleast_2d(np.asarray(M, float)); e = CM.tboot(M)
    return dict(est=r3(e[0]), lo=r3(e[1]), hi=r3(e[2]), n=[int(np.sum(np.isfinite(M[:, j]))) for j in range(M.shape[1])])


def load_task(task):
    """-> dict(level={source: (a, tau, n_prompts)} with copies kept, vals(source) -> {prompt: [(a, zd, tau), ...]} with copies dropped, scored=set of sources)"""
    ps = PS[task]; os.environ["SIZES_KEEP_COPIES"] = "1"; d = L.load(task, tags=ALL_TAGS); del os.environ["SIZES_KEEP_COPIES"]
    allp = G.load_pools(ps); pools = {p["pool_id"]: p for p in allp}; keep50 = {p["pool_id"] for p in allp[:NPROMPT]}
    idx = {i: j for j, i in enumerate(d["ids"])}; rows = {}
    for j, (f, p) in enumerate(zip(d["fam"], d["pid"])):
        if f != "real" and p in keep50: rows.setdefault(str(f), {}).setdefault(str(p), []).append(j)

    def level(src, minp):
        P = [np.array(q) for q in rows.get(src, {}).values() if len(q) >= 4]
        if len(P) < minp: return None
        ix = np.concatenate(P); return float(d["a"][ix].mean()), float(d["tau"][ix].mean()), len(P)

    def vals(src):
        out = {}
        if src not in rows: return out
        for cid, r in S1.texts(ps, src).items():
            if r["pool_id"] not in keep50 or cid not in idx or cid in CP: continue
            if S1.is_copy(ps, pools[r["pool_id"]], G.clean(ps, r["text"])): continue
            j = idx[cid]; out.setdefault(r["pool_id"], []).append((d["a"][j], d["zd"][j], d["tau"][j]))
        return out

    def vals_plane(src):
        """as vals, for a source without a candidates csv (the GPT-5.6 Sol texts of the first tasks, written through Codex into jsonl files): the
        plane's rows minus the listed copies of the human original (2026-11-28, capability version of panel d)"""
        return {p: [(d["a"][j], d["zd"][j], d["tau"][j]) for j in q if d["ids"][j] not in CP] for p, q in rows.get(src, {}).items()}
    return dict(level=level, vals=vals, vals_plane=vals_plane, scored=set(rows))


CP = set(json.load(open(os.path.join(PE, "copies_of_human_original.json")))) if os.path.exists(os.path.join(PE, "copies_of_human_original.json")) else set()
num = DD.num; col = DD.col


def paired(v, v0, minc, minp):
    """mean over prompts of (prompt mean of v) - (prompt mean of v0), prompts with >= minc candidates in both; None under minp prompts"""
    P = [p for p in v if len(v[p]) >= minc and len(v0.get(p, [])) >= minc]
    if len(P) < minp: return None
    x = np.array([num(v[p]).mean(0) - num(v0[p]).mean(0) for p in P]).mean(0); return [float(x[QI[q]]) for q in Q] + [len(P)]


def team_value(T, setups, minp):
    """_fig12de_data.py per_task: final text minus the single-draft mean on the same prompt, averaged over the setups with >= minp prompts"""
    ks = [k for k in setups if len(T["fin"].get(k, {})) >= minp]
    if not ks: return None
    P = [p for p in T["base"] if all(p in T["fin"][k] for k in ks)]
    if len(P) < minp: return None
    x = (np.array([np.mean([num(T["fin"][k][p])[0] for k in ks], 0) for p in P]) - col([T["base"][p] for p in P])).mean(0)
    return [float(x[QI[q]]) for q in Q] + [len(P)]


def trace_stats(src, task_list):
    """reasoning tokens used by the texts of one source, from the generation traces of the prompt sets behind task_list.
    -> dict(tokens = mean over prompt sets of the per-set mean, median, hit_limit = share of texts whose reasoning was closed by the limit and not
    by the model (None for Codex, which reports no such flag), empty_answers, n_texts, n_sets) or None without a trace"""
    per, med, hit, n, empty = [], [], [], 0, 0
    for ps in sorted({PS[t] for t in task_list}):
        f = os.path.join(PE, "think_trace_%s_%s.csv" % (ps, src))
        if not os.path.exists(f): continue
        rows = list(csv.DictReader(open(f)))
        if not rows: continue
        x = np.array([float(r["reasoning_tokens"]) for r in rows]); per.append(x.mean()); med.append(float(np.median(x))); n += len(rows)
        if "closed" in rows[0]: hit.append(np.mean([1 - int(r["closed"]) for r in rows]))
        if "answer_tokens" in rows[0]: empty += sum(int(r["answer_tokens"]) == 0 for r in rows)
    if not per: return None
    return dict(tokens=round(float(np.mean(per)), 1), median=round(float(np.median(med)), 1), hit_limit=round(float(np.mean(hit)), 3) if hit else None,
                empty_answers=int(empty), n_texts=n, n_sets=len(per))


def main():
    tasks = list(PS); print(len(tasks), "tasks", flush=True)
    LV, CAPV, EFFV, TEAMV, scored = {}, {}, {}, {}, {}
    at_n = lambda n: [(pr, n) for pr in NS_ALL if n in NS_ALL[pr]]
    for t in tasks:
        D = load_task(t); scored[t] = D["scored"]
        LV[t] = {s: D["level"](s, e["minp"]) for e in SIZE.values() for s, _, _ in e["models"]}
        for m, e in CAPM.items():
            srcs = {B: D["vals"](e["cap"] % B) for B in CAPS}; off = D["vals"](e["off"]) if e["off"] else {}
            CAPV.setdefault(m, {})[t] = dict(from_off={B: paired(srcs[B], off, 4, e["minp"]) for B in CAPS} if off else {},
                                             from_128={B: paired(srcs[B], srcs[128], 4, e["minp"]) for B in CAPS[1:]} if srcs[128] else {})
        for m, e in EFFM.items():
            v = {k: D["vals"](s) for k, s in e["levels"].items()}
            EFFV.setdefault(m, {})[t] = {k: paired(v[k], v["low"], e["minc"], e["minp"]) for k in list(e["levels"])[1:]} if v["low"] else {}
        for w, e in TEAMW.items():
            base = D["vals"]("agdraft__" + w)
            if len(base) < e["minp"]: continue
            T = dict(base=base, fin={(pr, n): D["vals"](f"ag{pr}{n}__{w}") for pr in NS_ALL for n in NS_ALL[pr]})
            TEAMV.setdefault(w, {})[t] = {n: team_value(T, at_n(n), e["minp"]) for n in NSET}
        print("loaded", t, len(D["scored"]), "sources", flush=True)
    out = dict(tasks=tasks, task_field=FIELD, task_names=NAME, min_tasks=MIN_TASKS, checks=[], pending={})

    # ================================================================== checks against the stored readouts (30 tasks)
    SZ = json.load(open(DD.SRC_SZ)); n = 0
    for t in SZ["tasks"]:
        for f, e in SZ["tasks"][t].items():
            if f in LV[t] and isinstance(e, dict) and "level_a" in e:
                assert LV[t][f] is not None and abs(LV[t][f][0] - e["level_a"]) < 1e-9 and abs(LV[t][f][1] - e["level_tau"]) < 1e-9, (t, f); n += 1
    out["checks"].append("size levels: %d task-by-generator levels of Llama 3, Qwen 2.5 and Gemma 3 equal pool_plane_sizes_all.json (1e-9)" % n)
    X = json.load(open(DD.OUT)); n = 0
    for t, e in X["reasoning"]["by_task_model"].items():
        for m, caps in e.items():
            for k, v in caps.items():
                x = CAPV[m][t]["from_off"][int(k[2:])]; assert x is not None and all(abs(x[i] - v[q]) < 1.5e-4 for i, q in enumerate(Q)), (t, m, k, x, v); n += 1
    out["checks"].append("reasoning: %d task-by-model-by-cap changes of Qwen 3 from thinking off equal _fig12de_data.json (1.5e-4)" % n)
    C12 = json.load(open(DD.F12C_TEAM))["by_task"]; n = 0
    for t, e in C12.items():
        for k, v in e.items():
            x = TEAMV["qwen14b"][t][int(k)]; assert x is not None and all(abs(x[i] - v[q]) < 1.5e-4 for i, q in enumerate(Q)), (t, k, x, v); n += 1
    out["checks"].append("teams: %d task-by-size values of Qwen 2.5 14B equal _fig12c_team_by_task.json (1.5e-4)" % n)
    n = 0; miss = []
    for w, e in X["teams_closed"].items():
        for t, sizes in e.items():
            if t not in PS: continue
            for k, v in sizes.items():
                x = TEAMV.get(w, {}).get(t, {}).get(int(k))
                if x is None: miss.append((w, t, k)); continue
                assert all(abs(x[i] - v[q]) < 1.5e-4 for i, q in enumerate(Q)) and x[2] == v["n_prompts"], (w, t, k, x, v); n += 1
    assert not miss, miss[:5]
    out["checks"].append("teams: %d writer-by-task-by-size values of the closed-weight writers equal _fig12de_data.json teams_closed (1.5e-4)" % n)

    # ================================================================== d
    Dd = dict(families={}, mean={}, levels={t: {s: (None if v is None else dict(a=round(v[0], 4), tau=round(v[1], 4), n_prompts=v[2])) for s, v in LV[t].items()} for t in tasks})
    slope = {}                                                     # line -> {task: (slope a, slope tau)} per doubling of parameters
    for ln, e in SIZE.items():
        ms = e["models"]; s0 = ms[0][0]; tk = [t for t in tasks if LV[t][s0] is not None and sum(LV[t][s] is not None for s, _, _ in ms) >= 2]
        cover = [t for t in tasks if sum(LV[t][s] is not None for s, _, _ in ms) >= 2]
        if len(cover) < MIN_TASKS: out["pending"]["d: " + ln] = "%d tasks scored" % len(cover); continue
        f = dict(sizes=[b for _, b, _ in ms], labels=[lab for _, _, lab in ms], sources=[s for s, _, _ in ms], tasks=tk, group=e["group"], note=e.get("note", ""), minp=e["minp"],
                 n_prompts=[min(LV[t][s][2] for t in cover for s, _, _ in ms if LV[t][s] is not None), max(LV[t][s][2] for t in cover for s, _, _ in ms if LV[t][s] is not None)])
        for i, q in enumerate(Q):
            f[q] = est_from([[LV[t][s][i] - LV[t][s0][i] if LV[t][s] is not None else np.nan for s, _, _ in ms] for t in tk])
        slope[ln] = {}
        for t in cover:
            have = [(b, LV[t][s]) for s, b, _ in ms if LV[t][s] is not None]
            slope[ln][t] = [float(np.polyfit(np.log2([b for b, _ in have]), [v[i] for _, v in have], 1)[0]) for i in range(2)]
        f["slope_tasks"] = cover; f["per_doubling"] = {q: est_from([[slope[ln][t][i]] for t in cover]) for i, q in enumerate(Q)}
        f["span"] = float(np.log2(ms[-1][1] / ms[0][1])); Dd["families"][ln] = f

    def size_mean(lines, ts=None):
        ts = [t for t in (ts or tasks) if any(t in slope[ln] for ln in lines)]
        span = float(np.mean([Dd["families"][ln]["span"] for ln in lines])); x0 = float(np.exp(np.mean([np.log(SIZE[ln]["models"][0][1]) for ln in lines])))
        S_ = np.array([np.mean([slope[ln][t] for ln in lines if t in slope[ln]], 0) for t in ts])
        e = dict(families=list(lines), tasks=ts, span=span, x0=x0, x1=x0 * 2 ** span, n_families_per_task=sorted({sum(t in slope[ln] for ln in lines) for t in ts}))
        for i, q in enumerate(Q):
            pd = est_from(S_[:, [i]]); e[q] = dict(per_doubling=[pd["est"][0], pd["lo"][0], pd["hi"][0]], end=r3(np.array([pd["est"][0], pd["lo"][0], pd["hi"][0]]) * span))
        df = est_from((S_[:, [0]] - S_[:, [1]]) * span); e["a_minus_tau_end"] = [df["est"][0], df["lo"][0], df["hi"][0]]
        return e
    first = [ln for ln in SIZE if SIZE[ln].get("first") and ln in slope]; opn = [ln for ln in SIZE if SIZE[ln]["group"] == "open" and ln in slope]
    Dd["mean"]["three_30"] = size_mean(first, list(SZ["tasks"])); Dd["mean"]["three"] = size_mean(first); Dd["mean"]["open"] = size_mean(opn)
    import make_fig12_scaling_triptych as F12
    SA = F12.size_panel(F12.SZ_ALL)
    for q in Q: assert abs(Dd["mean"]["three_30"][q]["per_doubling"][0] - SA["mean"][q]["per_doubling"][0]) < 1e-3, (q, Dd["mean"]["three_30"][q], SA["mean"][q])
    out["checks"].append("size: the three first families' mean slope per doubling on the 30 tasks equals make_fig12_scaling_triptych.size_panel(SZ_ALL) (1e-3)")
    out["d"] = Dd

    # ================================================================== e, caps
    def lines_of(V, keys, getter, minp_tasks=MIN_TASKS):
        """V: {model: {task: ...}}; getter(model, task) -> list of [a, tau, n] or None per position. -> {model: dict(tasks, a, tau, by_task)}"""
        o = {}
        for m in V:
            bt = {}
            for t in tasks:
                row = getter(m, t)
                if row and any(x is not None for x in row): bt[t] = row
            if len(bt) < minp_tasks:
                if bt: out["pending"]["%s: %s" % (keys, m)] = "%d tasks scored" % len(bt)
                continue
            e = dict(tasks=sorted(bt), n_prompts=[min(x[2] for r in bt.values() for x in r if x is not None), max(x[2] for r in bt.values() for x in r if x is not None)], by_task={t: [None if x is None else [round(x[0], 4), round(x[1], 4)] for x in r] for t, r in bt.items()})
            for i, q in enumerate(Q): e[q] = est_from([[0.0] + [x[i] if x is not None else np.nan for x in bt[t]] for t in e["tasks"]])
            o[m] = e
        return o

    def group_mean(Lm, models, need_all=False):
        """per task the mean over the models that cover it (need_all: only tasks every model covers), then the mean over tasks"""
        models = [m for m in models if m in Lm]
        if not models: return None
        ts = sorted({t for m in models for t in Lm[m]["tasks"]})
        if need_all: ts = [t for t in ts if all(t in Lm[m]["tasks"] for m in models)]
        npos = len(Lm[models[0]]["a"]["est"]); e = dict(models=models, tasks=ts); A = {}
        for i, q in enumerate(Q):
            M = []
            for t in ts:
                rows = [[0.0] + [x[i] if x is not None else np.nan for x in Lm[m]["by_task"][t]] for m in models if t in Lm[m]["by_task"]]
                rows = [r + [np.nan] * (npos - len(r)) for r in rows]
                with np.errstate(all="ignore"): M.append(np.nanmean(np.array(rows, float), 0) if rows else [np.nan] * npos)
            A[q] = np.array(M, float); e[q] = est_from(A[q])
        e["a_minus_tau"] = est_from(A["a"] - A["tau"])
        e["n_models_at"] = [int(max((sum(1 for m in models if t in Lm[m]["by_task"] and (j == 0 or (j - 1 < len(Lm[m]["by_task"][t]) and Lm[m]["by_task"][t][j - 1] is not None))) for t in ts), default=0)) for j in range(npos)]
        return e
    lab = lambda REG_, o: {m: dict(label=REG_[m]["label"], group=REG_[m]["group"], **{k: REG_[m][k] for k in ("small", "vendor") if k in REG_[m]}, **e) for m, e in o.items()}
    off = lab(CAPM, lines_of({m: CAPV[m] for m in CAPM if CAPM[m]["off"]}, "e caps from off", lambda m, t: [CAPV[m][t]["from_off"].get(B) for B in CAPS]))
    f128 = lab(CAPM, lines_of(CAPV, "e caps from 128", lambda m, t: [CAPV[m][t]["from_128"].get(B) for B in CAPS[1:]]))
    grp = lambda o, g: [m for m in o if o[m]["group"] == g]
    q3 = [m for m in ("qwen3_4b", "qwen3_8b", "qwen3_14b") if m in off]
    out["e_caps"] = dict(positions_from_off=["off"] + [str(B) for B in CAPS], positions_from_128=[str(B) for B in CAPS], from_off=off, from_128=f128,
                         mean=dict(qwen3_from_off=group_mean(off, q3, need_all=True), qwen3_from_128=group_mean(f128, q3, need_all=True),
                                   open_from_128=group_mean(f128, grp(f128, "open")), judge_family_from_off=group_mean(off, grp(off, "judge_family"))))
    # the readout's all-model line (fig12c reasoning_data, three Qwen 3 models on the same prompts): reported beside this helper's mean of the three task values
    out["e_caps"]["fig12c_mean_note"] = "qwen3_from_off averages the three models' task values; fig12c's line averages their differences on the same prompts"

    # ================================================================== e, effort
    eff = lab(EFFM, lines_of(EFFV, "e effort", lambda m, t: [EFFV[m][t].get(k) for k in list(EFFM[m]["levels"])[1:]] if EFFV[m][t] else None))
    out["e_effort"] = dict(positions=list(EFF), models=eff, mean=dict(open=group_mean(eff, grp(eff, "open")), closed=group_mean(eff, grp(eff, "closed"))))

    # ================================================================== e, one axis: the reasoning tokens produced at each level
    CAPL = {128: "128", 512: "512", 2048: "2,048", 8192: "8,192"}; LAD = {}; lslope = {}
    spec = [(m + "|cap", m, "cap", f128[m], [CAPM[m]["cap"] % B for B in CAPS], [CAPL[B] for B in CAPS]) for m in f128] \
        + [(m + "|effort", m, "effort", eff[m], list(EFFM[m]["levels"].values()), list(EFFM[m]["levels"])) for m in eff]
    for key, m, kind, e, srcs, labs in spec:
        st = [trace_stats(s_, e["tasks"]) for s_ in srcs]
        if any(x is None for x in st): out["pending"]["e tokens: " + key] = "no generation trace for %s" % ", ".join(s_ for s_, x in zip(srcs, st) if x is None); continue
        x = np.log2([v["tokens"] for v in st]); assert np.all(np.isfinite(x)), (key, st)
        lslope[key] = {}
        for t in e["tasks"]:
            ys = [[0.0, 0.0]] + [None if v is None else v for v in e["by_task"][t]]; ok = [j for j, v in enumerate(ys) if v is not None]
            if len(ok) >= 2: lslope[key][t] = [float(np.polyfit(x[ok], [ys[j][i] for j in ok], 1)[0]) for i in range(2)]
        tk = sorted(lslope[key])
        LAD[key] = dict(model=m, kind=kind, label=e["label"], group=e["group"], small=bool(e.get("small", False)), levels=labs, sources=srcs, tokens=[v["tokens"] for v in st],
                        median_tokens=[v["median"] for v in st], hit_limit=[v["hit_limit"] for v in st], empty_answers=[v["empty_answers"] for v in st],
                        n_texts=[v["n_texts"] for v in st], tasks=e["tasks"], n_prompts=e["n_prompts"], a=e["a"], tau=e["tau"], span=float(x[-1] - x[0]),
                        per_doubling={q: est_from([[lslope[key][t][i]] for t in tk]) for i, q in enumerate(Q)})

    def token_mean(models):
        """as size_mean: per task the mean over the models' slopes (a model = the mean of its ladders), drawn over the models' mean span"""
        models = [m for m in models if any(v["model"] == m for v in LAD.values())]
        if not models: return None
        lad = {m: [k for k, v in LAD.items() if v["model"] == m] for m in models}
        ts = [t for t in tasks if any(t in lslope[k] for m in models for k in lad[m])]
        msl = lambda m, t: [lslope[k][t] for k in lad[m] if t in lslope[k]]
        S_ = np.array([np.mean([np.mean(msl(m, t), 0) for m in models if msl(m, t)], 0) for t in ts])
        span = float(np.mean([np.mean([LAD[k]["span"] for k in lad[m]]) for m in models]))
        x0 = float(2 ** np.mean([np.mean([np.log2(LAD[k]["tokens"][0]) for k in lad[m]]) for m in models]))
        e = dict(models=models, ladders=[k for m in models for k in lad[m]], tasks=ts, span=span, x0=x0, x1=x0 * 2 ** span)
        for i, q in enumerate(Q):
            pd = est_from(S_[:, [i]]); e[q] = dict(per_doubling=[pd["est"][0], pd["lo"][0], pd["hi"][0]], end=r3(np.array([pd["est"][0], pd["lo"][0], pd["hi"][0]]) * span))
        df = est_from((S_[:, [0]] - S_[:, [1]]) * span); e["a_minus_tau_end"] = [df["est"][0], df["lo"][0], df["hi"][0]]
        return e
    mods = lambda g: list(dict.fromkeys(v["model"] for v in LAD.values() if v["group"] == g))
    out["e_tokens"] = dict(ladders=LAD, mean=dict(open=token_mean(mods("open")), closed=token_mean(mods("closed")), all=token_mean(mods("open") + mods("closed")),
                                                  judge_family=token_mean(mods("judge_family"))),
                           note="x = mean reasoning tokens used per text at a level (mean over prompt sets of the per-set mean); y = change from the ladder's lowest level, same prompt")

    # ================================================================== f
    tm = lab(TEAMW, lines_of(TEAMV, "f teams", lambda m, t: [TEAMV[m][t][n] for n in NSET] if t in TEAMV[m] else None, minp_tasks=1))
    for m, e in tm.items():                                         # teams: position 1 is one agent (a value, not the zero baseline): drop the leading 0
        for q in Q: e[q] = {k: v[1:] for k, v in e[q].items()}
    def team_mean(models):
        models = [m for m in models if m in tm]
        if not models: return None
        ts = sorted({t for m in models for t in tm[m]["tasks"]}); e = dict(models=models, tasks=ts); A = {}
        for i, q in enumerate(Q):
            M = []
            for t in ts:
                rows = [[x[i] if x is not None else np.nan for x in tm[m]["by_task"][t]] for m in models if t in tm[m]["by_task"]]
                with np.errstate(all="ignore"), warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning); M.append(np.nanmean(np.array(rows, float), 0))      # a size no writer ran on this task: NaN
            A[q] = np.array(M, float); e[q] = est_from(A[q])
        e["a_minus_tau"] = est_from(A["a"] - A["tau"])
        e["n_models_at"] = [int(max(sum(1 for m in models if t in tm[m]["by_task"] and tm[m]["by_task"][t][j] is not None) for t in ts)) for j in range(len(NSET))]
        return e
    few = {m: len(e["tasks"]) for m, e in tm.items() if len(e["tasks"]) < 5}
    for m in few: out["pending"]["f teams: " + m] = "%d tasks scored" % few[m]; del tm[m]
    out["f"] = dict(positions=[str(n) for n in NSET], writers=tm, order_closed=[w for w in WORDER if w in tm],
                    mean=dict(open=team_mean(grp(tm, "open")), closed=team_mean(grp(tm, "closed")), qwen14b=team_mean(["qwen14b"])))
    out["scored_sources_per_task"] = {t: len(v) for t, v in scored.items()}
    json.dump(out, open(OUT, "w"), indent=1); print("wrote", OUT, "\nchecks passed:", *out["checks"], sep="\n  "); print("pending:", json.dumps(out["pending"], indent=1))


if __name__ == "__main__":
    main()
