#!/usr/bin/env python3
"""Pool extension, second wave (2026-11-11): the registry of tasks added after the first five.

A task enters the pipeline (score_bank_ext / select_ext / dense_score_ext / readout_ext) through one
entry of REG. Nothing about a task's judge prompt is retyped: constants and functions are read out
of the task's original scorer by name (score_bank_ext.names_from).

Entry fields
  domain     field label of the paper's master table
  flip       True where label 1 is the NON-preferred class (moderator removal): the articulated
             model is then fitted on 1 - y and the dense probability is read as 1 - p, so that
             "the model's pick" is always the item the model expects the gatekeeper to prefer
  pools()    -> list of pool dicts (pool_id, prompt, ...)
  cands(sources) -> list of dict(cand_id, pool_id, family, condition, text)   raw generations
  body(p, raw)   -> the candidate's text as a human row of the population would store it ("" drops it)
  item(p, body)  -> dict of the fields the prompt builders / V features / dense model read;
                    must hold "text" = the dense model's input
  refs()     -> reference rows: held-out HUMAN rows of the task, dict(id, y, **item fields). They are
                scored exactly like candidates. They give (i) the normalisation of both axes,
                (ii) the check of recomputed against stored judge columns, (iii) the dense check.
  spec()     -> dict(base=[{name, description}], bb=[block strings] (optional), mined=[...],
                     p_base(it, block), p_mined, parse_base, parse_mined, max_model_len)
  v(items)   -> hand-coded feature matrix, the stored column order
  frame()    -> dict(ids, y, groups, bank, blocks=[(name, n_cols), ...], family) for the held-out
                human rows; bank = [V | A_base | mined rounds] as stored. The articulated model is
                fitted on it by grouped 5-fold cross-fitting (select_ext).
  dense      (adapter directory relative to the repo on sk3, max_length, registered held-out AUC)
"""
from __future__ import annotations

import csv, gzip, hashlib, importlib.util, json, os, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("NR_REPO", HERE.parents[3])); TD = REPO / "methods/taste_decomposition"; CL = TD / "closure"; R2 = HERE.parent
N_REF = 400
csv.field_size_limit(10 ** 9)
h = lambda s: hashlib.sha256(s.encode()).hexdigest()
REG = {}      # task    -> entry (or a zero-argument function that builds it)
GEN = {}      # poolset -> dict(base, persona{human,veryhuman,casual,literary}, maxtok, user(p) -> user message,
              #                 brief=None | dict(instruction, input(p) -> Codex input))      generation of candidates
POOLS = {}    # poolset -> zero-argument function -> dict(prompt_is, pools=[dict(pool_id, ...)])  pools from held-out human rows
GROUPS = ("t2_qa", "t2_lawacad", "t2_news", "t2_fiction", "t2_humor", "t2_xports", "t2_code",
          "t2_lawse", "t2_reedsy", "t2_compet", "t2_wpextra", "t2_patents")   # 2026-11-15 builds; a module that does not exist yet is skipped
GROUPS = GROUPS + ("t2_first5",)     # 2026-11-25: the five first-wave pool tasks in the scaling layout (new keys only; loaded last)


# ------------------------------------------------------------------ helpers
def E():
    import score_bank_ext as E_
    return E_


def jl(p):
    op = gzip.open if str(p).endswith(".gz") else open
    return [json.loads(l) for l in op(p, "rt") if l.strip()]


def mod(path, alias):
    spec = importlib.util.spec_from_file_location(alias, str(path)); m = importlib.util.module_from_spec(spec)
    sys.modules[alias] = m; spec.loader.exec_module(m); return m


def load_shards(out_dir, name):
    """Stored judge matrix of a task (datasets/va_gemma_banks layout) in the canonical row order."""
    out = REPO / out_dir; meta = json.loads((out / f"{name}_meta.json").read_text())
    Xs, Vs, ids, si = [], [], [], 0
    while (out / f"{name}_shard{si}.npz").exists():
        z = np.load(out / f"{name}_shard{si}.npz", allow_pickle=True); Xs.append(z["X"]); Vs.append(z["V"]); ids += [str(i) for i in z["ids"]]; si += 1
    assert Xs, f"no shards for {name} under {out}"
    pos = {d: i for i, d in enumerate(ids)}; idx = np.array([pos[str(d)] for d in meta["item_ids"]])
    return dict(ids=[str(d) for d in meta["item_ids"]], groups=np.array([str(g) for g in meta["item_groups"]], dtype=object),
                X=np.vstack(Xs)[idx].astype(float), V=np.vstack(Vs)[idx].astype(float), a_names=list(meta["a_names"]), v_names=list(meta["v_names"]),
                ys={k: np.asarray(v, float) for k, v in meta["ys"].items()})


def shard_frame(out_dir, name, ykey, held_ids, family="impute_perfold", extra=None, drop_a=()):
    """Held-out frame [V | A_base (| extra blocks)] from the stored shards. extra = [(block name, ids, matrix)]."""
    s = load_shards(out_dir, name); pos = {d: i for i, d in enumerate(s["ids"])}
    keep = [d for d in held_ids if d in pos and not np.isnan(s["ys"][ykey][pos[d]])]; ix = np.array([pos[d] for d in keep])
    acol = [j for j, n in enumerate(s["a_names"]) if n not in drop_a]
    mats, blocks = [s["V"][ix], s["X"][ix][:, acol]], [("V", s["V"].shape[1]), ("A_base", len(acol))]
    for nm, eids, M in (extra or []):
        ep = {str(d): i for i, d in enumerate(eids)}; assert all(d in ep for d in keep), f"{nm}: rows missing"
        mats.append(np.asarray(M, float)[[ep[d] for d in keep]]); blocks.append((nm, M.shape[1]))
    return dict(ids=keep, y=s["ys"][ykey][ix].astype(int), groups=s["groups"][ix], bank=np.column_stack(mats), blocks=blocks, family=family,
                a_names=[s["a_names"][j] for j in acol])


def fusion_frame(task, drop_blocks=()):
    """Held-out frame of a task that has a fusion adapter (fusion/f2_cells.py ADAPTERS): the adapter's terminal bank on E."""
    import select_ext as S_
    meta, ids_E, y, groups, bank, bank_names, _F2 = S_.real_frame(task)
    return dict(ids=list(ids_E), y=y, groups=groups, bank=bank, blocks=[(n, None) for n in bank_names], family=meta["family"])


def pick(task, rows, n=N_REF, key="id"):
    return sorted(rows, key=lambda r: h(f"poolsext2-{task}|{r[key]}"))[:n]


def std_pools(poolset):
    return lambda: json.load(open(HERE / f"pools_{poolset}.json"))["pools"]


LATEX_SETS = {"mathse_accepted", "mathse_bounty"}                    # pool sets whose Codex replies carry LaTeX inside JSON


def latex_repair(t):
    """LaTeX commands that a JSON reply turned into control characters (\\frac -> form feed + "rac", \\begin, \\times, \\right); as gen_spec.clean for AoPS"""
    import re
    t = (t or "").replace("\x0c", "\\f").replace("\x08", "\\b")
    t = re.sub(r"\t(?=[A-Za-z])", r"\\t", t); return re.sub(r"\r(?=[A-Za-z])", r"\\r", t)


def std_cands(poolset):
    """generations of the second-wave layout: candidates_<poolset>_<family>.csv, codex_out_<poolset>.jsonl"""
    def f(sources):
        rows = []
        for s in sources:
            if s == "codex":
                p = HERE / f"codex_out_{poolset}.jsonl"; fix = latex_repair if poolset in LATEX_SETS else (lambda t: t)
                rows += [dict(cand_id=j["id"], pool_id=j["id"].split("_codex_")[0], family="codex", condition=j["id"].split("_codex_")[1], text=fix(j["output"])) for j in jl(p)] if p.exists() else []
            else:
                p = HERE / f"candidates_{poolset}_{s}.csv"
                rows += list(csv.DictReader(open(p))) if p.exists() else []
        return rows
    return f


def legacy_cands(stem, codex=None):
    """generations of the first three pools: rung2/rung2_e1_candidates_<stem>_<family>.csv (+ a Codex file here).
    2026-11-25: a source with NO rung2 file is read from the second-wave layout here, candidates_<stem>_<source>.csv (what the scaling
    generators write for the prompt sets "jokes" / "mathse" of t2_first5.py). A source that has a rung2 file is read exactly as before."""
    def f(sources):
        rows = []
        for s in sources:
            if s == "codex":
                p = HERE / (codex or "")
                rows += [dict(cand_id=j["id"], pool_id=j["id"].split("_codex_")[0], family="codex", condition=j["id"].split("_codex_")[1], text=j["output"]) for j in jl(p)] if codex and p.exists() else []
            else:
                p = R2 / f"rung2_e1_candidates_{stem}_{s}.csv"
                if not p.exists():
                    p = HERE / f"candidates_{stem}_{s}.csv"
                rows += list(csv.DictReader(open(p))) if p.exists() else []
        return rows
    return f


def held_rows(split_dir, cols=None):
    """eval + test rows of a dense split directory (the dense model never trained on them)"""
    import pandas as pd
    d = pd.concat([pd.read_csv(REPO / split_dir / f"{s}.csv", dtype=str, keep_default_na=False) for s in ("eval", "test")], ignore_index=True)
    return d if cols is None else d[cols]


# ------------------------------------------------------------------ r/Jokes moderator removal
def _jokes_removal():
    JD = REPO / "datasets/humor/reddit_jokes"; SPLIT = "datasets/humor/reddit_jokes/dense_standard_jokes_removal_v2/split"
    norm = E().names_from(JD / "build_removal_v2_normalized.py", ["INVIS", "MD", "norm"], extra={"html": __import__("html"), "unicodedata": __import__("unicodedata")})["norm"]

    def spec():
        S = E().names_from(REPO / "datasets/va_gemma_banks/score_va_gemma_banks.py", ["parse_tok"])
        C = E().names_from(REPO / "datasets/va_gemma_banks/score_scaleupC_banks.py", ["SYS_JOKES"])
        return dict(base=jl(JD / "va/rubrics.jsonl"), mined=[], p_mined=None, parse_mined=None, parse_base=S["parse_tok"], max_model_len=4096,
                    p_base=lambda it, b: f"{C['SYS_JOKES']}\n\n" + f'JOKE:\n"{it["text"][:5000]}"' + f"\n\n{b}")

    def refs():
        d = held_rows(SPLIT)
        return pick("jokes_removal_v2", [dict(id=r.row_id, y=int(r.judgement), text=r.text) for r in d.itertuples()])

    def v(items):
        vf = mod(JD / "va/v_features.py", "vf_jokes_removal")
        return np.array([vf.vector(it["text"][:5000]) for it in items], float)

    return dict(domain="Humor", flip=True, pools=lambda: json.load(open(R2 / "rung2_pools_jokes.json"))["pools"],
                cands=legacy_cands("jokes", codex="codex_out_e1_jokes.jsonl"),
                body=lambda p, raw: norm(f"{p['prompt']} {raw.strip()}") if raw and raw.strip() else "",
                item=lambda p, body: dict(text=body), refs=refs, spec=spec, v=v,
                frame=lambda: shard_frame("outputs/va_gemma_banks_scaleupC", "jokes_removal_v2", "removed", list(held_rows(SPLIT).row_id)),
                dense=("datasets/humor/reddit_jokes/dense_standard_jokes_removal_v2/rm_out_seed42/best_model", 1024, .9198))


REG["jokes_removal_v2"] = _jokes_removal


def get(task):
    t = REG[task]
    if callable(t):
        t = REG[task] = t()
    return t


def pick_pools(poolset, rows, n=150, key="pool_id"):
    """the first n pools in sha256("poolsext2-<poolset>|" + pool_id) order"""
    return sorted(rows, key=lambda r: h(f"poolsext2-{poolset}|{r[key]}"))[:n]


for _g in GROUPS:                                    # one module per field; each fills REG / GEN / POOLS
    if (HERE / f"{_g}.py").exists():
        try:
            _m = importlib.import_module(_g)
        except Exception as _e:                      # a module that is being edited must not break the other fields
            if os.environ.get("T2_STRICT"):
                raise
            print(f"[tasks2] WARNING: {_g} not loaded ({type(_e).__name__}: {_e})", file=sys.stderr); continue
        REG.update(getattr(_m, "REG", {})); GEN.update(getattr(_m, "GEN", {})); POOLS.update(getattr(_m, "POOLS", {}))
