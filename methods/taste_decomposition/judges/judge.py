#!/usr/bin/env python3
"""Judge pipeline (2026-12-10): score ARBITRARY new texts with a task's judges.

For one task the pipeline returns, per text, all oriented so that higher = the gatekeeper's preferred class:
  v      probability from the model fitted on the hand-coded (verifiable) features alone
  va     probability from the articulated model: V features + judge-scored criteria (A). Two settings:
           top-k   only the k most important criteria are sent to the judge (default k = 20), cheap
           full    the whole frozen bank of the task, the paper's articulated model
  t      probability from the dense model (Llama-3.1-8B LoRA reward model on the text)
  fused  the fusion of va and t. Per task the best of five variants (mean percentile rank, mean logit, a logistic stack, or either
         parent alone), chosen on held-out human rows other than the ones its AUC is reported on; the variant is named in the output

Nothing about a task is retyped. Prompts, parsers, V features, held-out frames and adapter paths are read from the
generated-text pipeline's registry (rung2/pools_ext/tasks2.py, score_bank_ext.py, select_ext.py, dense_score_ext.py),
so a text scored here is scored exactly as the paper's human rows were. The articulated model is the paper's recipe
(grouped 5-fold, gradient boosting, grid picked on inner grouped folds, seeds 0-2); a new text gets the mean of the
5 fold models x 3 seeds, as in select_ext.py.

Steps (each is a batch job that exits; the judge runs through vLLM offline, never a server):
  list                                   tasks
  describe      --task T                 required input fields, one example row, what is fitted
  export-frame  --task T                 CPU   held-out frame + criteria + reference rows   -> frames/, refs/
  fit           --task T [--k 20]        CPU   criterion ranking, heads v / va_full / va_top -> heads/
  a             --task T --in X --out A  GPU   judge of record (Gemma-4-31B, vLLM offline) on the selected criteria
  dense         --task T --in X --out D  GPU   dense model (transformers + peft)
  fit-fusion    --task T                 CPU   stack on the reference rows (needs their dense scores) -> fusion/
  combine       --task T --in X --a A --dense D --out S     CPU   -> one JSON line per text
  check         --task T --a A [--dense D]   CPU   recomputed reference rows against the stored ones
  make-examples / selftest               example rows of a task, and their scores against the expected ones
a and dense also take --set refs|examples [--n N] with a comma-separated --task list and --out <directory> (one model load for many tasks).
run_judge.sh chains a / dense / combine for a file of new texts. Input: JSON lines with "id" and the task's fields.
The same file runs inside the project tree and as the packaged copy on Hugging Face (tasks.json and repo/ next to it).
"""
from __future__ import annotations

import argparse, gc, json, os, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PKG = (HERE / "tasks.json").exists() and (HERE / "repo").exists()       # the packaged copy (Hugging Face): everything sits next to this file
if PKG:
    REPO = HERE / "repo"; TD = REPO / "methods/taste_decomposition"; os.environ["NR_REPO"] = str(REPO)
    os.environ["JUDGE_PKG"] = "1"                        # the packaged registry skips the steps that read the project's data files
else:
    TD = HERE.parent; REPO = Path(os.environ.get("NR_REPO", TD.parents[1]))
PE = TD / "rung2/pools_ext"
_FILES = dict(meta=("frames", ".meta.json", "frame.meta.json"), frame=("frames", ".npz", "frame.npz"), heads=("heads", ".joblib", "heads.joblib"),
              metrics=("heads", ".metrics.json", "metrics.json"), fusion=("fusion", ".json", "fusion.json"), refs=("refs", ".jsonl", "refs.jsonl"),
              refs_dense=("refs_dense", ".json", "refs_dense.json"), examples=("examples", ".jsonl", "examples.jsonl"), expected=("examples", ".expected.jsonl", "expected.jsonl"))


def F(task, kind):
    """file of a task: <kind dir>/<task><suffix> in the project tree, tasks/<task>/<name> in the package"""
    d, suf, pk = _FILES[kind]; p = HERE / "tasks" / task / pk if PKG else HERE / d / f"{task}{suf}"
    p.parent.mkdir(parents=True, exist_ok=True); return p


if os.environ.get("JUDGE_TRACE") or os.environ.get("JUDGE_FORBID"):     # which project files does a run read (packaging), and does a packaged run read outside itself
    import atexit
    _seen, _bad = set(), set(); _root = str(REPO); _forbid = os.environ.get("JUDGE_FORBID")

    def _hook(ev, args):
        if ev == "open" and args and isinstance(args[0], (str, os.PathLike)):
            p = os.path.abspath(os.fspath(args[0]))
            if p.startswith(_root):
                _seen.add(p)
            elif _forbid and p.startswith(_forbid) and not p.startswith(str(HERE)):
                _bad.add(p)
    sys.addaudithook(_hook)

    def _dump():
        if os.environ.get("JUDGE_TRACE"):
            open(os.environ["JUDGE_TRACE"], "a").write("".join(x + "\n" for x in sorted(_seen)))
        if _bad:
            print(f"JUDGE_FORBID: {len(_bad)} files read outside the package: {sorted(_bad)[:8]}", file=sys.stderr, flush=True)
    atexit.register(_dump)
GRID = [{"max_leaf_nodes": 15, "learning_rate": 0.06, "max_iter": 400}, {"max_leaf_nodes": 31, "learning_rate": 0.06, "max_iter": 400}]  # layer1_gemma_cells.GRID
N_INNER, SEEDS, K_DEFAULT = 3, (0, 1, 2), 20
SKIP = {"so_accepted_baseonly", "so_bounty_baseonly"}          # registry helpers, not tasks
# the five first-wave tasks (not in tasks2.REG): field, input fields, dense adapter (dense_score_ext.MODEL; AoPS = the path the lanes pass as AOPS_DENSE)
FIRST = {
    "hashtagwars_verdict": ("Humor", ["contest", "body"], ("datasets/humor/hashtagwars/dense_standard/rm_out_seed42/best_model", 1024, .706)),
    "aops_curation": ("Math", ["statement", "body"], ("runs/aops_same_approach_dense_llama8b/full_subset_1_0/best_model", 1024, .781)),
    "press_verdict": ("Journalism", ["text"], ("datasets/press-releases/dense_standard_k3/rm_out_seed42/best_model", 1024, .765)),
    "peer_verdict": ("Academia", ["text"], ("datasets/peer-review/vat_3y/dense_llama/verdict/rm_out/best_model", 1024, .777)),
    "nc_responded": ("Law & policy", ["text"], ("datasets/notice-and-comment/v4/dense_llama/responded/rm_out/best_model", 1024, .817)),
}


# ------------------------------------------------------------------ registry
def _pe(name):
    if str(PE) not in sys.path:
        sys.path.insert(0, str(PE))
    return __import__(name)


def tasks():
    if PKG:
        return [r["task"] for r in json.load(open(HERE / "tasks.json"))]
    return sorted(FIRST) + sorted(k for k in _pe("tasks2").REG if k not in SKIP)


def _prep_first(task, rows):
    out = []
    for r in rows:
        it = dict(r)
        if task == "hashtagwars_verdict":               # score_bank_ext.render
            it["text"] = f'CONTEST HASHTAG: #{r["contest"]}\n\nTWEET: "{r["body"]}"'; it["pool_id"] = r["contest"]
        elif task == "aops_curation":
            it["text"] = f"Problem: {r['statement']}\n\nSolution: {r['body']}"
        else:
            it["body"] = r["text"]
        out.append(it)
    return out


def _refs_first(task):
    """real pool items of a first-wave task that sit in the held-out frame, with the frame's label"""
    S, E = _pe("select_ext"), _pe("score_bank_ext")
    items = [it for it in E.load_items(task, []) if it["kind"] == "real"]
    _meta, ids_E, y, _g, _bank, _names, _F2 = S.real_frame(task); key = S.pool_key(task, ids_E, items)
    pools = {p["pool_id"]: p for p in json.load(open(PE / f"pools_{task}.json"))["pools"]}; out = []
    for it in items:
        if it["id"] not in key:
            continue
        r = dict(id=it["id"], y=int(y[key[it["id"]]]), frame_id=str(ids_E[key[it["id"]]]))
        if task == "hashtagwars_verdict":
            r.update(contest=pools[it["pool_id"]]["contest"], body=it["body"])
        elif task == "aops_curation":
            r.update(statement=it["statement"], body=it["body"])
        else:
            r.update(text=it["text"])
        out.append(r)
    return out


def get(task):
    """-> dict(wave, domain, flip, prep(rows) -> items, spec(), v(items), frame(), refs(), dense=(dirs, max_length, registered AUC), fix_base)"""
    def dn(d):
        return ([d[0]] if isinstance(d[0], str) else list(d[0]), int(d[1]), d[2])
    if task in FIRST:
        S, E = _pe("select_ext"), _pe("score_bank_ext"); dom, _f, dense = FIRST[task]

        def frame():
            meta, ids_E, y, groups, bank, names, _F2 = S.real_frame(task)
            return dict(ids=list(ids_E), y=y, groups=groups, bank=bank, family=meta["family"], blocks=[(n, None) for n in names])
        return dict(wave=1, domain=dom, flip=False, prep=lambda rows: _prep_first(task, rows), spec=lambda: E.spec(task),
                    v=lambda items: S.v_block(task, items, {it["pool_id"]: {"contest": it["pool_id"]} for it in items if "pool_id" in it}),
                    frame=frame, refs=lambda: _refs_first(task), dense=dn(dense), fix_base=None)
    T = _pe("tasks2").get(task)

    def prep(rows):
        rows = [dict(r) for r in rows]
        if task == "code_v3":                            # 17 test-execution features of the pull request; absent = missing, never looked up for a new row
            for r in rows:
                r.setdefault("v_exec", [float("nan")] * 17)
        return rows
    return dict(wave=2, domain=T["domain"], flip=bool(T.get("flip")), prep=prep, spec=T["spec"], v=T["v"],
                frame=T["frame"], refs=T["refs"], dense=dn(T["dense"]), fix_base=T.get("fix_base"))


def assemble(task, fix_base, base_names, mined_cols, a_names, V, Xb, Xm):
    """[V | base block | mined rounds] in the frame's column order; select_ext.main, lines "blocks = ..." """
    Xb, Xm = np.asarray(Xb, float), np.asarray(Xm, float)
    if task == "press_verdict":
        Xb = np.where(np.isnan(Xb), 0.5, Xb)             # this task's bank fills inapplicable base cells with .5
    rounds = list(dict.fromkeys(c.split(":")[0] for c in mined_cols))
    if fix_base:
        Xb = fix_base(Xb)
    if a_names:                                          # the stored base block may omit criteria: the frame's columns, in its order
        Xb = Xb[:, [base_names.index(n) for n in a_names]]
    blocks = [np.asarray(V, float), Xb] + [Xm[:, [i for i, c in enumerate(mined_cols) if c.startswith(r + ":")]] for r in rounds]
    return np.column_stack(blocks)


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def meta_of(task):
    return json.load(open(F(task, "meta")))


def _same(a, b):
    return (a == b) | (np.isnan(a) & np.isnan(b))


# ------------------------------------------------------------------ export-frame
def cmd_export(a):
    task = a.task; t = get(task); sp = t["spec"](); fr = t["frame"](); E = _pe("score_bank_ext")
    bank = np.asarray(fr["bank"], float); n, p = bank.shape; ids = [str(i) for i in fr["ids"]]
    y_raw = np.asarray(fr["y"]).astype(int); y = 1 - y_raw if t["flip"] else y_raw
    base, mined = sp["base"], sp["mined"]; nb, nm = len(base), len(mined)
    bb = sp.get("bb") or [E.BLOCK_D(m) for m in base]; bm = sp.get("bm") or [E.BLOCK_I(c) for c in mined]
    base_names = [m["name"] for m in base]; mined_cols = [c["col"] for c in mined]; a_names = list(fr.get("a_names") or []) if t["wave"] == 2 else []
    refs = t["refs"](); pos = {d: i for i, d in enumerate(ids)}
    for r in refs:
        r["id"] = str(r["id"]); r.setdefault("frame_id", r["id"])
    refs = [r for r in refs if r["frame_id"] in pos]
    if task == "code_v3":                                # V holds 17 test-execution features of the pull request: stored for human rows, to be supplied for new ones
        vx = _pe("t2_code")._vexec()
        for r in refs:
            r["v_exec"] = [float(x) for x in vx[r["id"]]]
    keys = ("id", "y", "frame_id"); fields = [k for k in refs[0] if k not in keys]
    items = t["prep"]([{k: v for k, v in r.items() if k not in ("y", "frame_id")} for r in refs]); V = np.asarray(t["v"](items), float); nV = V.shape[1]
    asm = lambda V_, Xb_, Xm_: assemble(task, t["fix_base"], base_names, mined_cols, a_names, V_, Xb_, Xm_)
    nanb, nanm = np.full((1, nb), np.nan), np.full((1, nm), np.nan); C0 = asm(np.zeros((1, nV)), nanb, nanm)
    assert C0.shape[1] == p, f"assembled width {C0.shape[1]} != frame width {p}"
    src = [f"V:{j}" for j in range(nV)] + [None] * (p - nV)
    for kind, k_ in (("base", nb), ("mined", nm)):       # which frame columns does each criterion feed (probe one cell at a time)
        for j in range(k_):
            Xb, Xm = nanb.copy(), nanm.copy(); (Xb if kind == "base" else Xm)[0, j] = 1.0
            for c in np.where(~_same(asm(np.zeros((1, nV)), Xb, Xm), C0)[0])[0]:
                assert src[c] is None, f"column {c} fed by two criteria"; src[c] = f"{kind}:{j}"
    assert all(s is not None for s in src), f"{sum(s is None for s in src)} frame columns have no source criterion"
    fed = set(src)
    crit = [dict(key=f"base:{j}", kind="base", name=m["name"], block=bb[j], in_frame=f"base:{j}" in fed) for j, m in enumerate(base)] + \
           [dict(key=f"mined:{j}", kind="mined", name=c["name"], col=c["col"], block=bm[j], in_frame=f"mined:{j}" in fed) for j, c in enumerate(mined)]
    rrow = np.array([pos[r["frame_id"]] for r in refs]); Vs = bank[rrow][:, :nV]; both = ~np.isnan(V) & ~np.isnan(Vs)
    vpar = dict(n=len(refs), nan_pattern_agree=float(_same(np.isnan(V).astype(float), np.isnan(Vs).astype(float)).mean()),
                equal_frac=float(np.isclose(V[both], Vs[both], atol=1e-6).mean()) if both.any() else None)
    np.savez_compressed(F(task, "frame"), bank=bank, y=y, y_raw=y_raw, groups=np.asarray(fr["groups"]).astype(str), ids=np.array(ids, dtype=object))
    json.dump(dict(task=task, wave=t["wave"], domain=t["domain"], flip=t["flip"], family=fr["family"], n=n, p=p, nV=nV, pos_rate=float(y.mean()),
                   blocks=[[str(b[0]), None if b[1] is None else int(b[1])] for b in fr["blocks"]], src=src, criteria=crit, base_names=base_names, mined_cols=mined_cols, a_names=a_names,
                   fields=fields, max_model_len=int(sp["max_model_len"]), base_from=sp.get("base_from"),
                   dense=dict(dirs=t["dense"][0], max_length=t["dense"][1], registered_auc=t["dense"][2] if not callable(t["dense"][2]) else None),
                   v_parity_on_refs=vpar), open(F(task, "meta"), "w"), indent=1)
    with open(F(task, "refs"), "w") as f:
        for r in refs:
            f.write(json.dumps({**r, "y_pref": int(y[pos[r["frame_id"]]])}) + "\n")
    print(f"EXPORT_OK {task}: frame {bank.shape} ({fr['family']}), V {nV}, criteria base {nb} + mined {nm} ({sum(c['in_frame'] for c in crit)} in the frame), "
          f"refs {len(refs)}, fields {fields}, V parity {vpar}", flush=True)


# ------------------------------------------------------------------ fit
def clean_cols(M):
    """aggregate_captions_multiy.clean_cols: median fill, drop columns that are empty, constant or < 5 rows off the mode"""
    keep, med = [], []
    for j in range(M.shape[1]):
        col = M[:, j].astype(float); nonna = col[~np.isnan(col)]
        if len(nonna) == 0:
            continue
        m = np.median(nonna); c = np.where(np.isnan(col), m, col); _v, counts = np.unique(c, return_counts=True)
        if len(c) - counts.max() < 5 or c.std() == 0:
            continue
        keep.append(j); med.append(m)
    return keep, np.array(med)


def _gbm(params, seed):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_leaf_nodes=params["max_leaf_nodes"], learning_rate=params["learning_rate"], max_iter=params["max_iter"],
                                          early_stopping=True, validation_fraction=0.1, n_iter_no_change=20, random_state=seed)


def _auc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan")


def _fold_fit(Xtr, ytr, gtr, family, seed, params=None):
    """one outer-train fit -> (imputer or None, model). Grid picked on inner grouped folds unless params is given."""
    from sklearn.impute import SimpleImputer
    from sklearn.model_selection import GroupKFold
    imp = None
    if family == "impute_perfold":
        imp = SimpleImputer(strategy="median", add_indicator=True); Xtr = imp.fit_transform(Xtr)
    if params is None:
        inner = list(GroupKFold(n_splits=min(N_INNER, len(np.unique(gtr)))).split(np.zeros(len(ytr)), groups=gtr)); sc = []
        for pr in GRID:
            au = []
            for itr, ite in inner:
                m = _gbm(pr, seed); m.fit(Xtr[itr], ytr[itr]); au.append(_auc(ytr[ite], m.predict_proba(Xtr[ite])[:, 1]))
            sc.append(float(np.nanmean(au)) if not np.all(np.isnan(au)) else 0.0)
        params = GRID[int(np.argmax(sc))]
    m = _gbm(params, seed); m.fit(Xtr, ytr)
    return imp, m


def _pred(pair, X):
    imp, m = pair
    return m.predict_proba(imp.transform(X) if imp is not None else X)[:, 1]


def _folds(n, groups, k=5):
    from sklearn.model_selection import GroupKFold
    return list(GroupKFold(n_splits=min(k, len(np.unique(groups)))).split(np.zeros(n), groups=groups))


def fit_cv(X, y, groups, family):
    folds = _folds(len(y), groups); oof = np.zeros((len(SEEDS), len(y))); models = []
    for si, s in enumerate(SEEDS):
        for tr, te in folds:
            pair = _fold_fit(X[tr], y[tr], groups[tr], family, s); oof[si, te] = _pred(pair, X[te]); models.append(pair)
    return dict(oof=oof.mean(0), auc_seeds=[_auc(y, o) for o in oof], auc=_auc(y, oof.mean(0)), models=models)


def rank_criteria(X, y, groups, family, src, n_rep=3, cap=3000):
    """grouped permutation importance of each criterion (all the columns it feeds are permuted together) on the held-out folds of a
    grouped 3-fold fit (gradient boosting, GRID[1], seed 0); as fusion/v3_grid/build_v3_cell.py, per criterion instead of per column"""
    crit = list(dict.fromkeys(s for s in src if not s.startswith("V:"))); cols = {c: [j for j, s in enumerate(src) if s == c] for c in crit}
    drop = {c: [] for c in crit}; rng = np.random.default_rng(0)
    for tr, te in _folds(len(y), groups, 3):
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            continue
        pair = _fold_fit(X[tr], y[tr], groups[tr], family, 0, params=GRID[1])
        if len(te) > cap:
            te = rng.choice(te, cap, replace=False)
            if len(np.unique(y[te])) < 2:
                continue
        Xte = X[te].copy(); base = _auc(y[te], _pred(pair, Xte))
        for c in crit:
            keep = Xte[:, cols[c]].copy(); d = []
            for _ in range(n_rep):
                Xte[:, cols[c]] = keep[rng.permutation(len(te))]; d.append(base - _auc(y[te], _pred(pair, Xte)))
            Xte[:, cols[c]] = keep; drop[c].append(float(np.mean(d)))
    imp = {c: float(np.mean(v)) if v else 0.0 for c, v in drop.items()}
    return sorted(crit, key=lambda c: -imp[c]), imp


def cmd_fit(a):
    import joblib, sklearn
    task = a.task; M = meta_of(task); z = np.load(F(task, "frame"), allow_pickle=True); fam = M["family"]; k = a.k
    X, y, groups, src = np.asarray(z["bank"], float), z["y"].astype(int), z["groups"].astype(str), list(M["src"]); t0 = time.time()
    if fam == "clean_once":                              # cleaned once on the whole frame (label-free), as fusion/direction1_mirror.fit_arm
        keep, med = clean_cols(X); X = np.where(np.isnan(X[:, keep]), med, X[:, keep]); src = [src[j] for j in keep]
    else:
        keep, med = list(range(X.shape[1])), None
    vcols = [j for j, s in enumerate(src) if s.startswith("V:")]; ncrit = len(set(s for s in src if not s.startswith("V:")))
    sel = lambda order: vcols + [j for j, s in enumerate(src) if s in set(order)]
    heads, rep = {}, dict(task=task, family=fam, n=int(len(y)), p_raw=int(z["bank"].shape[1]), p_fit=int(X.shape[1]), n_V=len(vcols), n_criteria_in_fit=ncrit, k=k)
    for name, cols in (("v", vcols), ("va_full", list(range(X.shape[1])))):
        r = fit_cv(X[:, cols], y, groups, fam); heads[name] = dict(cols=[keep[j] for j in cols], med=None if med is None else med[cols], models=r["models"], oof=r["oof"])
        rep[name] = dict(auc=r["auc"], auc_seeds=r["auc_seeds"], n_cols=len(cols)); print(f"[{task}] {name}: OOF AUC {r['auc']:.4f} ({len(cols)} columns, {time.time() - t0:.0f}s)", flush=True)
    order, imp = rank_criteria(X, y, groups, fam, src); top = order[:k]; cols = sel(top)
    r = fit_cv(X[:, cols], y, groups, fam); heads["va_top"] = dict(cols=[keep[j] for j in cols], med=None if med is None else med[cols], models=r["models"], oof=r["oof"], criteria=top)
    rep["va_top_ranked_on_all_rows"] = dict(auc=r["auc"], auc_seeds=r["auc_seeds"], n_cols=len(cols), note="criteria ranked with every row's label: optimistic; quote va_top_nested")
    # honest estimate: the ranking is redone inside every outer-train fold
    folds = _folds(len(y), groups); oof = np.zeros((len(SEEDS), len(y))); overlap = []
    for tr, te in folds:
        o_, _i = rank_criteria(X[tr], y[tr], groups[tr], fam, src); c_ = sel(o_[:k]); overlap.append(len(set(o_[:k]) & set(top)) / max(1, len(top)))
        for si, s in enumerate(SEEDS):
            oof[si, te] = _pred(_fold_fit(X[tr][:, c_], y[tr], groups[tr], fam, s), X[te][:, c_])
    rep["va_top_nested"] = dict(auc=_auc(y, oof.mean(0)), auc_seeds=[_auc(y, o) for o in oof], mean_overlap_with_deployed_top=float(np.mean(overlap)))
    heads["va_top"]["oof_nested"] = oof.mean(0)
    names = {c["key"]: c["name"] for c in M["criteria"]}
    rep["ranking"] = [dict(key=c, name=names[c], importance=imp[c]) for c in order]; rep["top"] = top; rep["seconds"] = round(time.time() - t0)
    rep["versions"] = dict(sklearn=sklearn.__version__, numpy=np.__version__)
    joblib.dump(dict(task=task, family=fam, heads=heads, versions=rep["versions"]), F(task, "heads"), compress=3)
    json.dump(rep, open(F(task, "metrics"), "w"), indent=1)
    print(f"FIT_OK {task}: V {rep['v']['auc']:.4f} | VA full {rep['va_full']['auc']:.4f} | VA top-{k} nested {rep['va_top_nested']['auc']:.4f} "
          f"(ranked on all rows {rep['va_top_ranked_on_all_rows']['auc']:.4f}) | {rep['seconds']}s", flush=True)


def head_predict(head, C):
    X = C[:, head["cols"]]
    if head["med"] is not None:
        X = np.where(np.isnan(X), head["med"], X)
    return np.mean([_pred(pr, X) for pr in head["models"]], axis=0)


# ------------------------------------------------------------------ a (judge of record)
def selection(task, mode):
    """criterion keys sent to the judge: 'full' = every criterion that feeds the frame; 'top' = the deployed top-k"""
    M = meta_of(task)
    if mode == "full":
        return [c["key"] for c in M["criteria"] if c["in_frame"]]
    return list(json.load(open(F(task, "metrics")))["top"])


def gemma_path():
    """A local copy of the judge of record, set as GEMMA4_PATH before the registry is imported (some tasks cut their judge context with the
    judge's tokenizer). GEMMA4_PATH if it exists, else the hub copy of google/gemma-4-31b-it (downloaded on first use)."""
    p = os.environ.get("GEMMA4_PATH")
    if not (p and Path(p).exists()):
        from huggingface_hub import snapshot_download
        os.environ["GEMMA4_PATH"] = snapshot_download("google/gemma-4-31b-it")
    return os.environ["GEMMA4_PATH"]


def cmd_a(a):
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn"); os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID"); gemma_path()
    E = _pe("score_bank_ext"); jobs = _jobs(a, ".npz")   # (task, rows, out)
    prompts, plan, store, mml = [], [], {}, 0
    for task, rows, out in jobs:
        t = get(task); sp = t["spec"](); items = t["prep"](_strip(rows))
        bb = sp.get("bb") or [E.BLOCK_D(m) for m in sp["base"]]; bm = sp.get("bm") or [E.BLOCK_I(c) for c in sp["mined"]]
        sel = selection(task, a.mode); sb = [int(s.split(":")[1]) for s in sel if s.startswith("base:")]; sm = [int(s.split(":")[1]) for s in sel if s.startswith("mined:")]
        store[task] = dict(Xb=np.full((len(items), len(sp["base"])), np.nan), Xm=np.full((len(items), len(sp["mined"])), np.nan), ids=[str(r["id"]) for r in rows], sel=sel, out=out)
        mml = max(mml, int(sp["max_model_len"]))
        for i, it in enumerate(items):                   # item-major order: the item context is the cached prefix
            for j in sb:
                prompts.append(sp["p_base"](it, bb[j])); plan.append((task, "Xb", i, j, sp["parse_base"]))
            for j in sm:
                prompts.append(sp["p_mined"](it, bm[j])); plan.append((task, "Xm", i, j, sp["parse_mined"]))
        print(f"[{task}] items {len(items)}, criteria sent {len(sb)} base + {len(sm)} mined ({a.mode})", flush=True)
    print(f"prompts {len(prompts)}, max_model_len {mml}", flush=True)
    if a.build_only:
        print("----- sample prompt -----\n" + prompts[0][:2500]); return
    from vllm import LLM, SamplingParams
    p_ = Path(os.environ["GEMMA4_PATH"]); model = str(sorted((p_ / "snapshots").iterdir())[-1]) if (p_ / "snapshots").exists() else str(p_)
    llm = LLM(model=model, dtype="bfloat16", gpu_memory_utilization=a.util, max_model_len=mml, enable_prefix_caching=True, trust_remote_code=True,
              max_num_seqs=a.max_num_seqs, limit_mm_per_prompt={"image": 0, "video": 0})          # score_bank_ext.main
    sp_ = SamplingParams(temperature=0.0, max_tokens=6); t0 = time.time()
    for s in range(0, len(prompts), a.chunk):
        outs = llm.chat([[{"role": "user", "content": c}] for c in prompts[s:s + a.chunk]], sp_, use_tqdm=False)
        for (task, blk, i, j, parse), o in zip(plan[s:s + a.chunk], outs):
            store[task][blk][i, j] = parse(o.outputs[0].text)
        print(f"judged {min(s + a.chunk, len(prompts))}/{len(prompts)} {time.time() - t0:.0f}s", flush=True)
    for task, d in store.items():
        d["out"].parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d["out"], X_base=d["Xb"], X_mined=d["Xm"], ids=np.array(d["ids"], dtype=object), sel=np.array(d["sel"], dtype=object), mode=a.mode, judge=model)
    print("A_OK", ",".join(store), flush=True)


# ------------------------------------------------------------------ dense
def _strip(rows):
    return [{k: v for k, v in r.items() if k not in ("y", "y_pref", "frame_id")} for r in rows]


def _jobs(a, suffix):
    """(task, rows, out): one input file, or with --set the stored reference / example rows of every task named (out = a directory)"""
    if not a.set:
        return [(a.task, jl(a.inp), Path(a.out))]
    out = []
    for t_ in a.task.split(","):
        rows = jl(F(t_, a.set)); out.append((t_, rows[:a.n] if a.n else rows, Path(a.out) / f"{t_}{suffix}"))
    return out


def dense_dirs(task):
    if PKG:
        T = {r["task"]: r for r in json.load(open(HERE / "tasks.json"))}[task]
        return [HERE / "tasks" / task / "dense" / r for r in T["dense_runs"]], T["dense_max_length"]
    d = get(task)["dense"]; return [REPO / m for m in d[0]], d[1]


def dense_probs(model_dir, texts, max_length, batch_size):
    """methods/dense/train_reward_model.score_texts, with the tokenizer read from the base model (Llama-3.1-8B; pad = eos, left padding)
    instead of the copy saved next to the adapter, so that an adapter directory needs only its two adapter files"""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    base = os.environ.get("LLAMA31_8B_PATH") or json.load(open(Path(model_dir) / "adapter_config.json"))["base_model_name_or_path"]
    tok = AutoTokenizer.from_pretrained(base); tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token; tok.pad_token_id = tok.eos_token_id
    m = AutoModelForSequenceClassification.from_pretrained(base, num_labels=1, torch_dtype=torch.bfloat16, device_map="auto"); m.config.pad_token_id = tok.pad_token_id
    m = PeftModel.from_pretrained(m, str(model_dir)); m.config.pad_token_id = tok.pad_token_id; m.base_model.config.pad_token_id = tok.pad_token_id; m.eval(); out = []
    for s_ in range(0, len(texts), batch_size):
        enc = tok(texts[s_:s_ + batch_size], truncation=True, max_length=max_length, padding=True, return_tensors="pt").to(m.device)
        with torch.no_grad():
            out.extend(torch.sigmoid(m(**enc).logits.squeeze(-1)).float().cpu().numpy().reshape(-1).tolist())
    del m; gc.collect(); torch.cuda.empty_cache()
    return out


def cmd_dense(a):
    if a.refs:                                           # earlier spelling of "--set refs --out refs_dense"
        a.set, a.out = "refs", a.out or str(HERE / "refs_dense")
    for task, rows, out in _jobs(a, ".json"):
        if a.set and out.exists():
            print(f"[{task}] {out.name} exists, skipped", flush=True); continue
        t = get(task); items = t["prep"](_strip(rows)); texts = [it["text"] for it in items]; dirs, maxlen = dense_dirs(task); t0 = time.time()
        P = [dense_probs(md, texts, maxlen, a.batch_size) for md in dirs]         # several seeds: the dense score is the mean probability
        out.parent.mkdir(parents=True, exist_ok=True)
        json.dump(dict(task=task, ids=[str(r["id"]) for r in rows], model_dirs=[str(d) for d in dirs], max_length=maxlen, probs=P, mean=np.mean(P, axis=0).tolist()), open(out, "w"))
        print(f"DENSE_OK {task}: {len(texts)} texts, {len(dirs)} adapter(s), {time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------ fusion
VARIANTS = ("rank_mean", "logit_mean", "stack", "va", "t")      # fusions of the articulated score and the dense score, and the two parents
N_SPLITS = 20


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


def _pct(ref, x):
    return np.searchsorted(np.asarray(ref), x, side="right") / max(1, len(ref))


def fuse_fit(va, t, y):
    """what a fusion needs from the rows it is fitted on: the two reference distributions (rank_mean) and the stack"""
    from sklearn.linear_model import LogisticRegression
    Z = np.column_stack([_logit(va), _logit(t)]); mu, sd = Z.mean(0), Z.std(0) + 1e-9; par = dict(ref_va=np.sort(va).tolist(), ref_t=np.sort(t).tolist(), mu=mu.tolist(), sd=sd.tolist())
    if len(np.unique(y)) == 2:
        m = LogisticRegression(C=1.0, max_iter=1000).fit((Z - mu) / sd, y); par.update(b=float(m.intercept_[0]), w=[float(x) for x in m.coef_[0]])
    else:
        par.update(b=0.0, w=[.5, .5])
    return par


def fuse(variant, par, va, t):
    va, t = np.asarray(va, float), np.asarray(t, float)
    if variant == "va":
        return va
    if variant == "t":
        return t
    if variant == "rank_mean":
        return (_pct(par["ref_va"], va) + _pct(par["ref_t"], t)) / 2
    Z = np.column_stack([_logit(va), _logit(t)])
    if variant == "logit_mean":
        return 1 / (1 + np.exp(-Z.mean(1)))
    return 1 / (1 + np.exp(-(par["b"] + ((Z - np.asarray(par["mu"])) / np.asarray(par["sd"])) @ np.asarray(par["w"]))))


def _halves(groups, y, rng):
    """two halves of the rows: whole groups where there are at least 8 of them, else rows within label"""
    g = np.unique(groups); a = np.zeros(len(y), bool)
    if len(g) >= 8:
        a = np.isin(groups, rng.permutation(g)[:len(g) // 2])
    else:
        for c in (0, 1):
            i = rng.permutation(np.where(y == c)[0]); a[i[:len(i) // 2]] = True
    return a


def select_variant(va, t, y, groups, rng):
    """AUC of every variant on rows it was not fitted on: fitted on one half of the rows, read on the other, both ways. -> (best variant, AUCs)"""
    a = _halves(groups, y, rng); sc = {v: [] for v in VARIANTS}
    for fit, rd in ((a, ~a), (~a, a)):
        if len(np.unique(y[fit])) < 2 or len(np.unique(y[rd])) < 2:
            continue
        par = fuse_fit(va[fit], t[fit], y[fit])
        for v in VARIANTS:
            sc[v].append(_auc(y[rd], fuse(v, par, va[rd], t[rd])))
    sc = {v: float(np.mean(x)) if x else float("nan") for v, x in sc.items()}
    return max(VARIANTS, key=lambda v: (-1 if sc[v] != sc[v] else sc[v])), sc


def cmd_fit_fusion(a):
    """The fused score of a task. Following the project's rule for the fused column, the fusion is the best of several variants, and the
    variant is chosen on rows other than the ones its AUC is reported on: N_SPLITS times the reference rows are cut in two halves, the
    variant is chosen on one half (select_variant) and its AUC is read on the other half, where the two parents are read too. The deployed
    variant is the one chosen on all reference rows, fitted on all of them."""
    import joblib
    task = a.task; M = meta_of(task); z = np.load(F(task, "frame"), allow_pickle=True); H = joblib.load(F(task, "heads"))["heads"]
    pos = {str(d): i for i, d in enumerate(z["ids"])}
    if F(task, "refs").exists():
        refs = jl(F(task, "refs")); D = json.load(open(a.dense or F(task, "refs_dense")))
        assert D["ids"] == [str(r["id"]) for r in refs], "the dense scores are not in the reference rows' order"
        fid, traw = [r["frame_id"] for r in refs], [float(x) for x in D["mean"]]
    else:                                                # the packaged copy: reference rows as stored by the fit that shipped
        old_ = json.load(open(F(task, "fusion")))["ref_rows"]; fid, traw = old_["frame_id"], old_["t_raw"]
    row = np.array([pos[i] for i in fid]); y = z["y"][row].astype(int); g = z["groups"][row].astype(str)
    t = np.asarray(traw, float); t = 1 - t if M["flip"] else t
    out = dict(task=task, n_refs=int(len(y)), n_groups=int(len(np.unique(g))), pos_rate=float(y.mean()), flip=M["flip"], auc_all_rows=dict(t=_auc(y, t), v=_auc(y, H["v"]["oof"][row])),
               modes={}, ref_rows=dict(frame_id=fid, t_raw=traw))
    for name, key in (("full", "oof"), ("top", "oof_nested")):
        va = H["va_full" if name == "full" else "va_top"][key][row]; rng = np.random.default_rng(0); held = {k: [] for k in ("va", "t", "fused")}; picks = []
        for _ in range(N_SPLITS):
            h = _halves(g, y, rng)                       # choose and fit on h, report on the other half
            if len(np.unique(y[h])) < 2 or len(np.unique(y[~h])) < 2:
                continue
            v, _sc = select_variant(va[h], t[h], y[h], g[h], rng); par = fuse_fit(va[h], t[h], y[h]); picks.append(v)
            held["fused"].append(_auc(y[~h], fuse(v, par, va[~h], t[~h]))); held["va"].append(_auc(y[~h], va[~h])); held["t"].append(_auc(y[~h], t[~h]))
        sel = [select_variant(va, t, y, g, np.random.default_rng(s))[1] for s in range(N_SPLITS)]
        mean_sc = {v: float(np.nanmean([s_[v] for s_ in sel])) for v in VARIANTS}; variant = max(VARIANTS, key=lambda v: mean_sc[v]); par = fuse_fit(va, t, y)
        out["modes"][name] = dict(variant=variant, par=par, ref_fused=np.sort(fuse(variant, par, va, t)).tolist(), auc_va_all_rows=_auc(y, va),
                                  auc_variants_crossfit=mean_sc, picked_in_splits={v: picks.count(v) for v in VARIANTS if v in picks},
                                  auc_held_half={k: float(np.mean(x)) if x else None for k, x in held.items()}, n_splits=len(picks))
    json.dump(out, open(F(task, "fusion"), "w"))
    print(f"FUSION_OK {task}: n {len(y)}, groups {out['n_groups']} | " + " | ".join(
        f"{n}: {m['variant']} held-half fused {m['auc_held_half']['fused']:.4f} (va {m['auc_held_half']['va']:.4f}, t {m['auc_held_half']['t']:.4f})" for n, m in out["modes"].items()), flush=True)


# ------------------------------------------------------------------ combine
def cmd_combine(a):
    import joblib
    task = a.task; M = meta_of(task); t = get(task); rows = jl(a.inp); A = np.load(a.a, allow_pickle=True); mode = str(A["mode"])
    ids = [str(r["id"]) for r in rows]; ap = {str(d): i for i, d in enumerate(A["ids"])}       # rows are matched by id; the input may be a subset of what was judged
    assert all(i in ap for i in ids), "an input row has no judge scores"
    ai = np.array([ap[i] for i in ids]); Xb, Xm = np.asarray(A["X_base"], float)[ai], np.asarray(A["X_mined"], float)[ai]
    items = t["prep"](_strip(rows)); V = np.asarray(t["v"](items), float)
    C = assemble(task, t["fix_base"], M["base_names"], M["mined_cols"], M["a_names"], V, Xb, Xm)
    H = joblib.load(F(task, "heads"))["heads"]; head = H["va_full" if mode == "full" else "va_top"]
    v = head_predict(H["v"], C); va = head_predict(head, C); res = dict(v=v, va=va)
    if a.dense:
        D = json.load(open(a.dense)); dp = {str(d): i for i, d in enumerate(D["ids"])}; assert all(i in dp for i in ids), "an input row has no dense score"
        tt = np.asarray(D["mean"], float)[[dp[i] for i in ids]]; res["t"] = 1 - tt if M["flip"] else tt
    fz = json.load(open(F(task, "fusion")))["modes"][mode] if F(task, "fusion").exists() else None
    if fz and "t" in res:
        res["fused"] = fuse(fz["variant"], fz["par"], va, res["t"])
        res["fused_pct_of_humans"] = _pct(fz["ref_fused"], res["fused"]); res["va_pct_of_humans"] = _pct(fz["par"]["ref_va"], va); res["t_pct_of_humans"] = _pct(fz["par"]["ref_t"], res["t"])
    names = {c["key"]: c["name"] for c in M["criteria"]}; sel = [str(s) for s in A["sel"]]
    val = lambda i, s: (Xb if s.startswith("base:") else Xm)[i, int(s.split(":")[1])]
    with open(a.out, "w") as f:
        for i, r in enumerate(rows):
            o = dict(id=r["id"], task=task, mode=mode, **{k: round(float(x[i]), 5) for k, x in res.items()}, **({"fused_variant": fz["variant"]} if fz and "t" in res else {}))
            o["criteria"] = {names[s]: (None if np.isnan(val(i, s)) else float(val(i, s))) for s in sel}
            f.write(json.dumps(o) + "\n")
    print(f"COMBINE_OK {task} ({mode}): {len(rows)} texts -> {a.out}; means " + ", ".join(f"{k} {float(np.mean(x)):.3f}" for k, x in res.items()), flush=True)


# ------------------------------------------------------------------ check
def cmd_check(a):
    """reference rows recomputed by this pipeline against what is stored for them: judge columns against the frame, dense
    probabilities against the generated-text pipeline's files, and the AUC of each score on the rows recomputed"""
    task = a.task; M = meta_of(task); t = get(task); z = np.load(F(task, "frame"), allow_pickle=True); pos = {str(d): i for i, d in enumerate(z["ids"])}
    refs = {str(r["id"]): r for r in jl(F(task, "refs"))}; A = np.load(a.a, allow_pickle=True); ids = [str(i) for i in A["ids"]]; rows = [refs[i] for i in ids]
    items = t["prep"](_strip(rows)); V = np.asarray(t["v"](items), float)
    C = assemble(task, t["fix_base"], M["base_names"], M["mined_cols"], M["a_names"], V, A["X_base"], A["X_mined"]); S = z["bank"][[pos[r["frame_id"]] for r in rows]]
    sel = set(str(s) for s in A["sel"]); cols = [j for j, s in enumerate(M["src"]) if s in sel]; c, s_ = C[:, cols], S[:, cols]; both = ~np.isnan(c) & ~np.isnan(s_)
    rep = dict(task=task, n_rows=len(rows), n_cols=len(cols), judge_nan_pattern_agree=float((np.isnan(c) == np.isnan(s_)).mean()),
               judge_equal_frac=float(np.isclose(c[both], s_[both], atol=1e-6).mean()) if both.any() else None,
               judge_mean_abs_diff=float(np.abs(c[both] - s_[both]).mean()) if both.any() else None, stored_nan_rate=float(np.isnan(s_).mean()))
    if a.dense:
        import csv
        D = json.load(open(a.dense)); d = dict(zip(D["ids"], D["mean"])); st = {}
        for f in sorted(PE.glob(f"dense_scores_{task}__*.csv")):
            for r in csv.DictReader(open(f)):
                if r["kind"] == "real":
                    st.setdefault(r["id"], float(r["dense_prob"]))
        com = [i for i in D["ids"] if i in st]
        if com:
            x, w = np.array([d[i] for i in com]), np.array([st[i] for i in com])
            rep["dense"] = dict(n=len(com), max_abs_diff=float(np.abs(x - w).max()), corr=float(np.corrcoef(x, w)[0, 1]))
        y = np.array([refs[i]["y_pref"] for i in D["ids"]]); tt = np.asarray(D["mean"]); rep["dense_auc_on_refs"] = _auc(y, 1 - tt if M["flip"] else tt)
        rep["dense_registered_auc"] = M["dense"]["registered_auc"]
    json.dump(rep, open(Path(a.a).with_suffix(".check.json"), "w"), indent=1); print("CHECK", json.dumps(rep), flush=True)


def cmd_describe(a):
    M = meta_of(a.task); print(json.dumps({k: M[k] for k in ("task", "domain", "flip", "family", "n", "p", "nV", "fields", "max_model_len")}, indent=1))
    src = F(a.task, "examples") if F(a.task, "examples").exists() else F(a.task, "refs")
    if src.exists():
        print("input: one JSON object per line with \"id\" and the fields above, built as in this row:")
        r = jl(src)[0]; print(json.dumps({k: (v[:300] + " ..." if isinstance(v, str) and len(v) > 300 else v) for k, v in _strip([r])[0].items()}, indent=1))
    if F(a.task, "metrics").exists():
        R = json.load(open(F(a.task, "metrics")))
        print(f"held-out AUC: V {R['v']['auc']:.3f}, VA full {R['va_full']['auc']:.3f}, VA top-{R['k']} {R['va_top_nested']['auc']:.3f}; top criteria:")
        for c in R["ranking"][:R["k"]]:
            print(f"  {c['importance']:+.4f}  {c['name']}")


def cmd_make_examples(a):
    """the n shortest reference rows of each label (text of at least 200 characters where there are any; fields only): the rows the package's self-test scores"""
    rows = jl(F(a.task, "refs")); size = lambda r: len(json.dumps(_strip([r])[0])); pick = []
    for y in (1, 0):
        c = [r for r in rows if r["y_pref"] == y]; long = [r for r in c if len(str(r.get("text", r.get("body", "")))) >= 200]
        pick += sorted(long if len(long) >= a.n else c, key=size)[:a.n]
    with open(F(a.task, "examples"), "w") as f:
        for r in pick:
            f.write(json.dumps(_strip([r])[0]) + "\n")
    print(f"EXAMPLES_OK {a.task}: {len(pick)} rows, {sum(size(r) for r in pick)} characters", flush=True)


def cmd_selftest(a):
    """scores of the example rows (combine's output) against the expected ones shipped with the package"""
    got = {str(r["id"]): r for r in jl(a.scores)}; exp = {str(r["id"]): r for r in jl(F(a.task, "expected"))}; assert set(got) == set(exp), "different rows"
    d = {k: max(abs(got[i][k] - exp[i][k]) for i in exp) for k in ("v", "va", "t", "fused") if all(k in exp[i] and k in got[i] for i in exp)}
    crit = [(got[i]["criteria"].get(c), v) for i in exp for c, v in exp[i]["criteria"].items()]; same = float(np.mean([g == v for g, v in crit])) if crit else None
    ok = all(v <= a.tol for v in d.values()) and (same is None or same >= .98)
    print(("SELFTEST_OK " if ok else "SELFTEST_FAILED ") + f"{a.task}: max abs difference " + ", ".join(f"{k} {v:.4f}" for k, v in d.items()) + f"; criterion scores equal {same}", flush=True)
    sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    def P(name, fn, *args):
        p = sub.add_parser(name); p.set_defaults(fn=fn)
        for flags, kw in args:
            p.add_argument(*flags, **kw)
        return p
    T_ = (("--task",), dict(required=True))
    P("list", lambda a: print("\n".join(tasks())))
    P("describe", cmd_describe, T_); P("export-frame", cmd_export, T_); P("fit", cmd_fit, T_, (("--k",), dict(type=int, default=K_DEFAULT))); P("fit-fusion", cmd_fit_fusion, T_, (("--dense",), dict()))
    SET = ((("--set",), dict(choices=["refs", "examples"], default=None)), (("--n",), dict(type=int, default=0)))
    P("a", cmd_a, T_, (("--in",), dict(dest="inp")), (("--out",), dict(required=True)), (("--mode",), dict(choices=["top", "full"], default="top")), *SET,
      (("--util",), dict(type=float, default=.45)), (("--max-num-seqs",), dict(type=int, default=128)), (("--chunk",), dict(type=int, default=20000)), (("--build-only",), dict(action="store_true")))
    P("dense", cmd_dense, T_, (("--in",), dict(dest="inp")), (("--out",), dict()), (("--refs",), dict(action="store_true")), *SET, (("--batch-size",), dict(type=int, default=32)))
    P("combine", cmd_combine, T_, (("--in",), dict(dest="inp", required=True)), (("--a",), dict(required=True)), (("--dense",), dict()), (("--out",), dict(required=True)))
    P("check", cmd_check, T_, (("--a",), dict(required=True)), (("--dense",), dict()))
    P("make-examples", cmd_make_examples, T_, (("--n",), dict(type=int, default=2)))
    P("selftest", cmd_selftest, T_, (("--scores",), dict(required=True)), (("--tol",), dict(type=float, default=.02)))
    a = ap.parse_args(); a.fn(a)


if __name__ == "__main__":
    main()
