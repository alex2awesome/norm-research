#!/usr/bin/env python3
"""Pool extension, 2026-11-15 builds: further labels on r/WritingPrompts stories (Fiction).

  wp_award     the story received a Reddit award (gilded or any award), against the other stories of the same prompt post

The sibling is the first-wave task cw_community (story upvotes; no registry entry). wp_award takes its instruments unchanged:
the 45-criterion story bank (datasets/creative-writing/va_bank_v2/rubrics_initial.jsonl, base criteria only, no mining campaign),
its judge prompt (system prompt, "WRITING PROMPT: ... STORY: ..." context with the 1,200-character prompt cut and the 6,000-character
middle omission, the CRITERION / DESCRIPTION / GUIDANCE block, parser) read by name from its scorer
closure/cw_community/stage0_score_ext_gemma.py, its 15 V features (va_bank_v2/v_features.py, on the story), and its dense rendering
"PROMPT: <prompt>\\n\\nSTORY: <story>" (the modelling-file text) at max_length 1024.

Population, label, leakage screen and split: datasets/creative-writing/wp_award/va/build_wp_award_inputs.py (4,808 stories of 1,355
prompt posts, 1,527 positive; split by prompt post about 70/15/15). Frame = the 1,501 eval + test rows (496 positive), judged by
va/score_wp_award_bank.py; the articulated head is select_ext's grouped cross-fit on them. Dense = Llama-3.1-8B LoRA, recipe of
record, seeds 42, 1, 2, dense score = their mean probability (dense_standard/run_wp_award_dense.sh).

Prompts and candidates = cw_community's second generation pool set (rung2_generate_v2.py --prompt-list rung2_e2_prompts.json: 402
held-out prompt posts of cw_community, Qwen2.5-14B and Phi-4, six conditions each: rung2/rung2v2_candidates_<family>_e2.csv). No new
generation. Pools = the 150 first, in pick_pools order, of the 339 of those prompt posts that are not in wp_award's training split
(63 are). Non-content cues: human stories and candidates go through ONE function, clean_story of
datasets/creative-writing/wp_award/va/build_wp_award_inputs.py (read by name): editor artefacts (zero-width characters, non-breaking
spaces, their entities) and trailing sign-off lines (links, r/ u/ mentions, requests to follow or read more) are removed; the
population file stores cleaned stories, body() cleans each candidate (39 of the sibling's 4,824 stored candidates change, 38 of them
only by artefacts). The candidate text is then rendered exactly as the sibling renders a story (judge: rung2_score_bank_cw.py;
dense: rung2_dense_score_cands.py); `python3 t2_wpextra.py --cands-reuse` checks this candidate by candidate. Candidates are judged afresh
by score_bank_ext: cw_community has no bank_scores_<task>__open.npz for base_from (its stored candidate scores,
rung2/rung2_e2_bank_scores_cw.npz, are compared with the fresh ones by --stored-check once the judge has run).

Not built: wp_removal (moderator removals on r/WritingPrompts): see the build report. In datasets/creative-writing/wp_removals_raw the
prospective labels after 2026-09-01 are all "absent" (1,120 of 1,120 checks: the labeller stopped seeing comments), the earlier
"absent" state (86) does not separate moderator removal from author deletion, and the 414 retrospective texts are 84% under 100 words.

  python3 t2_wpextra.py --parity          judge prompts and V of 3 reference rows against the sibling's own builders
  python3 t2_wpextra.py --cands-reuse     candidate texts: wp_award rendering == the sibling's rendering, for every candidate
  python3 t2_wpextra.py --stored-check    rows with stored cw_community scores (byte-identical input); after the GPU runs, agreement
"""
from __future__ import annotations

import ast, csv, gzip, json, os, sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import tasks2 as T2

REG, GEN, POOLS = {}, {}, {}
CW = T2.REPO / "datasets/creative-writing"
CWC = T2.CL / "cw_community"
STAGE0 = CWC / "stage0_score_ext_gemma.py"                       # the sibling's scorer of record for its population extension
VAG = T2.REPO / "datasets/va_gemma_banks/score_va_gemma_banks.py"  # the sibling's scorer of its first 2,000 rows (build_creative)
R2CW = T2.R2 / "rung2_score_bank_cw.py"                          # the sibling's candidate scorer (judge)
R2DN = T2.R2 / "rung2_dense_score_cands.py"                      # the sibling's candidate scorer (dense)
VF = CW / "va_bank_v2/v_features.py"
WA = CW / "wp_award"
WA_POP = WA / "va/wp_award_population.csv.gz"
WA_BUILDER = WA / "va/build_wp_award_inputs.py"                 # clean_story: the non-content cue removal of human rows AND candidates
WA_BANK = os.environ.get("WP_AWARD_BANK_DIR", "datasets/creative-writing/wp_award/va/bank_gemma4")   # relative to the repo; the env var is for CPU layout tests
_SEEDS = tuple(int(s) for s in __import__("os").environ.get("T2_DENSE_SEEDS", "42").replace(",", " ").split())   # 2026-11-16: seed 42 only (the single-seed model most tasks use); T2_DENSE_SEEDS="42 1 2" restores the 3-seed mean
WA_RUNS = [f"datasets/creative-writing/wp_award/dense_standard/rm_out_seed{s}_retrain20261115" for s in _SEEDS]
E2_CANDS = {"qwen14b": "rung2v2_candidates_qwen14b_e2.csv", "phi4": "rung2v2_candidates_phi4_e2.csv"}
E2_PROMPTS = T2.R2 / "rung2_e2_prompts.json"
EXT_POOLSET = "wp_stories"                                      # 2026-11-25: the scaling generators' prompt set on wp_award's pools (t2_first5.py)
FRAME_SPLITS = ("eval", "test")
_C = {}


# ------------------------------------------------------------------ helpers
def _fn_stmts(path, fn_name, starts):
    """statements of function `fn_name` in `path` whose source text starts with one of `starts` (outermost first) -> compiled code"""
    src = Path(path).read_text(); tree = ast.parse(src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fn_name)
    out = {}
    for node in ast.walk(fn):
        if isinstance(node, ast.stmt):
            s = ast.get_source_segment(src, node) or ""
            for p in starts:
                if s.startswith(p) and p not in out:
                    out[p] = compile(ast.Module([node], []), str(path), "exec")
    missing = [p for p in starts if p not in out]
    assert not missing, f"{path}: {fn_name}() has no statement starting with {missing}"
    return out


class _Rows:
    """the minimal DataFrame stand-in the sibling's statements read: df.itertuples() -> rows with .prompt / .story; df.story"""
    def __init__(self, rows):
        self.rows = [SimpleNamespace(prompt=r["prompt"], story=r["story"]) for r in rows]
        self.story = [r["story"] for r in rows]

    def itertuples(self):
        return iter(self.rows)


def _judge():
    """(names of stage0_score_ext_gemma.py, rubrics, criterion blocks): the bank and blocks are its own main() statements"""
    if "J" not in _C:
        S = T2.E().names_from(STAGE0, ["SYS_CW", "TRUNCATE_SOURCE_CHARS", "TRUNCATE_HEAD_CHARS", "TRUNCATE_TAIL_CHARS", "TRUNCATION_MARKER",
                                       "CW_PROMPT_CHARS", "parse_tok", "_trunc", "ctx"])
        st = _fn_stmts(STAGE0, "main", ["rubrics = [", "blocks = ["])
        ns = dict(S, REPO=T2.REPO); exec(st["rubrics = ["], ns); exec(st["blocks = ["], ns)
        _C["J"] = (S, ns["rubrics"], ns["blocks"])
    return _C["J"]


def _clean():
    """the population builder's clean_story, read by name (the builder itself imports pandas; this does not)"""
    if "clean" not in _C:
        names = T2.E().names_from(WA_BUILDER, ["CLEAN_NAMES"])["CLEAN_NAMES"]
        _C["clean"] = T2.E().names_from(WA_BUILDER, names)["clean_story"]
    return _C["clean"]


def _vf():
    if "vf" not in _C:
        _C["vf"] = T2.mod(VF, "vf_t2_wpextra")
    return _C["vf"]


def _rank_auc(y, s):
    """Mann-Whitney AUC with average ranks for ties (numpy only: the registry is also built in the judge's environment)"""
    y = np.asarray(y, int); s = np.asarray(s, float)
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    r = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]; n1 = int(y.sum()); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


# ------------------------------------------------------------------ wp_award
def _pop():
    if "pop" not in _C:
        with gzip.open(WA_POP, "rt", newline="") as f:
            _C["pop"] = list(csv.DictReader(f))
    return _C["pop"]


def _held():
    return [r for r in _pop() if r["split"] in FRAME_SPLITS]


def _cand_rows(sources):
    """the sibling's stored candidates. newline="": a story keeps its \\r\\n exactly as the sibling's pandas read kept it.
    2026-11-25: a source that is not a stored E2 file is read from candidates_<EXT_POOLSET>_<source>.csv here when that file exists (the
    scaling generators' output on these pools, t2_first5.py), in the same row format; otherwise it is skipped as before"""
    out = []
    for s in sources:
        if s not in E2_CANDS:
            f = T2.HERE / f"candidates_{EXT_POOLSET}_{s}.csv"
            if f.exists():
                k = f"cands_ext_{s}"
                if k not in _C:
                    with open(f, newline="") as fh:
                        _C[k] = [dict(cand_id=r["cand_id"], prompt_id=r["pool_id"], family=r["family"], condition=r["condition"], story=r["text"])
                                 for r in csv.DictReader(fh)]
                out += _C[k]
            continue                                  # no Codex candidates exist for this pool set
        k = f"cands_{s}"
        if k not in _C:
            with open(T2.R2 / E2_CANDS[s], newline="") as f:
                _C[k] = list(csv.DictReader(f))
        out += _C[k]
    return out


def _wp_award():
    def pools():
        if "pools" not in _C:
            tr = {r["prompt_id"] for r in _pop() if r["split"] == "train"}
            prompt = {}
            for r in _cand_rows(E2_CANDS):
                assert prompt.setdefault(r["prompt_id"], r["prompt"]) == r["prompt"], f"two prompt texts for {r['prompt_id']}"
            ids = json.load(open(E2_PROMPTS))["prompt_ids"]
            assert set(ids) == set(prompt), "candidate files and rung2_e2_prompts.json hold different prompt posts"
            _C["pools"] = T2.pick_pools("wp_award", [dict(pool_id=p, prompt=prompt[p]) for p in ids if p not in tr])
        return _C["pools"]

    def cands(sources):
        return [dict(cand_id=r["cand_id"], pool_id=r["prompt_id"], family=r["family"], condition=r["condition"], text=r["story"])
                for r in _cand_rows(sources)]

    def body(p, raw):                                 # the stored story (stripped at generation) through the population's clean_story
        c = _clean()(raw) if raw else ""
        return c if c.strip() else ""

    def item(p, body):
        return dict(prompt=p["prompt"], story=body, text=f"PROMPT: {p['prompt']}\n\nSTORY: {body}")

    def refs():
        rows = T2.pick("wp_award", [dict(id=r["id"], y=int(r["label"]), prompt=r["prompt"], story=r["story"], text=r["text"]) for r in _held()])
        cl = _clean(); bad = [r["id"] for r in rows if cl(r["story"]) != r["story"]]
        assert not bad, f"reference rows not cleaned by clean_story: {bad[:3]} (rebuild the population)"
        return rows

    def spec():
        S, rubrics, blocks = _judge()
        return dict(base=rubrics, bb=blocks, mined=[], p_mined=None, parse_mined=None, parse_base=S["parse_tok"], max_model_len=6144,
                    p_base=lambda it, b: f"{S['SYS_CW']}\n\n{S['ctx'](it['prompt'], it['story'])}\n\n{b}")

    def v(items):                                     # stage0's V statement: vf.feature_vector(str(story))
        vf = _vf()
        return np.array([vf.feature_vector(str(it["story"])) for it in items], float)

    def frame():
        rows = _held(); ids = [r["id"] for r in rows]
        fr = T2.shard_frame(WA_BANK, "wp_award", "award", ids)
        assert fr["ids"] == ids and list(fr["y"]) == [int(r["label"]) for r in rows] and list(fr["groups"]) == [r["prompt_id"] for r in rows], \
            "stored bank does not hold the frame rows, labels and groups in order"
        return fr

    def registered_auc():
        P, Y = [], None
        for run in WA_RUNS:
            fs = [T2.REPO / run / f"preds_{s}.csv" for s in ("eval", "test")]
            if not all(f.exists() for f in fs):
                print(f"[wp_award] no eval-pass preds under {run}: registered dense AUC = nan (run dense_standard/run_wp_award_dense.sh)", file=sys.stderr)
                return float("nan")
            d = [r for f in fs for r in csv.DictReader(open(f))]; y = [int(r["judgement"]) for r in d]
            assert Y is None or y == Y, f"{run}: preds rows differ from the other seeds'"
            Y = y; P.append([float(r["prob"]) for r in d])
        want = [int(r["label"]) for s in ("eval", "test") for r in _pop() if r["split"] == s]
        assert Y == want, "preds rows are not the held-out rows in split-file order"
        return round(_rank_auc(Y, np.mean(P, axis=0)), 4)

    return dict(domain="Fiction", flip=False, pools=pools, cands=cands, body=body, item=item, refs=refs, spec=spec, v=v, frame=frame,
                dense=([f"{r}/best_model" for r in WA_RUNS], 1024, registered_auc()))


REG["wp_award"] = _wp_award


# ------------------------------------------------------------------ checks (CPU)
def parity(n_rows=3):
    """judge prompts and V of n_rows reference rows: spec() == the sibling's own builders, executed on the rows
      (a) stage0_score_ext_gemma.py main(): rubrics, blocks, the convs loop, the V statement
      (b) score_va_gemma_banks.py build_creative() (rubrics, blocks, ctx) + score_bank() (the convs loop)"""
    T = T2.get("wp_award"); sp = T["spec"](); refs = T["refs"]()[:n_rows]; E_ = T2.E()
    st = _fn_stmts(STAGE0, "main", ["rubrics = [", "blocks = [", "for r in df.itertuples():", "V = np.array("])
    S = E_.names_from(STAGE0, ["SYS_CW", "TRUNCATE_SOURCE_CHARS", "TRUNCATE_HEAD_CHARS", "TRUNCATE_TAIL_CHARS", "TRUNCATION_MARKER", "CW_PROMPT_CHARS", "_trunc", "ctx"])
    ns = dict(S, REPO=T2.REPO); exec(st["rubrics = ["], ns); exec(st["blocks = ["], ns)
    assert [m["name"] for m in ns["rubrics"]] == [m["name"] for m in sp["base"]] and ns["blocks"] == sp["bb"], "stage0: bank or blocks differ"
    ns.update(df=_Rows(refs), convs=[]); exec(st["for r in df.itertuples():"], ns)
    mine = [sp["p_base"](r, b) for r in refs for b in sp["bb"]]
    assert [c[0]["content"] for c in ns["convs"]] == mine, "stage0: base prompts differ"
    ns.update(vf=_vf()); exec(st["V = np.array("], ns)
    assert np.array_equal(np.asarray(ns["V"], float), T["v"](refs)), "stage0: V block differs"
    # (b) the scorer of the sibling's first 2,000 rows
    B = E_.names_from(VAG, ["SYS_CW", "TRUNCATE_SOURCE_CHARS", "TRUNCATE_HEAD_CHARS", "TRUNCATE_TAIL_CHARS", "TRUNCATION_MARKER", "CW_PROMPT_CHARS", "_cw_trunc"])
    bc = _fn_stmts(VAG, "build_creative", ["rubrics = [", "blocks = [", "def ctx(r):"]); sb = _fn_stmts(VAG, "score_bank", ["for r in srows:"])
    nb = dict(B, CW_DIR=CW); exec(bc["rubrics = ["], nb); exec(bc["blocks = ["], nb); exec(bc["def ctx(r):"], nb)
    assert nb["blocks"] == sp["bb"] and B["SYS_CW"] == S["SYS_CW"], "score_va_gemma_banks: blocks or system prompt differ"
    nb.update(bank=dict(ctx=nb["ctx"], sys=nb["SYS_CW"]), srows=[dict(prompt=r["prompt"], story=r["story"]) for r in refs], convs=[])
    exec(sb["for r in srows:"], nb)
    assert [c[0]["content"] for c in nb["convs"]] == mine, "score_va_gemma_banks: base prompts differ"
    print(f"[parity] wp_award: {len(mine)} base prompts ({len(sp['bb'])} criteria) of {len(refs)} reference rows are byte-identical to "
          f"stage0_score_ext_gemma.py main() and to score_va_gemma_banks.py build_creative()/score_bank(); V block ({len(T['v'](refs)[0])} "
          f"features) identical to stage0's V statement; ids {[r['id'] for r in refs]}", flush=True)


def cands_reuse(sources=("qwen14b", "phi4")):
    """for every candidate of the 150 pools: wp_award's judge prompts (45 criteria) and dense text == the sibling's, built by its own
    statements from its own read of the candidate file (rung2_score_bank_cw.py main(), rung2_dense_score_cands.py main()) after the
    story column of that read is passed through clean_story; and how many candidates clean_story changes (with what it removed)"""
    import pandas as pd
    T = T2.get("wp_award"); sp = T["spec"](); pools = {p["pool_id"]: p for p in T["pools"]()}; E_ = T2.E(); cl = _clean()
    R = E_.names_from(R2CW, ["SYS_CW", "TRUNCATE_SOURCE_CHARS", "TRUNCATE_HEAD_CHARS", "TRUNCATE_TAIL_CHARS", "TRUNCATION_MARKER", "CW_PROMPT_CHARS",
                             "_trunc", "ctx", "build_blocks"], extra=dict(HERE=T2.R2, CWD_=CWC, REPO=T2.REPO))
    _, _, judge_names, blocks = R["build_blocks"]()
    nb = len(sp["bb"]); assert judge_names[:nb] == [m["name"] for m in sp["base"]] and blocks[:nb] == sp["bb"], "rung2 cw bank: base blocks differ"
    sj = _fn_stmts(R2CW, "main", ["df = pd.read_csv(", "convs = [["]); sd = _fn_stmts(R2DN, "main", ["df = pd.read_csv(", "texts = ["])
    n = same_j = same_d = 0; bad = []; changed = []
    for s in sources:
        f = T2.R2 / E2_CANDS[s]
        nj = dict(R, pd=pd, a=SimpleNamespace(cands=str(f)), blocks=blocks[:nb]); exec(sj["df = pd.read_csv("], nj)
        nd = dict(pd=pd, a=SimpleNamespace(cands=str(f))); exec(sd["df = pd.read_csv("], nd)
        mine = {c["cand_id"]: c for c in T["cands"]([s])}
        keep = [i for i, pid in enumerate(nj["df"].prompt_id.astype(str)) if pid in pools]
        dj = nj["df"].iloc[keep].copy(); dd = nd["df"].iloc[keep].copy()
        for k_, (cid, st_) in enumerate(zip(dj.cand_id.astype(str), dj.story.astype(str))):
            c_ = cl(st_)
            if c_ != st_:
                changed.append((cid, repr(st_.rstrip()[len(c_):].strip()[:120]) if st_.rstrip().startswith(c_) else "artefact characters only"))
        dj["story"] = dj.story.map(lambda x: cl(str(x))); dd["story"] = dd.story.map(lambda x: cl(str(x)))
        nd["df"] = dd; exec(sd["texts = ["], nd)
        for k in range(len(dj)):
            cid = str(dj.cand_id.iloc[k]); c = mine[cid]; p = pools[c["pool_id"]]; b_ = T["body"](p, c["text"]); it = T["item"](p, b_)
            nj["df"] = dj.iloc[k:k + 1]; exec(sj["convs = [["], nj)
            ok_j = [x[0]["content"] for x in nj["convs"]] == [sp["p_base"](it, b) for b in sp["bb"]]
            ok_d = nd["texts"][k] == it["text"]
            n += 1; same_j += ok_j; same_d += ok_d
            if not (ok_j and ok_d):
                bad.append(cid)
    print(f"[cands-reuse] wp_award: {len(pools)} pools, {n} stored candidates ({', '.join(sources)}); clean_story changes {len(changed)} of them "
          f"{changed}; on the cleaned text, judge prompts identical to rung2_score_bank_cw.py for {same_j} of {n} (x {nb} criteria), dense text "
          f"identical to rung2_dense_score_cands.py for {same_d} of {n}{'; differing: ' + str(bad[:5]) if bad else ''} -> "
          f"{'reuse is valid (no generation)' if not bad else 'NOT byte-identical'}", flush=True)
    return n, same_j, same_d


def stored_check():
    """frame rows that carry stored cw_community judge scores whose judge INPUT is byte-identical to wp_award's (so the prompt is: the
    builder is the same, see --parity): cw_ext rows = stage0's own read of cw_ext_to_score.csv; first-2,000 rows = id match (the id holds
    sha1(text)[:10]; the source file is on sk3 only). Once va/bank_gemma4 and bank_scores_wp_award__open.npz exist, the cell agreement of
    the fresh scores with the stored ones (frame rows; candidates against rung2_e2_bank_scores_cw.npz)."""
    import pandas as pd
    held = {r["id"]: r for r in _held()}
    st = _fn_stmts(STAGE0, "main", ["df = pd.read_csv("])
    ns = dict(pd=pd, a=SimpleNamespace(rows=str(CWC / "cw_ext_to_score.csv"))); exec(st["df = pd.read_csv("], ns); d = ns["df"]
    ext = {str(i): (str(p), str(s)) for i, p, s in zip(d.id, d.prompt, d.story)}
    z = np.load(CWC / "cw_ext_scores.npz", allow_pickle=True); zpos = {str(i): k for k, i in enumerate(z["ids"])}
    ok_ext = [i for i in held if i in ext and ext[i] == (held[i]["prompt"], held[i]["story"])]
    bad_ext = [i for i in held if i in ext and i not in ok_ext]
    m = json.loads((T2.REPO / "outputs/va_gemma_banks/creative_writing_meta.json").read_text()); orig = set(m["item_ids"])
    ok_orig = [i for i in held if i in orig]
    print(f"[stored-check] wp_award frame rows {len(held)}: with stored cw_community base scores and a byte-identical judge input: "
          f"{len(ok_ext)} (stage0 extension rows; {len(bad_ext)} more with a differing input) + {len(ok_orig)} (first 2,000 rows, id match) "
          f"= {len(ok_ext) + len(ok_orig)} rows, {(len(ok_ext) + len(ok_orig)) * 45} prompts. Not reused: the frame is judged in one run", flush=True)
    rep = {}
    out = T2.REPO / WA_BANK
    if (out / "wp_award_meta.json").exists():
        s = T2.load_shards(WA_BANK, "wp_award"); sp_ = {d_: k for k, d_ in enumerate(s["ids"])}
        A = np.vstack([np.asarray(z["X"][zpos[i]], float) for i in ok_ext]) if ok_ext else np.zeros((0, 45))
        F = np.vstack([s["X"][sp_[i]] for i in ok_ext]) if ok_ext else np.zeros((0, 45))
        if len(ok_orig):
            sh = {}
            for k in range(4):
                zz = np.load(T2.REPO / f"outputs/va_gemma_banks/creative_writing_shard{k}.npz", allow_pickle=True)
                sh.update({str(i): np.asarray(x, float) for i, x in zip(zz["ids"], zz["X"])})
            A = np.vstack([A] + [sh[i][None] for i in ok_orig]); F = np.vstack([F] + [s["X"][sp_[i]][None] for i in ok_orig])
        both = ~np.isnan(A) & ~np.isnan(F)
        rep["frame"] = dict(rows=int(len(A)), equal_frac=round(float((A[both] == F[both]).mean()), 4) if both.any() else None,
                            nan_pattern_agree=round(float((np.isnan(A) == np.isnan(F)).mean()), 4) if len(A) else None)
    bf = T2.HERE / "bank_scores_wp_award__open.npz"
    if bf.exists():
        zb = np.load(bf, allow_pickle=True); ze = np.load(T2.R2 / "rung2_e2_bank_scores_cw.npz", allow_pickle=True)
        ep = {str(c): k for k, c in enumerate(ze["cand_ids"])}
        rows = [(k, ep[str(i)]) for k, (i, kd) in enumerate(zip(zb["ids"], zb["kind"])) if kd == "gen" and str(i) in ep]
        Fb = np.asarray(zb["X_base"], float)[[a for a, _ in rows]]; Ab = np.asarray(ze["X"], float)[[b for _, b in rows]][:, :Fb.shape[1]]
        both = ~np.isnan(Ab) & ~np.isnan(Fb)
        rep["candidates"] = dict(rows=len(rows), equal_frac=round(float((Ab[both] == Fb[both]).mean()), 4), nan_pattern_agree=round(float((np.isnan(Ab) == np.isnan(Fb)).mean()), 4))
    if rep:
        print(f"[stored-check] fresh vs stored cells: {json.dumps(rep)}", flush=True)
    return rep


if __name__ == "__main__":
    if "--parity" in sys.argv:
        parity()
    if "--cands-reuse" in sys.argv:
        cands_reuse()
    if "--stored-check" in sys.argv:
        stored_check()
