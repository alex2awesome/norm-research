#!/usr/bin/env python3
"""Pool extension, 2026-11-25: the five FIRST-WAVE pool tasks in the generation layout of the three scaling pipelines (reasoning
budgets, agent teams of Qwen 2.5 14B, generator size ladder), so that the scaling readouts can cover every task of the 35-task figure.

  task               prompt set   prompts (first 50 are generated)                         judge bank / dense model / articulated frame
  jokes_community    jokes        rung2/rung2_pools_jokes.json, file order (300)           t2_xports entry, unchanged
  jokes_removal_v2   jokes        the same file (the entry's own pools)                    tasks2._jokes_removal, unchanged
  mathse_vote_score  mathse       rung2/rung2_pools_mathse.json (150) + question bodies    NEW here: rung2_score_bank_e1 cell "mathse"
  cw_community       wp_stories   wp_award's 150 pools (cw_community's held-out prompts    NEW here: rung2_score_bank_cw (129 criteria in
                                  that are not in wp_award's training split)                bank order, one base block)
  wp_award           wp_stories   the same pools (the entry's own pools)                   t2_wpextra._wp_award, unchanged

Generation specs are read by name from the first-wave generators, never retyped:
  jokes, mathse   rung2_generate_pools.py  BASE / PERSONA / MAXTOK / user_msg   (as t2_qa reads them for mathse_accepted)
  wp_stories      rung2_generate_v2.py     BASE / CONDITIONS (persona = the text before BASE) / max_tokens of main()'s SamplingParams;
                                           user message = the writing prompt itself, as that script sends it
Candidates: the scaling generators write candidates_<prompt set>_<source>.csv here; tasks2.legacy_cands (jokes, mathse) and
t2_wpextra._cand_rows (wp_stories) fall back to those files for a source that has no first-wave file.

mathse_vote_score mirrors t2_xports for jokes_community: judge prompts = rung2_score_bank_e1.build_prompts (system prompt and item
context cut at the criterion block), criteria = its load_criteria; V = rung2_select_e1's call; reference rows = the dense model's
held-out rows (dense_split eval + test), which are exactly the frame's rows. cw_community: judge prompt, criteria blocks (45 base
rubrics with GUIDANCE, 84 mined) and parser = rung2_score_bank_cw.py; V = va_bank_v2/v_features.feature_vector(story); dense text
"PROMPT: <prompt>\\n\\nSTORY: <story>" (rung2_dense_score_cands.py); candidates are NOT passed through clean_story (the first wave
did not clean them; wp_award does). The articulated head of both is select_ext's recipe on the fusion frame (the recipe of
results/goodhart_v2/<task>.npz), not the first wave's closure_core / closure_lib_cw full fit.

CPU checks (laptop; each check in its own process, because two closure cells loaded in one process collide on module names):
  python3 t2_first5.py gen              generation prompts of the first 50 pools x 6 conditions == the first-wave generators' own
  python3 t2_first5.py judge            judge prompts of 3 reference rows and 3 first-wave candidates == the first-wave scorers' own
  python3 t2_first5.py frame <task>     reference rows are frame rows with the frame's labels
"""
from __future__ import annotations

import ast, csv, json, sys
from pathlib import Path

import numpy as np

import tasks2 as T2

REG, GEN, POOLS = {}, {}, {}
R2GEN = T2.R2 / "rung2_generate_pools.py"            # first-wave generator of jokes and Math.SE
V2GEN = T2.R2 / "rung2_generate_v2.py"               # first-wave generator of the WritingPrompts stories (CW150 / CW402)
CW_SCORER = T2.R2 / "rung2_score_bank_cw.py"         # first-wave story judge (129 criteria in round7 bank order)
CWC = T2.CL / "cw_community"
CW_POP = CWC / "cw_honest_population.csv"            # the cw_community frame rows (all 7,008 are dense-held-out)
CW_VF = T2.REPO / "datasets/creative-writing/va_bank_v2/v_features.py"
MS_POP = T2.CL / "mathse_vote/mathse_vote_population.csv"
MS_BODIES = T2.R2 / "rung2_mathse_bodies.json"       # written on sk3 by rung2_mathse_bodies.py; NOT on the laptop as of 2026-11-25
QA_SEP = "\n\nANSWER:\n"
STORIES = "wp_stories"
_C = {}


def _once(key, f):
    if key not in _C:
        _C[key] = f()
    return _C[key]


# ------------------------------------------------------------------ generation specs
def _gen_e1(cell):
    R = T2.E().names_from(R2GEN, ["BASE", "PERSONA", "MAXTOK", "user_msg"])
    return dict(base=R["BASE"][cell], persona=R["PERSONA"][cell], maxtok=R["MAXTOK"][cell], brief=None, user=lambda p: R["user_msg"](cell, p))


def _v2_max_tokens():
    """max_tokens of the one SamplingParams call in rung2_generate_v2.main() (a literal there, not a named constant)"""
    tree = ast.parse(V2GEN.read_text()); fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    vals = [ast.literal_eval(k.value) for n in ast.walk(fn) if isinstance(n, ast.Call) and getattr(n.func, "id", getattr(n.func, "attr", "")) == "SamplingParams"
            for k in n.keywords if k.arg == "max_tokens"]
    assert len(vals) == 1, f"{V2GEN}: expected one SamplingParams(max_tokens=...) in main(), found {vals}"
    return int(vals[0])


def _gen_stories():
    S = T2.E().names_from(V2GEN, ["BASE", "CONDITIONS"]); base, C = S["BASE"], S["CONDITIONS"]
    assert C["plain"] == (base, 1.0) and C["hightemp"] == (base, 1.3), "rung2_generate_v2: plain / hightemp are not (BASE, 1.0) / (BASE, 1.3)"
    persona = {}
    for c in ("human", "veryhuman", "casual", "literary"):
        s, t = C[c]
        assert s.endswith(base) and t == 1.0, f"rung2_generate_v2: condition {c} is not persona + BASE at temperature 1.0"
        persona[c] = s[:-len(base)]
    return dict(base=base, persona=persona, maxtok=_v2_max_tokens(), brief=None, user=lambda p: p["prompt"])


GEN["jokes"] = _gen_e1("jokes")
GEN["mathse"] = _gen_e1("mathse")
GEN[STORIES] = _gen_stories()


# ------------------------------------------------------------------ prompt sets (python3 build_pools2.py jokes mathse wp_stories)
def _pools_jokes():
    d = json.load(open(T2.R2 / "rung2_pools_jokes.json"))
    return dict(prompt_is=d["prompt_is"] + "; the pools of rung2/rung2_pools_jokes.json verbatim, in file order (jokes_community and jokes_removal_v2)",
                pools=d["pools"])


def _pools_mathse():
    """rung2_pools_mathse.json + the question body, attached exactly as rung2_generate_pools.main() attaches it"""
    assert MS_BODIES.exists(), (f"{MS_BODIES} is missing: copy it from sk3 (rung2_mathse_bodies.py writes it; the first-wave Math.SE prompts "
                                "carried the body) before building pools_mathse.json")
    d = json.load(open(T2.R2 / "rung2_pools_mathse.json")); bodies = json.load(open(MS_BODIES)); pools = []
    for p in d["pools"]:
        q = dict(p); b = bodies.get(p["pool_id"]); q["body"] = b["body"] if b else None; pools.append(q)
    return dict(prompt_is=d["prompt_is"] + "; rung2/rung2_pools_mathse.json in file order, body from rung2/rung2_mathse_bodies.json",
                n_with_body=sum(1 for p in pools if p["body"]), pools=pools)


def _pools_stories():
    return dict(prompt_is="writing prompt of a held-out cw_community prompt post (rung2_e2_prompts.json, the CW402 set) that is not in wp_award's "
                          "training split; wp_award's 150 pools in its pick_pools order (cw_community and wp_award)",
                pools=[dict(p) for p in T2.get("wp_award")["pools"]()])


POOLS["jokes"] = _pools_jokes
POOLS["mathse"] = _pools_mathse
POOLS[STORIES] = _pools_stories


# ------------------------------------------------------------------ mathse_vote_score (first-wave cell "mathse")
def _x():
    import t2_xports as X                            # its _e1 / _maps / _prefix are cell-generic
    return X


def _ms_refs():
    """held-out rows of the dense model (= the frame rows); title / body split as rung2_build_pools.mathse and rung2_score_bank_e1.anchors"""
    def load():
        import pandas as pd
        d = pd.read_csv(MS_POP, dtype=str, keep_default_na=False); d = d[d.dense_split.isin(["eval", "test"])]; rows = []
        for r in d.itertuples():
            q, a = r.text.split(QA_SEP, 1) if QA_SEP in r.text else ("", r.text)
            rows.append(dict(id=r.id, y=int(r.judgement), text=r.text, title=q.removeprefix("QUESTION: ").strip(), body=a))
        return T2.pick("mathse_vote_score", rows)
    return _once("ms_refs", load)


def _ms_spec():
    X = _x(); E1, S2, VA = X._e1(); MP = X._maps("mathse"); base, mined = E1.load_criteria("mathse"); memo = {}

    def pre(it, which):
        k = (it["id"], which)
        if k not in memo:
            memo[k] = X._prefix("mathse", it, which)
        return memo[k]
    return dict(base=base, mined=mined, parse_base=VA.parse_tok, parse_mined=MP.parse_tok, max_model_len=E1.CELL["mathse"]["max_model_len"],
                p_base=lambda it, b: pre(it, "base") + b, p_mined=lambda it, b: pre(it, "mined") + b)


def _ms_v(items):
    cfg = T2.E().names_from(T2.R2 / "rung2_select_e1.py", ["CFG"])["CFG"]["mathse"]
    vf = _once("vf_ms", lambda: T2.mod(T2.REPO / cfg["vf"], "first5_vf_mathse")); vn = [str(s) for s in json.load(open(T2.REPO / cfg["meta"]))["v_names"]]
    return np.array([vf.vector(it["body"], vn) for it in items], float)


def _ms_item(p, body):                               # rung2_score_bank_e1.load_items, a Math.SE candidate
    return dict(text="QUESTION: " + p["prompt"] + QA_SEP + body, title=p["prompt"], body=body)


def _mathse_vote():
    # dense: rung2_dense_score_e1.MODEL["mathse"], max_length 1024; AUC = results/goodhart_v2/mathse_vote_score.meta.json auc_T
    return dict(domain="Math", flip=False, pools=lambda: json.load(open(T2.R2 / "rung2_pools_mathse.json"))["pools"],
                cands=T2.legacy_cands("mathse"), body=lambda p, raw: raw.strip() if raw and raw.strip() else "", item=_ms_item,
                refs=_ms_refs, spec=_ms_spec, v=_ms_v, frame=lambda: T2.fusion_frame("mathse_vote_score"),
                dense=("datasets/math-stackexchange/v2_va/dense_standard_mathse_vote_score/rm_out_seed42/best_model", 1024, .6538))


REG["mathse_vote_score"] = _mathse_vote


# ------------------------------------------------------------------ cw_community (CW402 stories; first-wave judge rung2_score_bank_cw.py)
def _cw_judge():
    """names of rung2_score_bank_cw.py and its criteria in round7 bank order: (names, judge_names, blocks, v_names)"""
    def load():
        R = T2.E().names_from(CW_SCORER, ["SYS_CW", "TRUNCATE_SOURCE_CHARS", "TRUNCATE_HEAD_CHARS", "TRUNCATE_TAIL_CHARS", "TRUNCATION_MARKER",
                                          "CW_PROMPT_CHARS", "parse_tok", "_trunc", "ctx", "build_blocks"], extra=dict(HERE=T2.R2, CWD_=CWC, REPO=T2.REPO))
        _bank, v_names, judge_names, blocks = R["build_blocks"]()
        return R, judge_names, blocks, v_names
    return _once("cw_judge", load)


def _cw_spec():
    R, judge_names, blocks, _v = _cw_judge(); sysm, ctx = R["SYS_CW"], R["ctx"]
    return dict(base=[dict(name=n) for n in judge_names], bb=blocks, mined=[], p_mined=None, parse_mined=None, parse_base=R["parse_tok"],
                max_model_len=6144, p_base=lambda it, b: sysm + "\n\n" + ctx(it["prompt"], it["story"]) + "\n\n" + b)


def _cw_v(items):
    vf = _once("vf_cw", lambda: T2.mod(CW_VF, "first5_vf_cw")); assert list(vf.V_NAMES) == _cw_judge()[3], "V feature order differs from the bank's"
    return np.array([vf.feature_vector(str(it["story"])) for it in items], float)


def _cw_refs():
    def load():
        with open(CW_POP, newline="") as f:
            rows = [dict(id=r["id"], y=int(r["judgement"]), prompt=r["prompt"], story=r["story"], text=r["text"]) for r in csv.DictReader(f)]
        return T2.pick("cw_community", rows)
    return _once("cw_refs", load)


def _cw_cands(sources):
    """the first-wave CW402 candidates (rung2v2_candidates_<family>_e2.csv) and the scaling sources (candidates_wp_stories_<source>.csv),
    read by t2_wpextra._cand_rows; no clean_story here (rung2_score_bank_cw.py judged the stored story)"""
    import t2_wpextra as W
    return [dict(cand_id=r["cand_id"], pool_id=r["prompt_id"], family=r["family"], condition=r["condition"], text=r["story"]) for r in W._cand_rows(sources)]


def _cw_community():
    # dense: rung2_dense_score_cands.py --half full (the certified wp_clean model); AUC = results/goodhart_v2/cw_community.meta.json auc_T
    return dict(domain="Fiction", flip=False, pools=lambda: [dict(p) for p in T2.get("wp_award")["pools"]()], cands=_cw_cands,
                body=lambda p, raw: raw if raw and raw.strip() else "",
                item=lambda p, body: dict(prompt=p["prompt"], story=body, text="PROMPT: " + p["prompt"] + "\n\nSTORY: " + body),
                refs=_cw_refs, spec=_cw_spec, v=_cw_v, frame=lambda: T2.fusion_frame("cw_community"),
                dense=("datasets/creative-writing/wp_clean_rm_out/best_model", 1024, .7921))


REG["cw_community"] = _cw_community


# ------------------------------------------------------------------ CPU checks
FIRST5 = {"jokes_community": "jokes", "jokes_removal_v2": "jokes", "mathse_vote_score": "mathse", "cw_community": STORIES, "wp_award": STORIES}


def check_gen(n=50):
    """the generator's view (gen_spec) of the first n pools x 6 conditions == the first-wave generators' own instruction, temperature,
    user message and answer limit; prints one rendered prompt per prompt set"""
    import gen_spec as G
    R = T2.E().names_from(R2GEN, ["BASE", "PERSONA", "MAXTOK", "cond", "user_msg"]); V = T2.E().names_from(V2GEN, ["BASE", "CONDITIONS"])
    prompt_txt = {}
    with open(CW_POP, newline="") as f:
        for r in csv.DictReader(f):
            prompt_txt.setdefault(r["prompt_id"], r["prompt"])          # rung2_generate_v2.main(): first prompt text per prompt post
    for ps in ("jokes", "mathse", STORIES):
        try:
            pools = G.load_pools(ps)[:n]
        except FileNotFoundError as e:
            print(f"[gen] {ps}: load_pools FAILED ({e}); build it with: python3 build_pools2.py {ps}", flush=True); continue
        k = 0
        for p in pools:
            for c in G.CONDITIONS:
                sysmsg, temp = G.cond(ps, c); user = G.user_msg(ps, p)
                if ps == STORIES:
                    want = (V["CONDITIONS"][c][0], V["CONDITIONS"][c][1], prompt_txt[p["pool_id"]], _v2_max_tokens())
                else:
                    want = R["cond"](ps, c) + (R["user_msg"](ps, p), R["MAXTOK"][ps])
                assert (sysmsg, temp, user, G.maxtok(ps)) == want, f"{ps} {p['pool_id']} {c}: generator prompt differs from the first wave's"
                k += 1
        nb = sum(1 for p in pools if p.get("body")) if ps == "mathse" else None
        print(f"[gen] {ps}: {len(G.load_pools(ps))} pools; first {len(pools)} x {len(G.CONDITIONS)} conditions = {k} prompts identical to the first-wave "
              f"generator (instruction, temperature, user message, answer limit {G.maxtok(ps)} tokens)" + (f"; question body on {nb} of {len(pools)}" if nb is not None else ""), flush=True)
        p = pools[0]; sysmsg, temp = G.cond(ps, "veryhuman")
        print(f"   example {p['pool_id']} / veryhuman (T={temp}):\n   SYSTEM: {sysmsg}\n   USER: {G.user_msg(ps, p)[:400]!r}", flush=True)


def check_judge(n=3):
    """mathse_vote_score: spec() == rung2_score_bank_e1.build_prompts on n reference rows and n first-wave candidates (the scorer's own
    load_items); cw_community: SYS / ctx / parse of rung2_score_bank_cw == stage0_score_ext_gemma (base) == score_round_gemma (mined) on n
    reference rows, and spec() + dense text == rung2_score_bank_cw / rung2_dense_score_cands main() statements on n first-wave candidates"""
    import pandas as pd
    from types import SimpleNamespace
    import score_bank_ext as E
    import t2_wpextra as W
    X = _x(); E1, S2, _ = X._e1(); MP = X._maps("mathse")
    T = T2.get("mathse_vote_score"); sp = T["spec"](); refs = T["refs"]()[:n]
    _, items = E1.load_items("mathse"); gen = [it for it in items if it["kind"] == "gen" and it["family"] == "qwen14b"][:n]
    pools = {p["pool_id"]: p for p in T["pools"]()}; mine = [dict(id=g["id"], **T["item"](pools[g["pool_id"]], T["body"](None, g["body"]))) for g in gen]
    for lab, rows, theirs in (("reference rows", refs, refs), ("first-wave candidates", mine, gen)):
        Pb, Pm = E1.build_prompts("mathse", theirs, sp["base"], sp["mined"], S2, MP)
        mb = [sp["p_base"](r, E.BLOCK_D(m)) for r in rows for m in sp["base"]]; mm = [sp["p_mined"](r, E.BLOCK_I(c)) for r in rows for c in sp["mined"]]
        assert mb == Pb and mm == Pm, f"mathse_vote_score {lab}: prompts differ from rung2_score_bank_e1.build_prompts"
        if lab == "first-wave candidates":
            assert [r["text"] for r in rows] == [g["text"] for g in gen], "mathse_vote_score: dense text differs from rung2_score_bank_e1.load_items"
        print(f"[judge] mathse_vote_score {lab}: {len(mb)} base ({len(sp['base'])} criteria) + {len(mm)} mined ({len(sp['mined'])} criteria) prompts "
              f"identical to rung2_score_bank_e1.build_prompts", flush=True)
    # cw_community
    T = T2.get("cw_community"); sp = T["spec"](); refs = T["refs"]()[:n]; R, judge_names, blocks, _ = _cw_judge()
    S0 = E.names_from(CWC / "stage0_score_ext_gemma.py", ["SYS_CW", "TRUNCATE_SOURCE_CHARS", "TRUNCATE_HEAD_CHARS", "TRUNCATE_TAIL_CHARS", "TRUNCATION_MARKER", "CW_PROMPT_CHARS", "parse_tok", "_trunc", "ctx"])
    SR = E.names_from(CWC / "score_round_gemma.py", ["SYS_CW", "TRUNCATE_SOURCE_CHARS", "TRUNCATE_HEAD_CHARS", "TRUNCATE_TAIL_CHARS", "TRUNCATION_MARKER", "CW_PROMPT_CHARS", "parse_tok", "_trunc", "ctx"])
    for nm, S in (("stage0_score_ext_gemma", S0), ("score_round_gemma", SR)):
        assert S["SYS_CW"] == R["SYS_CW"] and all(S["ctx"](r["prompt"], r["story"]) == R["ctx"](r["prompt"], r["story"]) for r in refs), f"cw: {nm} prompt differs"
        assert all(S["parse_tok"](t) == R["parse_tok"](t) or (np.isnan(S["parse_tok"](t)) and np.isnan(R["parse_tok"](t))) for t in ("1.0", "0.5", "0", "NA", "1", ".5", "x")), f"cw: {nm} parser differs"
    WS = W._judge()[2]; assert blocks[:len(WS)] == WS, "cw: the 45 base blocks differ from stage0's (wp_award's)"
    print(f"[judge] cw_community reference rows: system prompt, context and parser of rung2_score_bank_cw == stage0_score_ext_gemma == score_round_gemma "
          f"on {n} rows; {len(blocks)} criteria in bank order, the first {len(WS)} identical to stage0's base blocks", flush=True)
    sj = W._fn_stmts(CW_SCORER, "main", ["df = pd.read_csv(", "convs = [["]); sd = W._fn_stmts(T2.R2 / "rung2_dense_score_cands.py", "main", ["df = pd.read_csv(", "texts = ["])
    f = T2.R2 / W.E2_CANDS["qwen14b"]; pools = {p["pool_id"]: p for p in T["pools"]()}
    nj = dict(R, pd=pd, a=SimpleNamespace(cands=str(f)), blocks=blocks); exec(sj["df = pd.read_csv("], nj)
    nd = dict(pd=pd, a=SimpleNamespace(cands=str(f))); exec(sd["df = pd.read_csv("], nd); exec(sd["texts = ["], nd)
    mine = {c["cand_id"]: c for c in T["cands"](["qwen14b"])}; ok = 0
    keep = [i for i, pid in enumerate(nj["df"].prompt_id.astype(str)) if pid in pools][:n]
    for i in keep:
        cid = str(nj["df"].cand_id.iloc[i]); c = mine[cid]; p = pools[c["pool_id"]]; it = T["item"](p, T["body"](p, c["text"]))
        one = dict(nj, df=nj["df"].iloc[i:i + 1]); exec(sj["convs = [["], one)
        assert [x[0]["content"] for x in one["convs"]] == [sp["p_base"](it, b) for b in sp["bb"]], f"cw {cid}: judge prompts differ from rung2_score_bank_cw.py"
        assert nd["texts"][i] == it["text"], f"cw {cid}: dense text differs from rung2_dense_score_cands.py"; ok += 1
    print(f"[judge] cw_community first-wave candidates: {ok} of {len(keep)} have judge prompts ({len(sp['bb'])} criteria) identical to rung2_score_bank_cw.py "
          f"main() and dense text identical to rung2_dense_score_cands.py main()", flush=True)


def check_frame(task):
    """reference rows are frame rows, with the frame's label (flip is applied by select_ext, not here)"""
    T = T2.get(task); fr = T["frame"](); pos = {d: k for k, d in enumerate(fr["ids"])}; refs = T["refs"]()
    miss = [r["id"] for r in refs if r["id"] not in pos]; bad = [r["id"] for r in refs if r["id"] in pos and int(fr["y"][pos[r["id"]]]) != int(r["y"])]
    assert not miss and not bad, f"{task}: {len(miss)} reference rows not in the frame, {len(bad)} with another label"
    print(f"[frame] {task}: frame {np.asarray(fr['bank']).shape} family {fr['family']}; {len(refs)} reference rows, all in the frame with its labels "
          f"(positives {sum(r['y'] for r in refs)})", flush=True)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "gen"
    if what == "gen":
        check_gen()
    elif what == "judge":
        check_judge()
    elif what == "frame":
        check_frame(sys.argv[2])
