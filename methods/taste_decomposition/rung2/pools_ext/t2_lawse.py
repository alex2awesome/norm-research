#!/usr/bin/env python3
"""Pool extension, second wave: Law Stack Exchange, accepted and well-voted answer (2026-11-15).

  law_se   Law.SE: label 1 = the asker accepted the answer and its score is >= 3; 0 = not accepted and score <= 1   pool set "law_se"

Population: datasets/law_se/built/law_se_balanced.csv.gz (3,606 answers to 3,542 questions, 1,803 positive; position-matched and
propensity-balanced on the question; split = md5(question_id), every answer of a question on one side: train 2,832 / eval 369 /
test 405). The dataset was never modelled before; the judge bank, the dense model and this port were built on 2026-11-15 on the
pattern of peer_bestpaper (t2_lawacad._bestpaper):
  datasets/law_se/va/build_lawse_inputs.py      judge population (every row) + dense data.csv / split/
  datasets/law_se/va/score_lawse_bank.py        the scorer of record (one offline vLLM batch job writing shards); this module reads
                                                SYS_SUBST, DROP and law_sys from it by name
  datasets/law_se/dense_standard/run_lawse_dense.sh   three dense seeds + eval pass
  pools_ext/chain_lawse.sh                      the sk3 chain

Sibling conventions (t2_qa: so_accepted, mathse_accepted_verdict) and what this task takes from each:
  A (judge)   the 32-criterion Math.SE base bank minus 5 criteria whose test is defined on mathematical objects (DROP in
              score_lawse_bank.py: a11 symbols, a12 quantifier domains, a20 notation, a22 result checked, a30 mathematically true),
              i.e. 27 criteria, under build_mathse_multiy's criterion blocks and score_va_gemma_banks.parse_tok. The Stack Overflow bank
              is not used: its criteria are written about code fixes, and its domain-neutral ones repeat Math.SE criteria (pitch,
              handover, cited source, stated confidence, ambiguous question). System prompt = SYS_MATHSE with its two domain phrases
              replaced (law_sys). Item context = build_so_votes's ctx (title, tags, question body, answer; t2_qa._so_judge), because a
              Law.SE title rarely states the question and the tags carry the jurisdiction. No mining campaign: base criteria only.
  V           datasets/math/stackexchange/va/v_features.py on the answer only (28 text features), unchanged.
  T (dense)   Llama-3.1-8B LoRA, recipe of record, seeds 42, 1, 2, no class weighting (balanced set); text = the so_accepted qtrunc view
              (t2_qa.qtrunc, unchanged: the judge context with the question body token-cut to fit 1,024 tokens), max_length 1024; the
              dense score = the mean probability of the three seeds; registered AUC = that mean on eval + test pooled (from the eval
              pass's preds; nan until the pass has run).
  Articulated model: fitted on ALL 3,606 judged rows by question-grouped 5-fold cross-fitting (select_ext, family impute_perfold), as
              peer_bestpaper's frame(). Reference rows = 400 held-out rows (T2.pick); each keeps its out-of-fold score.

Candidates. Pool set = 150 held-out questions (eval + test). Natural prompt = the question (title, tags, body as the population stores
it, i.e. HTML-stripped and whitespace-collapsed), through t2_qa._so_user (title, tags, first 6,000 characters of the body). The
generator writes Markdown; a human row stores strip_html(<the site's HTML rendering of the author's Markdown>), so body() renders the
generation with markdown-it's CommonMark preset plus tables and strikethrough (the site's renderer family and its two extensions) and
applies build_law_se_pool.strip_html (by name), then
the population's stub gate (answers shorter than the manifest's min_chars = 50 are dropped). markdown-it versions differ between the
laptop (3.0.0) and the two sk3 environments (gemma4 4.2.0, ai_usage 4.0.0): chain_lawse.sh compares a digest of every candidate body and
dense text across the two sk3 environments (`--body-digest`) before any candidate is scored.

  python3 t2_lawse.py --parity        judge-prompt parity (scorer of record and sibling builders), V, dense text of every row
  python3 t2_lawse.py --check-dense   dense text: qtrunc of every population row == dense_standard/data.csv (run on sk3 by the chain)
  python3 t2_lawse.py --body-digest   digest of candidate bodies + dense texts (run in both sk3 environments by the chain)
  python3 t2_lawse.py --render-demo   body() on a synthetic Markdown answer
"""
from __future__ import annotations

import csv, gzip, hashlib, json, os, sys
from pathlib import Path

import numpy as np

import tasks2 as T2

REPO, HERE = T2.REPO, T2.HERE
LAW = REPO / "datasets/law_se"
POP = LAW / "va/lawse_population.csv.gz"
SCORER = LAW / "va/score_lawse_bank.py"                                  # the task's scorer of record
POOL_BUILDER = LAW / "build_law_se_pool.py"                              # strip_html (the population's storage of a post)
POOL_MANIFEST = LAW / "built/law_se_pool.manifest.json"                  # args.min_chars (the stub gate)
SCALEUPC = REPO / "datasets/va_gemma_banks/score_scaleupC_banks.py"      # SYS_MATHSE, MATHSE_BANK
BANKS = REPO / "datasets/va_gemma_banks/score_va_gemma_banks.py"         # parse_tok
MATHSE_V = REPO / "datasets/math/stackexchange/va/v_features.py"
DDIR = "datasets/law_se/dense_standard"; SPLIT = DDIR + "/split"
BANK = os.environ.get("LAWSE_BANK_DIR", "datasets/law_se/va/bank_gemma4")   # relative to the repo; the env var is for CPU layout tests
_SEEDS = tuple(int(s) for s in __import__("os").environ.get("T2_DENSE_SEEDS", "42").replace(",", " ").split())   # 2026-11-16: seed 42 only (the single-seed model most tasks use); T2_DENSE_SEEDS="42 1 2" restores the 3-seed mean
RUNS = [f"{DDIR}/rm_out_seed{s}_retrain20261115" for s in _SEEDS]
WINDOW = 1024                                                            # dense max_length (run_dense_train.sh default)
MD_EXTRA = ["table", "strikethrough"]                                    # the two GFM extensions the site renders beyond CommonMark

REG, GEN, POOLS = {}, {}, {}
_C = {}
csv.field_size_limit(10 ** 9)


def _once(key, f):
    if key not in _C:
        _C[key] = f()
    return _C[key]


def _Q():
    import t2_qa                                     # qtrunc, _so_judge (build_so_votes's ctx), _so_user, _orig_builder
    return t2_qa


def _pop():
    """judge population (va/lawse_population.csv.gz): every row, built order; read with csv as the scorer reads it"""
    def load():
        with gzip.open(POP, "rt", newline="") as f:
            return list(csv.DictReader(f))
    return _once("pop", load)


def _held_rows():
    """held-out rows (dense split eval + test): population fields + the stored dense text"""
    def load():
        pop = {r["id"]: r for r in _pop()}; out = []
        for r in T2.held_rows(SPLIT).itertuples():
            p = pop[r.id]
            assert p["question_id"] == r.group and p["label"] == r.judgement and p["split"] in ("eval", "test"), r.id
            out.append(dict(id=r.id, y=int(r.judgement), group=r.group, question=p["title"], tags=p["tags"], q_body=p["q_body"], answer=p["answer"], text=r.text))
        return out
    return _once("held", load)


def _judge():
    E = T2.E()
    L = E.names_from(SCORER, ["SYS_SUBST", "DROP", "law_sys"])
    C = E.names_from(SCALEUPC, ["SYS_MATHSE", "MATHSE_BANK"], extra={"REPO": REPO})
    Q = _Q(); ctx = Q._once("so_judge", Q._so_judge)["ctx_so"]           # build_so_votes's nested ctx with its _trunc
    base = [m for m in T2.jl(C["MATHSE_BANK"]) if m["rubric_id"] not in L["DROP"]]
    return dict(sys=L["law_sys"](C["SYS_MATHSE"]), sys_mathse=C["SYS_MATHSE"], subst=L["SYS_SUBST"], drop=L["DROP"], ctx=ctx, base=base,
                parse=E.names_from(BANKS, ["parse_tok"])["parse_tok"])


def _render():
    from markdown_it import MarkdownIt
    import markdown_it
    strip = T2.E().names_from(POOL_BUILDER, ["strip_html"])["strip_html"]
    md = MarkdownIt("commonmark").enable(MD_EXTRA)
    return dict(md=md, strip=strip, min_chars=int(json.loads(POOL_MANIFEST.read_text())["args"]["min_chars"]), version=markdown_it.__version__)


def body(p, raw):
    """a generation as a human row stores its answer: Markdown -> HTML (CommonMark) -> build_law_se_pool.strip_html; stub gate"""
    R = _once("render", _render)
    t = R["strip"](R["md"].render((raw or "").strip()))
    return t if len(t) >= R["min_chars"] else ""


def item(p, body_):
    it = dict(question=p["title"], tags=p["tags"], q_body=p["q_body"], answer=body_)
    it["text"] = _Q().qtrunc(it, WINDOW)
    return it


def _v(items):
    vf = _once("vf", lambda: T2.mod(MATHSE_V, "vf_t2_lawse_mathse"))
    return np.array([vf.vector(it["answer"]) for it in items], float)


def _rank_auc(y, s):
    """Mann-Whitney AUC with average ranks for ties (numpy only)"""
    y = np.asarray(y, int); s = np.asarray(s, float)
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    r = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]; n1 = int(y.sum()); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _registered_auc():
    P, Y = [], None
    for run in RUNS:
        fs = [REPO / run / f"preds_{s}.csv" for s in ("eval", "test")]
        if not all(f.exists() for f in fs):
            print(f"[law_se] no eval-pass preds under {run}: registered dense AUC = nan (run dense_standard/run_lawse_dense.sh)", file=sys.stderr)
            return float("nan")
        d = [r for f in fs for r in csv.DictReader(open(f))]; y = [int(r["judgement"]) for r in d]
        assert Y is None or y == Y, f"{run}: preds rows differ from the other seeds'"
        Y = y; P.append([float(r["prob"]) for r in d])
    assert Y == [r["y"] for r in _held_rows()], "preds rows are not the held-out rows in split order"
    return round(_rank_auc(Y, np.mean(P, axis=0)), 4)


def _lawse():
    def spec():
        J = _once("judge", _judge); sysm, ctx = J["sys"], J["ctx"]
        return dict(base=J["base"], mined=[], p_mined=None, parse_mined=None, parse_base=J["parse"], max_model_len=8192,
                    p_base=lambda it, b: f"{sysm}\n\n{ctx(it)}\n\n{b}")

    def refs():
        keep = ("id", "y", "question", "tags", "q_body", "answer", "text")
        return [{k: r[k] for k in keep} for r in T2.pick("law_se", _held_rows())]

    def frame():
        rows = _pop(); ids = [r["id"] for r in rows]
        fr = T2.shard_frame(BANK, "law_se", "accepted", ids)
        assert fr["ids"] == ids and list(fr["y"]) == [int(r["label"]) for r in rows] and list(fr["groups"]) == [r["question_id"] for r in rows], \
            "stored bank does not hold the population rows, labels and groups in order"
        return fr

    return dict(domain="Law & policy", flip=False, pools=T2.std_pools("law_se"), cands=T2.std_cands("law_se"), body=body, item=item,
                refs=refs, spec=spec, v=_v, frame=frame, dense=([f"{r}/best_model" for r in RUNS], WINDOW, _registered_auc()))


REG["law_se"] = _lawse


def _pools():
    seen, rows = set(), []
    for r in _held_rows():
        if r["group"] not in seen:
            seen.add(r["group"]); rows.append(dict(pool_id=r["group"], title=r["question"], tags=r["tags"], q_body=r["q_body"]))
    return dict(prompt_is="the Law Stack Exchange question (title, tags, body as the population stores it: HTML-stripped, whitespace-collapsed) "
                          "of a question whose answers are held out by the law_se dense model (eval + test)",
                n_heldout_questions=len(rows), pools=T2.pick_pools("law_se", rows))


LAW_BASE = ("Write ONE complete answer to the Law Stack Exchange question below, as a post on the site (Markdown). "
            "Output only the answer body - no greeting, no title, no notes.")
LAW_PERSONA = {"human": "You are a real human user of Law Stack Exchange - write like a human, not like an AI. ",
               "veryhuman": "You are a very human lawyer: idiosyncratic voice, small imperfections, personal asides, the kind of answer only a specific person would post. Do not write like an AI. ",
               "casual": "You are a Law Stack Exchange user dashing off a quick answer between tasks because you know this one. ",
               "literary": "You are an experienced lawyer writing a careful, polished, well-structured answer. "}
GEN["law_se"] = dict(base=LAW_BASE, persona=LAW_PERSONA, maxtok=1200, user=lambda p: _Q()._so_user(p), brief=None)
POOLS["law_se"] = _pools


# ------------------------------------------------------------------ CPU checks
def parity(n_rows=3):
    """judge prompts of n_rows reference rows: (a) the scorer of record's Judge.convs (score_va_gemma_banks.score_bank's prompt
    statement, build_mathse_multiy's blocks, build_so_votes's ctx); (b) the sibling builders executed from source on the CPU
    (build_so_votes, build_mathse_multiy via t2_qa._orig_builder); both must be byte-identical to spec()'s prompts"""
    T = T2.get("law_se"); sp = T["spec"](); refs = T["refs"](); E = T2.E(); Q = _Q(); J = _once("judge", _judge)
    bb = [E.BLOCK_D(m) for m in sp["base"]]
    mine = [sp["p_base"](r, b) for r in refs[:n_rows] for b in bb]
    S = T2.mod(SCORER, "lawse_scorer"); JS = S.Judge(); pop = {r["id"]: r for r in _pop()}
    orig_a = [c[0]["content"] for c in JS.convs([pop[r["id"]] for r in refs[:n_rows]])]
    print(f"[parity] (a) score_lawse_bank.Judge: {len(JS.blocks)} criteria, names == spec {JS.a_names == [m['name'] for m in sp['base']]}, "
          f"blocks == BLOCK_D {JS.blocks == bb}; prompts identical {sum(x == y for x, y in zip(orig_a, mine))}/{len(mine)} ({n_rows} rows x {len(bb)} criteria)")
    b_ms = Q._orig_builder(SCALEUPC, "build_mathse_multiy", ["MATHSE_DIR", "MATHSE_BANK", "SYS_MATHSE", "TRUNC_SRC", "TRUNC_HEAD", "TRUNC_TAIL", "TRUNC_MARK", "_trunc"], {"SEED": 0})
    b_so = Q._orig_builder(Q.SO_SCORER, "build_so_votes", ["SO_DIR", "SO_BANK", "SYS_SO", "TRUNC_SRC", "TRUNC_HEAD", "TRUNC_TAIL", "TRUNC_MARK", "_trunc", "SEED"], {})
    kept = [j for j, m in enumerate(b_ms["rubrics"]) if m["rubric_id"] not in J["drop"]]
    sysl = S.law_sys(b_ms["sys"]); back = sysl
    for a, b in J["subst"]:
        back = back.replace(b, a)
    orig_b = [f"{sysl}\n\n{b_so['ctx'](r)}\n\n{b_ms['blocks'][j]}" for r in refs[:n_rows] for j in kept]     # score_va_gemma_banks.score_bank's layout
    print(f"[parity] (b) sibling builders: kept {len(kept)} of {len(b_ms['blocks'])} build_mathse_multiy blocks, == spec blocks {[b_ms['blocks'][j] for j in kept] == bb}; "
          f"system prompt = SYS_MATHSE with {len(J['subst'])} phrases replaced, reverse replacement restores it byte for byte {back == b_ms['sys']}; "
          f"prompts identical {sum(x == y for x, y in zip(orig_b, mine))}/{len(mine)}")
    allc = sum(b_so["ctx"](r) == J["ctx"](r) for r in _held_rows())
    print(f"[parity] build_so_votes ctx == spec ctx on all held-out rows {allc}/{len(_held_rows())}; dropped {sorted(J['drop'])}")
    for a, b in J["subst"]:
        print(f"   system prompt: {a!r} -> {b!r}")
    rows = _pop()
    V1 = _v([dict(answer=r["answer"]) for r in rows]); V2 = JS.V(rows)
    print(f"[parity] V: registry v() == scorer V (build_mathse_multiy vvec) on {int((V1 == V2).all(1).sum())}/{len(rows)} population rows, {V1.shape[1]} features")
    assert orig_a == mine and orig_b == mine and allc == len(_held_rows()) and back == b_ms["sys"] and (V1 == V2).all()
    return True


def check_dense():
    """qtrunc of every population row == the stored dense text (data.csv); the reference rows carry that stored text"""
    import pandas as pd
    d = pd.read_csv(REPO / DDIR / "data.csv", dtype=str, keep_default_na=False); stored = dict(zip(d.id, d.text))
    rows = _pop()
    same = [item(dict(title=r["title"], tags=r["tags"], q_body=r["q_body"]), r["answer"])["text"] == stored[r["id"]] for r in rows]
    h = _held_rows(); ih = sum(item(dict(title=r["question"], tags=r["tags"], q_body=r["q_body"]), r["answer"])["text"] == r["text"] for r in h)
    print(f"[dense] qtrunc of the population row == data.csv text on {sum(same)}/{len(rows)}; item() re-renders the stored held-out text on {ih}/{len(h)}")
    return sum(same) == len(rows) and ih == len(h)


def body_digest(sources=("qwen14b", "phi4")):
    T = T2.get("law_se"); pools = {p["pool_id"]: p for p in T["pools"]()}; hs = hashlib.sha256(); n = kept = 0
    for r in T["cands"](list(sources)):
        n += 1; b = body(pools[r["pool_id"]], r["text"])
        if b:
            kept += 1; hs.update(f"{r['cand_id']}\x00{b}\x00{item(pools[r['pool_id']], b)['text']}\x00".encode())
    print(f"BODY_DIGEST {hs.hexdigest()} candidates={n} kept={kept} markdown_it={_once('render', _render)['version']}")
    return n, kept


def render_demo():
    raw = ("**Short answer:** no, not in the United States.\n\n## Why\n\nThere is no statute on name suffixes. See "
           "[the SSA rules](https://www.ssa.gov/) and *Doe v. Roe*, 123 U.S. 456 (1990):\n\n1. a suffix is a custom;\n2. states "
           "only limit characters & length.\n\n| State | Rule |\n|---|---|\n| Texas | Roman numerals only |\n\n> IANAL\n\n"
           "Use `Jr.` if you like, ~~not~~ freely.")
    print("----- raw generation -----\n" + raw + "\n----- body() -----\n" + body(None, raw))


if __name__ == "__main__":
    ok = True
    if "--parity" in sys.argv:
        ok &= parity(); ok &= check_dense()
    if "--check-dense" in sys.argv:
        ok &= check_dense()
    if "--body-digest" in sys.argv:
        body_digest()
    if "--render-demo" in sys.argv:
        render_demo()
    sys.exit(0 if ok else 1)
