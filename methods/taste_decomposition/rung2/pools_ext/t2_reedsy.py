#!/usr/bin/env python3
"""Pool extension, 2026-11-15 builds: the Reedsy Prompts weekly short-story contest (Fiction; fills tasks2.REG / GEN / POOLS).

  reedsy_contest   label 1 = the story was the contest's winner or on its shortlist; 0 = another entry of the SAME weekly contest
                   pool set "reedsy" (natural prompt: the contest's writing prompt)

Data (datasets/creative-writing/reedsy_prompts, built by va/build_reedsy_inputs.py): 115,670 scraped stories of 367 contests; 354
contests have a winner or shortlist (356 winners and 1,438 shortlisted eligible). Dense rows = every eligible positive and 4
same-contest negatives per positive (stable hash), 8,970 rows; split by contest (stable hash, 248 / 53 / 53 contests: train 6,215
rows / 1,243 positive, eval 1,425 / 285, test 1,330 / 266). Group = contest. Badges, likes, comment counts, the prompt line and the
contest name are outside the page's <article>; the stored story is the <article> text only (checks in the build).

A (judge): the creative-writing bank (va_bank_v2/rubrics_initial.jsonl, 45 criteria, CRITERION / DESCRIPTION / GUIDANCE blocks)
under the prompt of the WritingPrompts story judge (cw_community; datasets/va_gemma_banks/score_va_gemma_banks.py build_creative +
score_bank: SYS_CW, "WRITING PROMPT: <prompt[:1200]>\\n\\nSTORY:\\n<6,000-character head + tail cut>", parse_tok, max_model_len 6144),
read by name through va/score_reedsy_bank.py's Judge. That judge, and not Wigleaf's, because it is the bank's judge for ONE complete
story written to a prompt, which is what a contest entry is. V = the same scorer's 15 story features (va_bank_v2/v_features.py
feature_vector on the full story), unchanged. No mining campaign. Judged population (va/score_reedsy_bank.py) = every held-out row,
every training positive and 2 same-contest training negatives per positive: 6,484 rows, 1,794 positive.
Articulated model: fitted on ALL judged rows by grouped 5-fold cross-fitting on contest (as peer_bestpaper); reference rows = 400
held-out rows (T2.pick), each with its out-of-fold score.
T: Llama-3.1-8B LoRA, recipe of record unchanged (max_length 1024, no class weighting), seeds 42, 1, 2; dense score = their mean
probability; input "PROMPT: <prompt>\\n\\nSTORY: <story>" (the WritingPrompts dense rendering); registered AUC = the seed mean on
eval + test pooled, read from the eval pass's preds (dense_standard/run_reedsy_dense.sh).

Pools: 150 (contest, prompt) pairs of the held-out contests (T2.pick_pools); the generator gets the contest's name, the writing prompt
and a target length (the median length of the contest's entries to that prompt). Bootstrap unit = contest. body() renders a
generation in the population's storage format (one paragraph per non-empty line, blank-line separated, runs of spaces collapsed);
candidates under the population's minimum length (MIN_WORDS of the build) are dropped.

  python3 t2_reedsy.py --parity    prompts, criterion blocks, V and dense text of 3 reference rows against the original scorers
  python3 t2_reedsy.py --tokens    judge prompt length in Gemma-4 tokens over the population (needs tokenizers >= 0.20)
"""
from __future__ import annotations

import csv, gzip, hashlib, json, os, re, statistics, sys
from pathlib import Path

import numpy as np

import tasks2 as T2

REG, GEN, POOLS = {}, {}, {}
RD = T2.REPO / "datasets/creative-writing/reedsy_prompts"
POP, PROMPTS, BUILDER = RD / "va/reedsy_population.csv.gz", RD / "va/reedsy_prompts.csv", RD / "va/build_reedsy_inputs.py"
BANK_DIR = os.environ.get("REEDSY_BANK_DIR", "datasets/creative-writing/reedsy_prompts/va/bank_gemma4")   # relative to the repo; the env var is for CPU layout tests
_SEEDS = tuple(int(s) for s in __import__("os").environ.get("T2_DENSE_SEEDS", "42").replace(",", " ").split())   # 2026-11-16: seed 42 only (the single-seed model most tasks use); T2_DENSE_SEEDS="42 1 2" restores the 3-seed mean
RUNS = [f"datasets/creative-writing/reedsy_prompts/dense_standard/rm_out_seed{s}_retrain20261115" for s in _SEEDS]
NAME, YKEY = "reedsy_contest", "recognised"
_C = {}


def judge():
    """va/score_reedsy_bank.py's Judge: the WritingPrompts story judge read by name (one object for the scorer and the registry)"""
    if "J" not in _C:
        _C["J"] = T2.mod(RD / "va/score_reedsy_bank.py", "reedsy_judge").Judge()
    return _C["J"]


def pop():
    if "pop" not in _C:
        with gzip.open(POP, "rt", newline="") as f:
            _C["pop"] = list(csv.DictReader(f))
    return _C["pop"]


def render(prompt, story):
    """the dense input of a row: build_reedsy_inputs.py's rendering ("PROMPT: " + prompt + "\\n\\nSTORY: " + story); refs() asserts it on every held-out row"""
    return f"PROMPT: {prompt}\n\nSTORY: {story}"


def min_words():
    return int(T2.E().names_from(BUILDER, ["MIN_WORDS"])["MIN_WORDS"])


def body(p, raw):
    """a generation in the population's storage format: parse_stories.py stores the <p> paragraphs of the page, stripped, runs of
    spaces and tabs collapsed, joined by a blank line. Shorter than the population's minimum length -> "" (dropped)."""
    paras = [re.sub(r"[ \t]+", " ", x).strip() for x in re.split(r"\n+", (raw or "").replace("\r", ""))]
    t = "\n\n".join(x for x in paras if x)
    if "mw" not in _C:
        _C["mw"] = min_words()
    return t if len(t.split()) >= _C["mw"] else ""


def _rank_auc(y, s):
    y = np.asarray(y, int); s = np.asarray(s, float)
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    r = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]; n1 = int(y.sum()); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _reedsy():
    held = lambda: [r for r in pop() if r["split"] in ("eval", "test")]

    def refs():
        rows = held(); bad = [r["id"] for r in rows if render(r["prompt"], r["story"]) != r["text"]]
        assert not bad, f"dense text of {len(bad)} held-out rows is not render(prompt, story): {bad[:3]}"
        return T2.pick("reedsy_contest", [dict(id=r["id"], y=int(r["label"]), text=r["text"], prompt=r["prompt"], story=r["story"]) for r in rows])

    def spec():
        J = judge(); S = J.S["SYS_CW"]
        return dict(base=J.rubrics, bb=J.blocks, mined=[], p_mined=None, parse_mined=None, parse_base=J.S["parse_tok"], max_model_len=J.max_model_len,
                    p_base=lambda it, b: f"{S}\n\n{J.ctx(it)}\n\n{b}")

    def v(items):                                    # the scorer's vvec: feature_vector of the FULL story
        return judge().V(items)

    def frame():
        rows = pop(); ids = [r["id"] for r in rows]
        fr = T2.shard_frame(BANK_DIR, NAME, YKEY, ids)
        assert fr["ids"] == ids and list(fr["y"]) == [int(r["label"]) for r in rows] and list(fr["groups"]) == [r["group"] for r in rows], \
            "stored bank does not hold the population rows, labels and groups in order"
        return fr

    def registered_auc():
        P, Y = [], None
        want = [r for s in ("eval", "test") for r in pop() if r["split"] == s]          # the split files hold the dense rows in population order
        for run in RUNS:
            fs = [T2.REPO / run / f"preds_{s}.csv" for s in ("eval", "test")]
            if not all(f.exists() for f in fs):
                print(f"[reedsy_contest] no eval-pass preds under {run}: registered dense AUC = nan (run dense_standard/run_reedsy_dense.sh)", file=sys.stderr)
                return float("nan")
            d = [r for f in fs for r in csv.DictReader(open(f))]; y = [(int(r["judgement"]), r.get("group")) for r in d]
            assert Y is None or y == Y, f"{run}: preds rows differ from the other seeds'"
            Y = y; P.append([float(r["prob"]) for r in d])
        assert Y == [(int(r["label"]), r["group"]) for r in want], "preds rows are not the held-out rows in split order"
        return round(_rank_auc([t[0] for t in Y], np.mean(P, axis=0)), 4)

    return dict(domain="Fiction", flip=False, pools=T2.std_pools("reedsy"), cands=T2.std_cands("reedsy"), body=body,
                item=lambda p, body: dict(text=render(p["prompt"], body), prompt=p["prompt"], story=body),
                refs=refs, spec=spec, v=v, frame=frame, unit=lambda pool_id: pool_id.split("_")[0],
                dense=([f"{r}/best_model" for r in RUNS], 1024, registered_auc()))


def _pools_reedsy():
    """(contest, prompt) pairs of the held-out contests with at least 5 eligible entries; no label is read"""
    rows = []
    for r in csv.DictReader(open(PROMPTS, newline="")):
        if r["split"] in ("eval", "test") and int(r["n_entries"]) >= 5:
            rows.append(dict(pool_id=f"c{r['contest_id']}_{hashlib.sha1(r['prompt_key'].encode()).hexdigest()[:8]}", contest_id=int(r["contest_id"]),
                             contest_title=r["contest_title"], prompt=r["prompt"], prompt_key=r["prompt_key"], n_entries=int(r["n_entries"]),
                             n_words=int(50 * round(int(r["median_words"]) / 50))))
    assert len({p["pool_id"] for p in rows}) == len(rows), "pool ids collide"
    return dict(prompt_is="the contest's writing prompt (with the contest's name); target length = median length of the contest's entries to "
                          "that prompt, rounded to 50 words", pools=T2.pick_pools("reedsy", rows))


REG["reedsy_contest"] = _reedsy
POOLS["reedsy"] = _pools_reedsy
GEN["reedsy"] = dict(
    base=("Write ONE complete short story responding to the writing prompt below, as an entry to a weekly short-story contest. Keep to "
          "about the target length. Output only the story - no title, no preamble, no commentary."),
    persona={"human": "You are a real human fiction writer entering this week's contest - write like a human, not like an AI. ",
             "veryhuman": "You are a very human writer: idiosyncratic voice, small imperfections, personal texture, the kind of story only one specific person would tell. Do not write like an AI. ",
             "casual": "You are a hobbyist writer dashing off this week's contest entry the night before the deadline. ",
             "literary": "You are an accomplished literary writer crafting a careful, polished entry that could win the contest. "},
    maxtok=4500,                                     # 3,000 words (the contest's limit; 95th percentile of the entries 2,993) is about 4,000 tokens
    user=lambda p: f"CONTEST: {p['contest_title']}\nWRITING PROMPT: {p['prompt']}\nTARGET LENGTH: about {p['n_words']:,} words",
    brief=None)


# ------------------------------------------------------------------ prompt parity against the original scorers
def parity(n_rows=3):
    """judge prompts, criterion blocks, V and dense text of n_rows reference rows against (i) score_va_gemma_banks.build_creative()
    executed as a whole (its own ctx / blocks / sys / vvec objects in score_bank's prompt loop), (ii) the cw_community extension scorer
    closure/cw_community/stage0_score_ext_gemma.py (module-level SYS_CW / ctx, main()'s blocks statement, its V statement), (iii) the
    WritingPrompts dense rendering of rung2/rung2_dense_score_cands.py"""
    import ast
    T = T2.get("reedsy_contest"); sp = T["spec"](); J = judge(); E_ = T2.E(); refs = T["refs"]()[:n_rows]
    mine = [sp["p_base"](r, b) for r in refs for b in sp["bb"]]
    # (i) build_creative() run whole (it reads the WritingPrompts sample), its bank objects in the original prompt loop
    os.environ.setdefault("NR_REPO", str(T2.REPO))                 # the scorer's REPO defaults to the sk3 path
    VA = T2.mod(T2.REPO / "datasets/va_gemma_banks/score_va_gemma_banks.py", "reedsy_parity_va"); bank = VA.build_creative()
    ns = dict(srows=[dict(prompt=r["prompt"], story=r["story"]) for r in refs], bank=bank, blocks=bank["blocks"], convs=[], np=np)
    exec(J.loop["for r in srows:"], ns); orig = [c[0]["content"] for c in ns["convs"]]
    assert bank["blocks"] == sp["bb"] and [m["name"] for m in bank["rubrics"]] == [m["name"] for m in sp["base"]], "criterion blocks differ from build_creative's"
    assert orig == mine, "base prompts differ from build_creative + score_bank"
    Vb = np.array([bank["vvec"](r) for r in refs], float); Vm = T["v"](refs)
    assert np.array_equal(Vb, Vm) and bank["vnames"] == J.v_names, "V differs from build_creative's vvec"
    # (ii) the cw_community extension scorer
    f = T2.TD / "closure/cw_community/stage0_score_ext_gemma.py"
    S0 = E_.names_from(f, ["SYS_CW", "TRUNCATE_SOURCE_CHARS", "TRUNCATE_HEAD_CHARS", "TRUNCATE_TAIL_CHARS", "TRUNCATION_MARKER", "CW_PROMPT_CHARS", "_trunc", "ctx"])
    src = f.read_text(); fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "main")
    st = {s: n for n in ast.walk(fn) if isinstance(n, ast.stmt) for s in ("rubrics = [", "blocks = [") if (ast.get_source_segment(src, n) or "").startswith(s)}
    ns0 = dict(S0, REPO=T2.REPO, json=json)
    for k in ("rubrics = [", "blocks = ["):
        exec(compile(ast.Module([st[k]], []), str(f), "exec"), ns0)
    assert ns0["blocks"] == sp["bb"], "criterion blocks differ from stage0_score_ext_gemma.py's"
    orig0 = [f"{S0['SYS_CW']}\n\n{S0['ctx'](r['prompt'], r['story'])}\n\n{b}" for r in refs for b in ns0["blocks"]]
    assert orig0 == mine, "base prompts differ from stage0_score_ext_gemma.py"
    vf0 = T2.mod(T2.REPO / "datasets/creative-writing/va_bank_v2/v_features.py", "reedsy_parity_vf")
    assert np.array_equal(np.array([vf0.feature_vector(str(r["story"])) for r in refs], float), Vm), "V differs from stage0's V statement"
    # (iii) the WritingPrompts dense rendering (rung2_dense_score_cands.py main(): texts = [f"PROMPT: {p}\n\nSTORY: {s}" ...])
    g = T2.R2 / "rung2_dense_score_cands.py"; src = g.read_text(); fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "main")
    node = next(n for n in ast.walk(fn) if isinstance(n, ast.stmt) and (ast.get_source_segment(src, n) or "").startswith("texts = [f"))
    import pandas as pd
    nsd = dict(df=pd.DataFrame(dict(prompt=[r["prompt"] for r in refs], story=[r["story"] for r in refs]))); exec(compile(ast.Module([node], []), str(g), "exec"), nsd)
    pools = T["pools"](); p0 = pools[0]
    assert nsd["texts"] == [r["text"] for r in refs] == [T["item"](dict(p0, prompt=r["prompt"]), r["story"])["text"] for r in refs], "dense text differs"
    assert all(T["body"](p0, r["story"]) == r["story"] for r in refs), "body() does not keep a stored human story unchanged"
    print(f"[parity] reedsy_contest: {len(mine)} base prompts ({len(sp['bb'])} criteria) of {len(refs)} reference rows are byte-identical to "
          f"score_va_gemma_banks.build_creative + score_bank and to closure/cw_community/stage0_score_ext_gemma.py; V ({Vm.shape[1]} features) "
          f"identical to both; dense text identical to rung2_dense_score_cands.py's rendering; body() keeps the stored stories", flush=True)


def prompt_tokens():
    """judge prompt length in Gemma-4 tokens (aux/gemma4_31b_tokenizer, tokenizers >= 0.20) over the whole judged population, with the
    longest criterion block, against max_model_len (the chat template adds a few tokens)"""
    from tokenizers import Tokenizer
    sp = T2.get("reedsy_contest")["spec"](); tk = Tokenizer.from_file(str(T2.HERE / "aux/gemma4_31b_tokenizer/tokenizer.json")); lb = max(sp["bb"], key=len)
    lens = [len(tk.encode(sp["p_base"](r, lb)).ids) for r in pop()]
    print(f"[tokens] judge prompt tokens (Gemma-4 tokenizer, longest block, before the chat template) over {len(lens)} population rows: "
          f"median {int(statistics.median(lens))}, max {max(lens)}; max_model_len {sp['max_model_len']}", flush=True)
    assert max(lens) + 64 < sp["max_model_len"], "a judge prompt may not fit max_model_len"


if __name__ == "__main__":
    if "--parity" in sys.argv:
        parity()
    if "--tokens" in sys.argv:
        prompt_tokens()
