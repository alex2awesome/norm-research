#!/usr/bin/env python3
"""Pool extension, second wave: the question-and-answer tasks (2026-11-11).

  so_accepted               Stack Overflow, the asker accepted this answer          pool set "so"
  so_votes                  Stack Overflow, answer votes above the question median  pool set "so"
  so_bounty                 Stack Overflow, the bounty was awarded to this answer   pool set "so_bounty"
  mathse_accepted_verdict   Math.SE, the asker accepted this answer                 pool set "mathse_accepted"
  mathse_bounty             Math.SE, the bounty was awarded to this answer          pool set "mathse_bounty"

so_accepted and so_votes share the population, the V features, the base bank, the judge rendering and the
dense text (the "qtrunc" view); only the label and the dense adapter differ, so they share one pool set and
one set of reference rows.

Mined rounds (unified_bounty campaign, 2026-11-15): so_bounty rounds 1-4, so_accepted rounds 1-3, mathse_bounty rounds 1-5; so_votes
has none. A-routed criteria of <tag>_routing_final.json, names/instructions from <tag>_species_strict.json, prompts from
unified_score_gemma_maps.py by name, the round blocks appended to the stored bank. The base block of so_bounty, so_accepted and
so_votes is NOT judged again: spec base_from points at the stored base-only files bank_scores_so_bounty_baseonly__<tag>.npz and
bank_scores_so_accepted_baseonly__<tag>.npz (so_votes shares so_accepted's bank, rendering and items). Views of the mined rounds:
  so_accepted  title, tags, question body, answer columns of va/population.csv.gz, as the base bank, but read with csv (universal
               newlines) where the base bank used pandas: mquestion / mtags / mq_body / manswer
  so_bounty    title + answer of so_bounty/population.csv.gz's text only (_rows_so_bounty_approx: the scorer ran without the aux
               files that hold tags and question body), universal newlines: mquestion / manswer
  mathse_bounty  title + answer, as its base bank, universal newlines: mquestion / manswer

Judge prompts are read from the original scorers by name; the item contexts are the scorers' own nested
`ctx` functions, executed from their source (_nested), so no layout or truncation constant is retyped.

qtrunc view (dense text of so_accepted / so_votes). Its builder script is missing; the rule below was
reverse-engineered from the stored bundle and reproduces all 12,202 stored texts of
datasets/stackoverflow-votes/va/dense_standard_so_votes_qtrunc/data.csv byte for byte
(run `python3 t2_qa.py` for the held-out check):
  ab = the judge context (title + tags + char-truncated question body + char-truncated answer)
  if len(Llama-3.1 tokens of ab, with BOS) <= 1024: text = ab
  else: k = 1024 - 8 - n(head, with BOS) - n(tail, no BOS), head = the text up to "QUESTION BODY:\n",
        tail = "\n\nANSWER:\n" + answer;
        k >= 9: the question body is cut to its first k tokens and decoded the way transformers does it
                (clean_up_tokenization_spaces=True in the Llama-3.1 tokenizer_config)
        k <= 8: the question body is replaced by "(question body omitted for length)"

Files copied from sk3 into aux/:
  aux/llama31_8b_tokenizer/       tokenizer files of meta-llama/Llama-3.1-8B (the dense base) for the qtrunc view
  aux/so_bounty_questions.json    q_title / q_body / tags of every so_bounty question with a held-out answer
                                  (from se_dumps/so_bounty_manual_population.jsonl.gz + so_bounty/qid_tags.json)
  aux/mathse_accepted_qbodies.json  title / body of every held-out mathse_accepted question, fetched from
                                  Posts.xml with rung2_mathse_bodies.py's own parsing (generator prompt only)
  aux/mathse_bounty_qbodies.json  title / body / tags of every question with a held-out mathse_bounty answer (1,521), fetched
                                  2026-11-15 from se_dumps/mathse_extracted/Posts.xml (the dump the bounty population was built
                                  from) by executing rung2_mathse_bodies.py with only its qid input and output path replaced
                                  (generator prompt only)

mathse_bounty. The population text is "QUESTION: <q_title>\\n\\nANSWER:\\n<answer>" (build_mathse_bounty_cell.py); the dense model,
the base bank and the mined rounds read only the title and the answer, never the question body, so the body enters the generator
prompt only and there is no truncated-question view. The population's q_title keeps HTML entities (&quot; ...) on 39 of the 1,521
held-out questions (build_mathse_bounty_population.py unescapes with xml.sax.saxutils); candidates are rendered with that title
verbatim, the generator sees the Posts.xml title (== html.unescape of it on all 1,521). The two scorers read the population
differently: the base bank with pandas (carriage returns kept), the mined rounds with csv over gzip.open(..., "rt") (universal
newlines, \\r\\n and \\r -> \\n; 22 held-out rows differ), so an item carries question/answer for the base bank and
mquestion/manswer for the mined rounds.

  python3 t2_qa.py                  CPU checks: dense-text reconstruction and judge-prompt parity against the original builders
  python3 t2_qa.py mathse_bounty    the mathse_bounty checks only
  python3 t2_qa.py so_rounds        the so_bounty / so_accepted mined-round checks only
"""
from __future__ import annotations

import ast, csv, glob, hashlib, io, json, os, random, re, sys, types
from pathlib import Path

import numpy as np

import tasks2 as T2

REPO, HERE = T2.REPO, T2.HERE
AUX = HERE / "aux"
SOD = REPO / "datasets/stackoverflow-votes"
SO_SCORER, BOUNTY_SCORER = SOD / "score_so_votes_bank.py", SOD / "score_bounty_banks.py"
VAB = REPO / "datasets/va_gemma_banks"
MSC = VAB / "score_scaleupC_banks.py"
MDIR = T2.CL / "mathse_accepted"
QT_SPLIT = "datasets/stackoverflow-votes/so_accepted/dense_standard_so_accepted_qtrunc/split"   # == so_votes_qtrunc split, byte-verified on sk3
SB_SPLIT = "datasets/stackoverflow-votes/so_bounty/dense_standard_so_bounty/split"

REG, GEN, POOLS = {}, {}, {}
_C = {}                                              # lazily built shared objects


def _once(key, f):
    if key not in _C:
        _C[key] = f()
    return _C[key]


def _nested(path, outer, inner, ns):
    """Execute the function `inner` defined inside the top-level function `outer` of `path` (e.g. a bank builder's ctx)."""
    tree = ast.parse(Path(path).read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == outer)
    node = next(n for n in fn.body if isinstance(n, ast.FunctionDef) and n.name == inner)
    ns = dict(ns); exec(compile(ast.Module([node], []), str(path), "exec"), ns)
    return ns[inner]


def _dropped(cell):
    """criteria removed by the cell's collapse gate, as recorded in its Layer-1 ledger"""
    d = json.loads((T2.TD / f"results/{cell}_ledger.json").read_text())["collapse_gate"]["dropped"]
    return tuple(x["criterion"] if isinstance(x, dict) else x for x in d)


def _gate(t, lo, hi=None):
    t = (t or "").strip()
    return t if len(t) >= lo and (hi is None or len(t) <= hi) else ""


def _tag_list(s):
    s = str(s or "")
    tags = re.findall(r"'([^']+)'", s) if s.startswith("[") else [t for t in s.split("|") if t]
    return ", ".join(tags)


# ------------------------------------------------------------------ Stack Overflow: shared judge pieces
def _so_judge():
    E = T2.E()
    B = E.names_from(SO_SCORER, ["SO_DIR", "SO_BANK", "SYS_SO", "TRUNC_SRC", "TRUNC_HEAD", "TRUNC_TAIL", "TRUNC_MARK", "_trunc"], extra={"REPO": REPO})
    S = E.names_from(VAB / "score_va_gemma_banks.py", ["parse_tok"])
    ctx_so = _nested(SO_SCORER, "build_so_votes", "ctx", {"_trunc": B["_trunc"]})
    ctx_bounty = _nested(BOUNTY_SCORER, "build_so_bounty", "ctx", {"SOB": types.SimpleNamespace(_trunc=B["_trunc"])})
    return dict(B=B, parse=S["parse_tok"], ctx_so=ctx_so, ctx_bounty=ctx_bounty, rubrics=T2.jl(B["SO_BANK"]))


def _so_spec(ctx_key, base_from=None, cell=None, rounds=(), view=None):
    """base bank of score_so_votes_bank / score_bounty_banks; with `cell`, the mined rounds of the unified_bounty campaign"""
    def spec():
        J = _once("so_judge", _so_judge); ctx = J[ctx_key]; sysm = J["B"]["SYS_SO"]
        d = dict(base=J["rubrics"], mined=[], p_mined=None, parse_mined=None, parse_base=J["parse"], max_model_len=8192,
                 p_base=lambda it, b: f"{sysm}\n\n{ctx(it)}\n\n{b}")
        if base_from:
            d["base_from"] = base_from
        if cell:
            d.update(mined=_ub_mined(cell, rounds), p_mined=_ub_p_mined(cell, view), parse_mined=_ub_maps()["parse_tok"])
        return d
    return spec


def _so_v(items):
    vf = _once("vf_so", lambda: T2.mod(SOD / "va/v_features.py", "vf_t2_qa_so"))
    return np.array([vf.vector(it["answer"]) for it in items], float)


# ------------------------------------------------------------------ unified_bounty campaign: mined rounds (so_bounty, so_accepted, mathse_bounty)
UB = T2.CL / "unified_bounty"
UB_MAPS = UB / "unified_score_gemma_maps.py"
QA_SEP, QA_Q = "\n\nANSWER:\n", "QUESTION: "        # the population-text split of build_mathse_bounty, _rows_mathse and _rows_so_bounty_approx


def _univ(s):
    """a field as csv over gzip.open(..., "rt") returns it (universal newlines: \\r\\n and \\r -> \\n). The mined-round scorer reads the
    populations that way; the base banks read them with pandas, which keeps carriage returns."""
    return io.StringIO(s, newline=None).read()


def _qa_split(text):
    """'QUESTION: <title>\\n\\nANSWER:\\n<answer>' -> (title as stored, title stripped, answer)"""
    q, a = text.split(QA_SEP, 1)
    return q.removeprefix(QA_Q), q.removeprefix(QA_Q).strip(), a


def _mined_qa(text):
    """mquestion / manswer: what _rows_mathse and _rows_so_bounty_approx pass to item_block_mathse for a row with this population text"""
    _, q, a = _qa_split(_univ(text))
    return dict(mquestion=q, manswer=a)


def _ub_maps():
    return _once("ub_maps", lambda: T2.E().names_from(UB_MAPS, ["PERSONA", "TRUNC_MARK", "_trunc", "item_block_mathse", "item_block_so", "NUM",
                                                                "sys_prompt", "parse_tok"]))


def _ub_mined(cell, rounds):
    """A-routed criteria of the cell's rounds, routing-file order. Names and instructions come from <tag>_species_strict.json, the file
    unified_score_gemma_maps.build_job scored (it prefers the strict set; <tag>_species.json maps the same blind ids to other criteria)"""
    return _once("ub_mined_" + cell, lambda: T2.E().routed(UB, cell + "_r%s", rounds, (cell + "_r%s_species_strict.json", "selected"), "blind_id"))


def _ub_extra(cell, rounds):
    """round blocks for shard_frame(extra=): each round's A-routed columns of <tag>_scores.npz, no collapse filter
    (unified_readout.current_blocks keeps exactly these)"""
    mined, extra = _ub_mined(cell, rounds), []
    for rd in rounds:
        z = np.load(UB / f"{cell}_r{rd}_scores.npz", allow_pickle=True); cids = [str(c) for c in z["crit_ids"]]
        cols = [cids.index(c["blind_id"]) for c in mined if c["round"] == rd]
        extra.append((f"A_round{rd}", [str(i) for i in z["row_id"]], np.asarray(z["X"], float)[:, cols]))
    return extra


def _ub_p_mined(cell, view):
    """unified_score_gemma_maps.main's prompt, SYS + item block + criterion block, with the cell's persona"""
    M = _ub_maps(); sysr = M["sys_prompt"](*M["PERSONA"][cell])
    return lambda it, b: f"{sysr}\n\n{view(M, it)}\n\n{b}"


def VIEW_QA(M, it):                                  # _rows_mathse, _rows_so_bounty_approx (title + answer of the population text)
    return M["item_block_mathse"](it["mquestion"], it["manswer"])


def VIEW_SO(M, it):                                  # _rows_so_accepted (title, tags, question body, answer columns)
    return M["item_block_so"](it["mquestion"], it["mtags"], it["mq_body"], it["manswer"])


# ------------------------------------------------------------------ the qtrunc dense view
QT_MARGIN, QT_MIN_BODY_TOKENS, QT_DROPPED = 8, 9, "(question body omitted for length)"
_SENT = "\x00QTRUNC_QBODY\x00"


def _tokenizer():
    """Llama-3.1-8B tokenizer (tokenizers library), loaded on first use: aux copy, then the shared HF caches."""
    def load():
        from tokenizers import Tokenizer
        cands = [os.environ.get("QTRUNC_TOKENIZER", ""), str(AUX / "llama31_8b_tokenizer/tokenizer.json")]
        for pat in ("/lfs/skampere*/0/shared_hf_cache/models--meta-llama--Llama-3.1-8B/snapshots/*/tokenizer.json",
                    os.path.expanduser("~/.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B/snapshots/*/tokenizer.json")):
            cands += sorted(glob.glob(pat))
        path = next((c for c in cands if c and os.path.exists(c)), None)
        assert path, "Llama-3.1-8B tokenizer.json not found (aux/llama31_8b_tokenizer/ or a shared HF cache); set QTRUNC_TOKENIZER"
        return Tokenizer.from_file(path)
    return _once("tok", load)


def _hf_clean(s):
    """transformers PreTrainedTokenizerBase.clean_up_tokenization, which decode() applies for this tokenizer"""
    return (s.replace(" .", ".").replace(" ?", "?").replace(" !", "!").replace(" ,", ",").replace(" ' ", "'")
             .replace(" n't", "n't").replace(" 'm", "'m").replace(" 's", "'s").replace(" 've", "'ve").replace(" 're", "'re"))


def qtrunc(it, window=1024):
    """so_accepted / so_votes dense text of an item dict(question, tags, q_body, answer)"""
    ctx = _once("so_judge", _so_judge)["ctx_so"]; tok = _tokenizer()
    n = lambda s, special=True: len(tok.encode(s, add_special_tokens=special).ids)
    ab = ctx(it)
    if n(ab) <= window:
        return ab
    parts = ctx(dict(it, q_body=_SENT)).split(_SENT); assert len(parts) == 2
    head, tail = parts; qb = ab[len(head):len(ab) - len(tail)]; assert ab == head + qb + tail
    k = window - QT_MARGIN - n(head) - n(tail, False)
    body = _hf_clean(tok.decode(tok.encode(qb, add_special_tokens=False).ids[:k])) if k >= QT_MIN_BODY_TOKENS else QT_DROPPED
    return head + body + tail


# ------------------------------------------------------------------ so_accepted / so_votes (pool set "so")
def _so_pop():
    def load():
        import pandas as pd
        d = pd.read_csv(SOD / "va/population.csv.gz")          # read exactly as build_so_votes reads it (str() of each cell)
        return {str(r.row_id): dict(group=str(r.group), q_title=str(r.q_title), tags=str(r.tags), q_body=str(r.q_body), body=str(r.body),
                                    y_accepted=int(r.y_accepted), y_vote=None if r.y_vote != r.y_vote else int(r.y_vote)) for r in d.itertuples()}
    return _once("so_pop", load)


def _so_held():
    return _once("so_held", lambda: T2.held_rows(QT_SPLIT))


def _so_rows():
    """held-out rows of both dense models (so_accepted_qtrunc split = so_votes_qtrunc split), stored dense text"""
    pop = _so_pop(); out = []
    for r in _so_held().itertuples():
        q = pop[r.row_id]; assert q["group"] == r.group
        out.append(dict(id=r.row_id, y_accepted=int(r.judgement), y_vote=q["y_vote"], question=q["q_title"], tags=q["tags"], q_body=q["q_body"],
                        answer=q["body"], text=r.text, **_so_mfields(q["q_title"], q["tags"], q["q_body"], q["body"])))
    return out


def _so_mfields(title, tags, q_body, answer):
    """the columns as _rows_so_accepted reads them (csv, universal newlines)"""
    return dict(mquestion=_univ(title), mtags=_univ(tags), mq_body=_univ(q_body), manswer=_univ(answer))


SO_ACC_ROUNDS = ("1", "2", "3")


def _so_task(task, ykey, dense):
    yk = "y_accepted" if task == "so_accepted" else "y_vote"

    def refs():                                      # one pick for both tasks (salt "so"), so their reference rows coincide
        keep = ("id", "question", "tags", "q_body", "answer", "text", "mquestion", "mtags", "mq_body", "manswer")
        return [dict(y=int(r[yk]), **{k: r[k] for k in keep}) for r in T2.pick("so", _so_rows())]

    def item(p, body):
        it = dict(question=p["title"], tags=p["tags"], q_body=p["q_body"], answer=body)
        it["text"] = qtrunc(it, dense[1])
        return dict(it, **_so_mfields(p["title"], p["tags"], p["q_body"], body))

    def build():
        mn = T2.E().names_from(SOD / "build_so_votes_population.py", ["MIN_CHARS"])["MIN_CHARS"]      # answer body >= 50 chars after strip
        # base scores of every reference row and candidate: the stored base-only files bank_scores_so_accepted_baseonly__<tag>.npz
        # (so_accepted and so_votes share the bank, the rendering and the items); only so_accepted has mined rounds
        acc = task == "so_accepted"
        spec = (_so_spec("ctx_so", base_from="so_accepted_baseonly", cell="so_accepted", rounds=SO_ACC_ROUNDS, view=VIEW_SO) if acc
                else _so_spec("ctx_so", base_from="so_accepted_baseonly"))
        return dict(domain="Coding", flip=False, pools=T2.std_pools("so"), cands=T2.std_cands("so"),
                    body=lambda p, raw: _gate(raw, mn), item=item, refs=refs, spec=spec, v=_so_v,
                    frame=lambda: T2.shard_frame("outputs/va_gemma_banks_so_votes", "so_votes", ykey, [r["id"] for r in _so_rows()],
                                                 extra=_ub_extra("so_accepted", SO_ACC_ROUNDS) if acc else None, drop_a=_dropped(task)),
                    dense=dense)
    return build


# dense: (adapter, max_length, seed-42 AUC on the pooled eval+test rows; the 3-seed-mean test AUCs are .7433 / .7231)
REG["so_accepted"] = _so_task("so_accepted", "accepted_verdict",
                              ("datasets/stackoverflow-votes/so_accepted/dense_standard_so_accepted_qtrunc/rm_out_seed42/best_model", 1024, .7437))
REG["so_votes"] = _so_task("so_votes", "vote_score",
                           ("datasets/stackoverflow-votes/va/dense_standard_so_votes_qtrunc/rm_out_seed42/best_model", 1024, .7251))


def _so_pools():
    pop, seen, rows = _so_pop(), set(), []
    for r in _so_held().itertuples():
        if r.group in seen:
            continue
        seen.add(r.group); q = pop[r.row_id]
        rows.append(dict(pool_id=r.group, title=q["q_title"], tags=q["tags"], q_body=q["q_body"]))
    return dict(prompt_is="the Stack Overflow question (title, tags, body) of a question whose answers are held out by both dense models "
                          "(so_accepted_qtrunc, so_votes_qtrunc)", n_heldout_questions=len(rows), pools=T2.pick_pools("so", rows))


SO_BASE = ("Write ONE complete answer to the Stack Overflow question below, as a post on the site (Markdown, code in fenced blocks). "
           "Output only the answer body - no greeting, no title, no notes.")
SO_PERSONA = {"human": "You are a real human user of Stack Overflow - write like a human, not like an AI. ",
              "veryhuman": "You are a very human Python programmer: idiosyncratic voice, small imperfections, personal asides, the kind of answer only a specific person would post. Do not write like an AI. ",
              "casual": "You are a Stack Overflow user dashing off a quick answer between tasks because you know this one. ",
              "literary": "You are an experienced senior engineer writing a careful, polished, well-structured answer. "}
SO_BODY_CHARS = 6000                                 # generator prompt only: the question body's first 6,000 characters (rung2_mathse_bodies convention)


def _so_user(p):
    return f"QUESTION TITLE: {p['title'].strip()}\nQUESTION TAGS: {_tag_list(p['tags'])}\n\nQUESTION:\n{p['q_body'].strip()[:SO_BODY_CHARS]}"


GEN["so"] = dict(base=SO_BASE, persona=SO_PERSONA, maxtok=1200, user=_so_user, brief=None)
POOLS["so"] = _so_pools


# ------------------------------------------------------------------ so_bounty (pool set "so_bounty")
def _sb_q():
    return _once("sb_q", lambda: json.loads((AUX / "so_bounty_questions.json").read_text())["questions"])


def _sb_rows():
    Q = _sb_q(); out = []
    for r in T2.held_rows(SB_SPLIT).itertuples():
        q = Q[r.group]
        out.append(dict(id=r.row_id, y=int(r.judgement), question=q["q_title"], tags=q["tags"], q_body=q["q_body"],
                        answer=r.text.split("\n\nANSWER:\n", 1)[1], text=r.text, group=r.group, **_mined_qa(r.text)))
    return out


def _sb_text(title, body):                           # build_so_bounty_cell.py: text = f"QUESTION: {q_title.strip()}\n\nANSWER:\n{body}"
    return f"QUESTION: {title.strip()}\n\nANSWER:\n{body}"


SB_ROUNDS = ("1", "2", "3", "4")


def _sb_task():
    """Mined rounds: unified_score_gemma_maps scored so_bounty WITHOUT its aux files (sk2 logs of rounds 2-4 print the approximation
    warning; the round-1 lines of score_r1.log were overwritten, and no aux file was ever on sk2), i.e. _rows_so_bounty_approx:
    title + answer of the population text, no tags, no question body. The base bank saw tags and body; the mined rounds did not."""
    G = T2.E().names_from(SOD / "build_so_bounty_cell.py", ["MIN_CHARS", "MAX_CHARS"])
    keep = ("id", "y", "question", "tags", "q_body", "answer", "text", "mquestion", "manswer")

    def item(p, body):
        text = _sb_text(p["title"], body)
        return dict(question=p["title"], tags=p["tags"], q_body=p["q_body"], answer=body, text=text, **_mined_qa(text))

    return dict(domain="Coding", flip=False, pools=T2.std_pools("so_bounty"), cands=T2.std_cands("so_bounty"),
                body=lambda p, raw: _gate(raw, G["MIN_CHARS"], G["MAX_CHARS"]), item=item,
                refs=lambda: [{k: r[k] for k in keep} for r in T2.pick("so_bounty", _sb_rows())],
                spec=_so_spec("ctx_bounty", base_from="so_bounty_baseonly", cell="so_bounty", rounds=SB_ROUNDS, view=VIEW_QA), v=_so_v,
                frame=lambda: T2.shard_frame("outputs/va_gemma_banks_so_bounty", "so_bounty", "bounty", [r["id"] for r in _sb_rows()],
                                             extra=_ub_extra("so_bounty", SB_ROUNDS), drop_a=_dropped("so_bounty")),
                dense=("datasets/stackoverflow-votes/so_bounty/dense_standard_so_bounty/rm_out_seed42/best_model", 1024, .7952))


REG["so_bounty"] = _sb_task


def _sb_pools():
    Q, seen, rows = _sb_q(), set(), []
    for r in T2.held_rows(SB_SPLIT).itertuples():
        if r.group not in seen:
            seen.add(r.group); q = Q[r.group]
            rows.append(dict(pool_id=r.group, title=q["q_title"], tags=q["tags"], q_body=q["q_body"]))
    return dict(prompt_is="the Stack Overflow question (title, tags, body as the bounty dump stores it, <= 2,000 chars) of a question "
                          "whose answers are held out by the so_bounty dense model", n_heldout_questions=len(rows), pools=T2.pick_pools("so_bounty", rows))


GEN["so_bounty"] = dict(base=SO_BASE, persona=SO_PERSONA, maxtok=1200, user=_so_user, brief=None)
POOLS["so_bounty"] = _sb_pools


def _baseonly(task, ctx_key):
    """<task>_baseonly: the task with its base bank judged directly (no base_from, no mined rounds). score_bank_ext under this name
    writes bank_scores_<task>_baseonly__<tag>.npz, the file <task>'s own spec reuses. The open and codex files of that name are the
    2026-11-11 runs (copied from bank_scores_<task>__<tag>.npz before the mined rounds were added); new item sets (xoutcome.py)
    are judged under this name first. Scoring entry only: it has no read-out of its own."""
    def build():
        d = dict(T2.get(task)); d["spec"] = _so_spec(ctx_key)
        return d
    return build


REG["so_accepted_baseonly"] = _baseonly("so_accepted", "ctx_so")
REG["so_bounty_baseonly"] = _baseonly("so_bounty", "ctx_bounty")


# ------------------------------------------------------------------ mathse_accepted_verdict (pool set "mathse_accepted")
def _ms_rows():
    """held-out rows: closure population (ids, labels, dense split, the mined rounds' text) + the v2_va population text
    (the base bank's and the dense model's text; they differ from the closure text only by CRLF on 16 held-out rows)"""
    def load():
        import pandas as pd
        c = pd.read_csv(MDIR / "mathse_accepted_population.csv", dtype=str, keep_default_na=False)
        c = c[c.dense_split.isin(["eval", "test"])]
        v = pd.read_csv(REPO / "datasets/math-stackexchange/v2_va/population.csv.gz", dtype=str, keep_default_na=False).set_index("row_id")
        out = []
        for r, t in zip(c.itertuples(), v.loc[list(c.id)].text):
            q, a = t.split("\n\nANSWER:\n", 1)
            out.append(dict(id=r.id, y=int(r.judgement), group=r.group, text=t, mtext=r.text, title=q.removeprefix("QUESTION: "),
                            question=q.removeprefix("QUESTION: ").strip(), answer=a))
        return out
    return _once("ms_rows", load)


def _ms_item(p, body):
    text = f"QUESTION: {p['title']}\n\nANSWER:\n{body}"       # build_multiy_v2.py's text template
    return dict(text=text, mtext=text.replace("\r\n", "\n"), question=p["title"].strip(), answer=body)


def _ms_spec():
    E = T2.E()
    S = E.names_from(VAB / "score_va_gemma_banks.py", ["parse_tok"])
    C = E.names_from(MSC, ["MATHSE_BANK", "SYS_MATHSE", "TRUNC_SRC", "TRUNC_HEAD", "TRUNC_TAIL", "TRUNC_MARK", "_trunc"], extra={"REPO": REPO})
    ctx = _nested(MSC, "build_mathse_multiy", "ctx", {"_trunc": C["_trunc"]})
    M = E.names_from(MDIR / "score_gemma_maps.py", ["PERSONA", "NUM", "TRUNC_SRC", "TRUNC_HEAD", "TRUNC_TAIL", "TRUNC_MARK", "bank_trunc", "sys_prompt", "parse_tok"])
    persona, noun = M["PERSONA"]["mathse_accepted"]; sysm = M["sys_prompt"](persona, noun); sysb = C["SYS_MATHSE"]
    mined = E.routed(MDIR, "mathse_accepted_r%s", ("1", "2"), ("mathse_accepted_r%s_species.json", "selected"), "blind_id")
    return dict(base=T2.jl(C["MATHSE_BANK"]), mined=mined, parse_base=S["parse_tok"], parse_mined=M["parse_tok"], max_model_len=8192,
                p_base=lambda it, b: f"{sysb}\n\n{ctx(it)}\n\n{b}",
                p_mined=lambda it, b: f"{sysm}\n\n{noun}:\n{M['bank_trunc'](it['mtext'])}\n\n{b}")


def _ms_task():
    G = T2.E().names_from(REPO / "datasets/math/stackexchange/build_multiy_v2.py", ["MIN_CHARS", "MAX_CHARS"])
    vf = T2.mod(REPO / "datasets/math/stackexchange/va/v_features.py", "vf_t2_qa_mathse")
    keep = ("id", "y", "text", "mtext", "question", "answer")
    return dict(domain="Math", flip=False, pools=T2.std_pools("mathse_accepted"), cands=T2.std_cands("mathse_accepted"),
                body=lambda p, raw: _gate(raw, G["MIN_CHARS"], G["MAX_CHARS"]), item=_ms_item,
                refs=lambda: [{k: r[k] for k in keep} for r in T2.pick("mathse_accepted_verdict", _ms_rows())],
                spec=_ms_spec, v=lambda items: np.array([vf.vector(it["answer"]) for it in items], float),
                frame=lambda: T2.fusion_frame("mathse_accepted_verdict"),
                dense=("datasets/math-stackexchange/v2_va/dense_standard_mathse_accepted_verdict/rm_out_seed42/best_model", 1024, .6439))


REG["mathse_accepted_verdict"] = _ms_task


def _ms_pools():
    bodies = json.loads((AUX / "mathse_accepted_qbodies.json").read_text()); seen, rows = set(), []
    for r in _ms_rows():
        if r["group"] not in seen:
            seen.add(r["group"]); b = bodies.get(r["group"])
            rows.append(dict(pool_id=r["group"], title=r["title"], body=(b or {}).get("body") or None))
    return dict(prompt_is="question title (population text) + question body from Posts.xml (rung2_mathse_bodies.py parsing, <= 6,000 chars) "
                          "of a question whose answers are held out by the mathse_accepted_verdict dense model",
                n_heldout_questions=len(rows), pools=T2.pick_pools("mathse_accepted", rows))


def _ms_gen():
    R = T2.E().names_from(T2.R2 / "rung2_generate_pools.py", ["BASE", "PERSONA", "MAXTOK", "user_msg"])
    return dict(base=R["BASE"]["mathse"], persona=R["PERSONA"]["mathse"], maxtok=R["MAXTOK"]["mathse"], brief=None,
                user=lambda p: R["user_msg"]("mathse", dict(prompt=p["title"].strip(), body=p.get("body"))))


GEN["mathse_accepted"] = _ms_gen()
POOLS["mathse_accepted"] = _ms_pools


# ------------------------------------------------------------------ mathse_bounty (pool set "mathse_bounty")
MB_SPLIT = "datasets/math-se/mathse_bounty/dense_standard_mathse_bounty/split"
MB_POP = REPO / "datasets/math-se/mathse_bounty/population.csv.gz"
MB_ROUNDS = ("1", "2", "3", "4", "5")


def _mb_fields(text):
    """judge fields of a population text: question / answer as score_bounty_banks.build_mathse_bounty derives them (pandas read,
    carriage returns kept), mquestion / manswer as unified_score_gemma_maps._rows_mathse does (universal newlines)"""
    t, q, a = _qa_split(text)
    return dict(title=t, question=q, answer=a, **_mined_qa(text))


def _mb_rows():
    """held-out rows of the dense model (split eval + test; their text is the population text on every row)"""
    return _once("mb_rows", lambda: [dict(id=r.row_id, y=int(r.judgement), group=r.group, text=r.text, **_mb_fields(r.text))
                                      for r in T2.held_rows(MB_SPLIT).itertuples()])


def _mb_item(p, body):
    text = f"QUESTION: {p['title']}\n\nANSWER:\n{body}"       # build_mathse_bounty_cell.py's template; p["title"] = the population q_title, verbatim
    return dict(text=text, **_mb_fields(text))


def _mb_spec():
    E = T2.E()
    S = E.names_from(VAB / "score_va_gemma_banks.py", ["parse_tok"])
    C = E.names_from(MSC, ["MATHSE_BANK", "SYS_MATHSE", "TRUNC_SRC", "TRUNC_HEAD", "TRUNC_TAIL", "TRUNC_MARK", "_trunc"], extra={"REPO": REPO})
    ctx = _nested(BOUNTY_SCORER, "build_mathse_bounty", "ctx", {"C": types.SimpleNamespace(_trunc=C["_trunc"])})
    sysb = C["SYS_MATHSE"]
    return dict(base=T2.jl(C["MATHSE_BANK"]), mined=_ub_mined("mathse_bounty", MB_ROUNDS), parse_base=S["parse_tok"], parse_mined=_ub_maps()["parse_tok"],
                max_model_len=8192, p_base=lambda it, b: f"{sysb}\n\n{ctx(it)}\n\n{b}", p_mined=_ub_p_mined("mathse_bounty", VIEW_QA))


def _mb_frame():
    """[V | A_base (31: the ledger's collapse gate drops one) | A-routed columns of rounds 1-5] on the held-out rows"""
    return T2.shard_frame("outputs/va_gemma_banks_mathse_bounty", "mathse_bounty", "bounty", [r["id"] for r in _mb_rows()],
                          extra=_ub_extra("mathse_bounty", MB_ROUNDS), drop_a=_dropped("mathse_bounty"))


def _mb_task():
    G = T2.E().names_from(REPO / "datasets/math/stackexchange/build_multiy_v2.py", ["MIN_CHARS", "MAX_CHARS"])
    vf = T2.mod(REPO / "datasets/math/stackexchange/va/v_features.py", "vf_t2_qa_mathse_bounty")
    keep = ("id", "y", "text", "question", "answer", "mquestion", "manswer")
    # dense: the stored seed-42 adapter is empty; retrained 2026-11-15 with the recipe of record. AUC = the ORIGINAL seed-42 run on the
    # pooled eval+test rows (rm_out_seed42/preds_eval.csv + preds_test.csv; eval .7973, test .7273)
    return dict(domain="Math", flip=False, pools=T2.std_pools("mathse_bounty"), cands=T2.std_cands("mathse_bounty"),
                body=lambda p, raw: _gate(raw, G["MIN_CHARS"], G["MAX_CHARS"]), item=_mb_item,
                refs=lambda: [{k: r[k] for k in keep} for r in T2.pick("mathse_bounty", _mb_rows())],
                spec=_mb_spec, v=lambda items: np.array([vf.vector(it["answer"]) for it in items], float), frame=_mb_frame,
                dense=("datasets/math-se/mathse_bounty/dense_standard_mathse_bounty/rm_out_seed42_retrain20261115/best_model", 1024, .7634))


REG["mathse_bounty"] = _mb_task


def _mb_pools():
    Q, seen, rows = json.loads((AUX / "mathse_bounty_qbodies.json").read_text()), set(), []
    for r in _mb_rows():
        if r["group"] not in seen:
            seen.add(r["group"]); q = Q.get(r["group"]) or {}
            rows.append(dict(pool_id=r["group"], title=r["title"], q_title=q.get("title") or None, body=q.get("body") or None))
    return dict(prompt_is="question title + body from Posts.xml (rung2_mathse_bodies.py parsing, <= 6,000 chars) of a question whose answers "
                          "are held out by the mathse_bounty dense model; `title` = the population q_title, used only to render candidates",
                n_heldout_questions=len(rows), pools=T2.pick_pools("mathse_bounty", rows))


def _mb_gen():
    R = T2.E().names_from(T2.R2 / "rung2_generate_pools.py", ["BASE", "PERSONA", "MAXTOK", "user_msg"])
    return dict(base=R["BASE"]["mathse"], persona=R["PERSONA"]["mathse"], maxtok=R["MAXTOK"]["mathse"], brief=None,
                user=lambda p: R["user_msg"]("mathse", dict(prompt=(p.get("q_title") or p["title"]).strip(), body=p.get("body"))))


GEN["mathse_bounty"] = _mb_gen()
POOLS["mathse_bounty"] = _mb_pools


# ------------------------------------------------------------------ CPU checks
def _orig_builder(path, fn, wanted, extra):
    shim = types.SimpleNamespace(load_module=lambda p_, a_: T2.mod(p_, a_), scramble=None)
    ns = T2.E().names_from(path, wanted + [fn], extra={"REPO": REPO, "S": shim, "random": random, **extra})
    return ns[fn]()


def check(n_parity=3):
    sha = lambda s: hashlib.sha256(s.encode()).hexdigest()[:16]
    BD = T2.E().BLOCK_D; BI = T2.E().BLOCK_I
    # 1. dense-text reconstruction on every held-out human row
    rows = _so_rows(); ok = [qtrunc(r) == r["text"] for r in rows]
    print(f"[qtrunc] so_accepted/so_votes held-out rows re-rendered: {sum(ok)}/{len(ok)} exact")
    sb = _sb_rows(); print(f"[so_bounty] dense text re-rendered: {sum(_sb_text(r['question'], r['answer']) == r['text'] for r in sb)}/{len(sb)} exact")
    ms = _ms_rows()
    print(f"[mathse] dense text re-rendered: {sum(_ms_item(r, r['answer'])['text'] == r['text'] for r in ms)}/{len(ms)} exact; "
          f"mined text: {sum(_ms_item(r, r['answer'])['mtext'] == r['mtext'] for r in ms)}/{len(ms)} exact")
    # 2. judge-prompt parity against the original bank builders (executed from source, CPU)
    b = _orig_builder(SO_SCORER, "build_so_votes", ["SO_DIR", "SO_BANK", "SYS_SO", "TRUNC_SRC", "TRUNC_HEAD", "TRUNC_TAIL", "TRUNC_MARK", "_trunc", "SEED"], {})
    orig = {r["id"]: r for r in b["items"]}
    for task in ("so_accepted", "so_votes"):
        T = T2.get(task); sp = T["spec"](); refs = T["refs"]()[:n_parity]
        same = [f"{b['sys']}\n\n{b['ctx'](orig[r['id']])}\n\n{b['blocks'][j]}" == sp["p_base"](r, BD(sp["base"][j])) for r in refs for j in range(len(sp["base"]))]
        print(f"[parity] {task}: base prompts identical to build_so_votes on {sum(same)}/{len(same)} (rows x criteria)")
    T = T2.get("so_bounty"); sp = T["spec"](); refs = T["refs"]()[:n_parity]; J = _once("so_judge", _so_judge)
    print(f"[parity] so_bounty: build_so_bounty ctx == build_so_votes ctx on all {len(_sb_rows())} held-out rows: "
          f"{all(J['ctx_bounty'](r) == J['ctx_so'](r) for r in _sb_rows())}")
    print("[parity] so_bounty prompt sha256[:16] for the sk3 comparison (row id, criterion index):")
    for r in refs:
        for j in (0, 17, 39):
            print(f"   {r['id']} {j} {sha(sp['p_base'](r, BD(sp['base'][j])))}")
    m = _orig_builder(MSC, "build_mathse_multiy", ["MATHSE_DIR", "MATHSE_BANK", "SYS_MATHSE", "TRUNC_SRC", "TRUNC_HEAD", "TRUNC_TAIL", "TRUNC_MARK", "_trunc"],
                      {"SEED": 0})
    morig = {str(r["id"]): r for r in m["items"]}; T = T2.get("mathse_accepted_verdict"); sp = T["spec"](); refs = T["refs"]()[:n_parity]
    same = [f"{m['sys']}\n\n{m['ctx'](morig[r['id']])}\n\n{m['blocks'][j]}" == sp["p_base"](r, BD(sp["base"][j])) for r in refs for j in range(len(sp["base"]))]
    print(f"[parity] mathse_accepted_verdict: base prompts identical to build_mathse_multiy on {sum(same)}/{len(same)}")
    M = T2.E().names_from(MDIR / "score_gemma_maps.py", ["PERSONA", "NUM", "TRUNC_SRC", "TRUNC_HEAD", "TRUNC_TAIL", "TRUNC_MARK", "bank_trunc", "sys_prompt", "build_job"],
                          extra={"HERE": MDIR, "csv": __import__("csv")})
    same = []
    for rd in ("1", "2"):
        job = M["build_job"](f"mathse_accepted_r{rd}"); SYS = M["sys_prompt"](job["persona"], job["noun"]); jr = {r["id"]: r for r in job["rows"]}
        crit = {c["id"]: c for c in job["crits"]}
        for c in [c for c in sp["mined"] if c["round"] == rd]:
            blk = f"CRITERION: {crit[c['blind_id']]['name']}\nINSTRUCTION: {crit[c['blind_id']]['instruction']}\n\nAnswer with one token:"   # score_gemma_maps.main
            same += [f"{SYS}\n\n{job['noun']}:\n{M['bank_trunc'](jr[r['id']]['text'])}\n\n{blk}" == sp["p_mined"](r, BI(c)) for r in refs]
    print(f"[parity] mathse_accepted_verdict: mined prompts identical to score_gemma_maps (rounds 1-2, {len(sp['mined'])} A-routed) on {sum(same)}/{len(same)}")
    check_mathse_bounty(n_parity)
    check_so_rounds(n_parity)


def check_mathse_bounty(n_parity=3):
    BD, BI = T2.E().BLOCK_D, T2.E().BLOCK_I
    rows = _mb_rows(); T = T2.get("mathse_bounty"); sp = T["spec"](); refs = T["refs"]()
    cr = [r for r in rows if "\r" in r["text"]]; prow = refs[:n_parity] + cr[:3]      # 3 reference rows + 3 held-out rows with carriage returns
    print(f"[mathse_bounty] held-out rows {len(rows)}, refs {len(refs)}; dense text re-rendered by item(): "
          f"{sum(_mb_item(r, r['answer'])['text'] == r['text'] for r in rows)}/{len(rows)} exact; rows with CR {len(cr)}")
    # base bank: build_mathse_bounty executed from source (CPU)
    C = T2.E().names_from(MSC, ["SYS_MATHSE", "TRUNC_SRC", "TRUNC_HEAD", "TRUNC_TAIL", "TRUNC_MARK", "_trunc"], extra={"REPO": REPO})
    b = _orig_builder(BOUNTY_SCORER, "build_mathse_bounty", ["SEED"], {"C": types.SimpleNamespace(SYS_MATHSE=C["SYS_MATHSE"], _trunc=C["_trunc"])})
    orig = {r["id"]: r for r in b["items"]}
    meta = json.loads((REPO / "outputs/va_gemma_banks_mathse_bounty/mathse_bounty_meta.json").read_text())
    print(f"[parity] mathse_bounty base bank: {len(sp['base'])} criteria, names == shard meta a_names {[m['name'] for m in sp['base']] == meta['a_names']}, "
          f"BLOCK_D == builder blocks {[BD(m) for m in sp['base']] == b['blocks']}, V input (answer) identical on "
          f"{sum(orig[r['id']]['answer'] == r['answer'] for r in rows)}/{len(rows)} held-out rows")
    same = [f"{b['sys']}\n\n{b['ctx'](orig[r['id']])}\n\n{b['blocks'][j]}" == sp["p_base"](r, BD(sp["base"][j])) for r in prow for j in range(len(sp["base"]))]
    allr = sum(f"{b['sys']}\n\n{b['ctx'](orig[r['id']])}\n\n{b['blocks'][0]}" == sp["p_base"](r, BD(sp["base"][0])) for r in rows)
    print(f"[parity] mathse_bounty: base prompts identical to build_mathse_bounty on {sum(same)}/{len(same)} ({len(prow)} rows x criteria); "
          f"criterion 1 on all held-out rows {allr}/{len(rows)}")
    _check_rounds("mathse_bounty", MB_ROUNDS, sp, rows, prow)
    _check_frame("mathse_bounty", T, rows, ("outputs/va_gemma_banks_mathse_bounty", "mathse_bounty", "bounty"), "y")


def _check_rounds(cell, rounds, sp, rows, prow):
    """mined-round parity: unified_score_gemma_maps.build_job executed from source, unified_cells replaced by its POP paths only.
    Prompts on `prow` x every A-routed criterion; system prompt + item block on every held-out row."""
    BI = T2.E().BLOCK_I
    M = T2.E().names_from(UB_MAPS, ["PERSONA", "TRUNC_MARK", "_trunc", "item_block_mathse", "item_block_so", "NUM", "sys_prompt", "_rows_mathse",
                                    "_rows_so_accepted", "_rows_so_bounty_approx", "build_job"], extra={"HERE": UB, "csv": csv})
    pops = {"mathse_bounty": MB_POP, "so_bounty": SOD / "so_bounty/population.csv.gz", "so_accepted": SOD / "va/population.csv.gz"}
    prev = sys.modules.get("unified_cells"); sys.modules["unified_cells"] = types.SimpleNamespace(POP=pops)
    try:
        for rd in rounds:
            job = M["build_job"](f"{cell}_r{rd}"); SYS = M["sys_prompt"](job["persona"], job["noun"])
            jr = {r["id"]: r for r in job["rows"]}; crit = {c["id"]: c for c in job["crits"]}
            z = np.load(UB / f"{cell}_r{rd}_scores.npz", allow_pickle=True); zn = dict(zip([str(c) for c in z["crit_ids"]], [str(n) for n in z["crit_names"]]))
            mc = [c for c in sp["mined"] if c["round"] == rd]; same, names = [], []
            for c in mc:
                k = crit[c["blind_id"]]
                blk = f"CRITERION: {k['name']}\nINSTRUCTION: {k['instruction']}\n\nAnswer with one token:"      # unified_score_gemma_maps.main
                names.append(c["name"] == k["name"] == zn[c["blind_id"]] and c["instruction"] == k["instruction"])
                same += [f"{SYS}\n\n{jr[r['id']]['item_block']}\n\n{blk}" == sp["p_mined"](r, BI(c)) for r in prow]
            ib = sum(f"{SYS}\n\n{jr[r['id']]['item_block']}\n\n" == sp["p_mined"](r, "") for r in rows)
            print(f"[parity] {cell} round {rd}: {len(mc)} A-routed of {len(job['crits'])}; name+instruction == build_job == scores npz "
                  f"{sum(names)}/{len(names)}; mined prompts identical {sum(same)}/{len(same)}; system prompt + item block on all held-out rows {ib}/{len(rows)}")
    finally:
        if prev is None:
            sys.modules.pop("unified_cells", None)
        else:
            sys.modules["unified_cells"] = prev


def _check_frame(task, T, rows, shards, ycol):
    fr = T["frame"](); bank = fr["bank"]; c0 = 0
    print(f"[frame] {task}: bank {bank.shape}, positives {int(fr['y'].sum())}, questions {len(set(fr['groups']))}, family {fr['family']}")
    for nm, k in fr["blocks"]:
        print(f"   {nm:9s} {k:3d} cols, NaN {np.isnan(bank[:, c0:c0 + k]).mean():.4f}"); c0 += k
    pos = {d: i for i, d in enumerate(fr["ids"])}; S_ = T2.load_shards(shards[0], shards[1]); sp_ = {d: i for i, d in enumerate(S_["ids"])}
    yy = [int(S_["ys"][shards[2]][sp_[r["id"]]]) == r[ycol] for r in rows]
    print(f"[frame] stored label == split judgement on {sum(yy)}/{len(yy)}; every held-out row in the frame: {all(r['id'] in pos for r in rows)}")


def check_so_rounds(n_parity=3):
    """so_bounty (rounds 1-4, title + answer view) and so_accepted (rounds 1-3, column view): mined parity and frames; so_votes resolves"""
    for task, rows, rounds, mk, bk, shards, ycol in (
            ("so_bounty", _sb_rows(), SB_ROUNDS, ("mquestion", "manswer"), ("question", "answer"), ("outputs/va_gemma_banks_so_bounty", "so_bounty", "bounty"), "y"),
            ("so_accepted", _so_rows(), SO_ACC_ROUNDS, ("mquestion", "mtags", "mq_body", "manswer"), ("question", "tags", "q_body", "answer"),
             ("outputs/va_gemma_banks_so_votes", "so_votes", "accepted_verdict"), "y_accepted")):
        T = T2.get(task); sp = T["spec"](); refs = T["refs"]()
        cr = [r for r in rows if _univ(r["text"]) != r["text"] or any(_univ(r[k]) != r[k] for k in bk)]
        diff = [r for r in rows if any(r[m] != (r[b].strip() if m == "mquestion" and task == "so_bounty" else r[b]) for m, b in zip(mk, bk))]
        print(f"[{task}] held-out rows {len(rows)}, refs {len(refs)}, base_from {sp.get('base_from')}, mined {len(sp['mined'])}; rows with a carriage return "
              f"{len(cr)}; rows whose mined-view fields differ from the base-view fields {len(diff)}")
        _check_rounds(task, rounds, sp, rows, refs[:n_parity] + cr[:3])
        _check_frame(task, T, rows, shards, ycol)
    sp = T2.get("so_votes")["spec"]()
    print(f"[so_votes] spec resolves: base_from {sp.get('base_from')}, base {len(sp['base'])}, mined {len(sp['mined'])}")


if __name__ == "__main__":
    {"mathse_bounty": check_mathse_bounty, "so_rounds": check_so_rounds}.get(" ".join(sys.argv[1:]), check)()
