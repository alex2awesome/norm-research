#!/usr/bin/env python3
"""Pool extension, second wave: the three Journalism tasks.

  bbc_mostread                    BBC most-read            pool set "bbc"       label 1 = in the most-read top 10 of the capture
  journalism_tweets               Tweet engagement         pool set "tweets"    label 1 = likes above the outlet-day median
                                  (dense = the va_v3 adapter, as in the paper's row; held-out = its eval+test rows in the scored population)
  homepage_curation_storygrouped  Homepage placement       pool set "homepage"  label 1 = top half of the page's top zone

All three share the V module datasets/news-homepages/va/v_features.py (23 features on the headline only).
System prompts, item views, truncations and parsers are read from the original scorers by name; the item
views (`ctx`), which are functions nested inside the bank builders, are read with _inner_def:
  bbc_mostread    base   datasets/bbc-mostread/score_mostread_bank.py (SYS_BBC, build_bbc_mostread.ctx)
                  mined  closure/bbc_mostread/score_gemma_maps.py (PERSONA, sys_prompt, bank_trunc, parse_tok), rounds 1-5
  tweets          base   datasets/journalism-tweets/score_tweets_bank.py (SYS_TW, build_journalism_tweets.ctx)
  homepage        base   datasets/va_gemma_banks/score_homepage_v2_bank.py (SYS_HOMEPAGE_V2, _build.ctx)
  base parser     datasets/va_gemma_banks/score_va_gemma_banks.py parse_tok
`python3 t2_news.py --parity` executes the original builders (no GPU) and asserts byte-identical judge
prompts and identical V vectors on 3 held-out rows per task (mined prompts too for bbc_mostread).

No natural prompt exists in any of the three populations, so every pool set is brief-driven: the brief
states the story in neutral words, written backwards from the human headline.
"""
from __future__ import annotations

import ast, csv, json, os, re, sys
from pathlib import Path

import numpy as np

import tasks2 as T2

REPO, AUX = T2.REPO, T2.HERE / "aux"
VF = REPO / "datasets/news-homepages/va/v_features.py"
S_PATH = REPO / "datasets/va_gemma_banks/score_va_gemma_banks.py"
BBC_SCORER = REPO / "datasets/bbc-mostread/score_mostread_bank.py"
BBC_MAPS = T2.CL / "bbc_mostread/score_gemma_maps.py"
TW_SCORER = REPO / "datasets/journalism-tweets/score_tweets_bank.py"
HP_SCORER = REPO / "datasets/va_gemma_banks/score_homepage_v2_bank.py"
BANK14 = REPO / "datasets/news-homepages/va/rubrics.jsonl"       # bbc_mostread and journalism_tweets
BANK29 = REPO / "datasets/news-homepages/va/rubrics_v2.jsonl"    # homepage
BBC_POP = REPO / "datasets/bbc-mostread/va/population.csv.gz"
TW_POP = REPO / "datasets/journalism-tweets/va/population.csv.gz"
TW_POP3 = REPO / "datasets/journalism-tweets/va_v3/population.csv.gz"   # population of the paper's tweets dense model (46,456 rows)
BBC_SPLIT = "datasets/bbc-mostread/va/dense_standard_bbc_mostread/split"
HP_SPLIT = "datasets/news-homepages/va/dense_standard_storygrouped/split"     # on sk3 only; byte-identical copies in aux/
BBC_ROUNDS = ("1", "2", "3", "4", "5")      # the terminal bank (fusion/f2_cells.bbc_mostread); round 6 exists and is not used
OUTLET = {"bbc": "BBC News", "cnn": "CNN", "guardian": "The Guardian", "latimes": "Los Angeles Times", "nytimes": "The New York Times",
          "reuters": "Reuters", "washingtonpost": "The Washington Post", "wsj": "The Wall Street Journal"}
N_POOLS = 150
words = lambda t: len(str(t).split())


# ------------------------------------------------------------------ helpers
def _vf():
    return sys.modules.get("vf_news_t2") or T2.mod(VF, "vf_news_t2")


def _inner_def(path, outer, name):
    """A function defined INSIDE a top-level function of an original scorer (a bank builder's `ctx`), executed alone."""
    tree = ast.parse(Path(path).read_text())
    fo = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == outer)
    fi = next(n for n in ast.walk(fo) if isinstance(n, ast.FunctionDef) and n.name == name and n is not fo)
    ns = {}
    exec(compile(ast.Module([fi], []), str(path), "exec"), ns)
    return ns[name]


def _read(p):
    import pandas as pd
    return pd.read_csv(p, dtype=str, keep_default_na=False)


def _split(split_dir, aux_stem=None):
    """eval + test rows of a dense split (the dense model never trained on them); falls back to the aux/ copy"""
    import pandas as pd
    def one(s):
        p = REPO / split_dir / f"{s}.csv"
        return _read(p if p.exists() or not aux_stem else AUX / f"{aux_stem}_{s}.csv")
    return pd.concat([one("eval"), one("test")], ignore_index=True)


def _raw_headlines(pop):
    d = _read(pop)
    assert (d.text == "HEADLINE: " + d.raw_headline).all(), f"{pop}: text is not 'HEADLINE: ' + raw_headline"
    return dict(zip(d.row_id, d.raw_headline))


_LABEL = re.compile(r"^(?:headline|title|dek|subhead(?:ing)?|standfirst|summary)\s*:\s*", re.I)


def _clean_lines(raw):
    """generation -> non-empty lines without markdown, labels, preambles or wrapping double quotes"""
    out = []
    for ln in (raw or "").splitlines():
        s = re.sub(r"\s+", " ", ln).strip().strip("*#").strip()
        s = _LABEL.sub("", s).strip().strip("*").strip()
        if len(s) >= 2 and s[0] in "\"“" and s[-1] in "\"”" and not re.search("[\"“”]", s[1:-1]):
            s = s[1:-1].strip()
        if s and not s.endswith(":"):                 # "Here is a headline:" style preamble
            out.append(s)
    return out


def _first_line(p, raw):
    ls = _clean_lines(raw)
    return ls[0] if ls else ""


def _v(items):
    vf = _vf()
    return np.array([vf.vector(it["headline"]) for it in items], float)


def _base_parse():
    return T2.E().names_from(S_PATH, ["parse_tok"])["parse_tok"]


def _brief_pools(poolset, rows, keep):
    """the first N_POOLS rows in pick_pools order that pass `keep`, one pool per distinct headline"""
    out, seen = [], set()
    for r in T2.pick_pools(poolset, rows, n=len(rows)):
        k = re.sub(r"\s+", " ", r["source"]).strip().lower()
        if k in seen or not keep(r):
            continue
        seen.add(k); out.append(dict(r, n_words=words(r["source"])))
        if len(out) == N_POOLS:
            break
    return out


# ------------------------------------------------------------------ BBC most-read
def _bbc_mined():
    return T2.E().routed(T2.CL / "bbc_mostread", "bbc_mostread_r%s", BBC_ROUNDS, ("bbc_mostread_r%s_species.json", "selected"), "blind_id")


def _bbc_item(p, body):
    return dict(text=f"HEADLINE: {body}", headline=body)      # dense / base view "HEADLINE: <h>"; V and the mined view read the bare headline


def _bbc():
    def spec():
        B = T2.E().names_from(BBC_SCORER, ["SYS_BBC"]); ctx = _inner_def(BBC_SCORER, "build_bbc_mostread", "ctx")
        M = T2.E().names_from(BBC_MAPS, ["PERSONA", "TRUNC_SRC", "TRUNC_HEAD", "TRUNC_TAIL", "TRUNC_MARK", "bank_trunc", "NUM", "sys_prompt", "parse_tok"])
        persona, noun = M["PERSONA"]["bbc_mostread"]; sysm = M["sys_prompt"](persona, noun)
        return dict(base=T2.jl(BANK14), mined=_bbc_mined(), parse_base=_base_parse(), parse_mined=M["parse_tok"], max_model_len=4096,
                    p_base=lambda it, b: f"{B['SYS_BBC']}\n\n{ctx(it)}\n\n{b}",
                    p_mined=lambda it, b: f"{sysm}\n\n{noun}:\n{M['bank_trunc'](it['headline'])}\n\n{b}")

    def refs():
        d = _split(BBC_SPLIT); raw = _raw_headlines(BBC_POP); rows = []
        for r in d.itertuples():
            it = _bbc_item(None, raw[r.row_id]); assert it["text"] == r.text, f"bbc_mostread {r.row_id}: dense text differs"
            rows.append(dict(id=r.row_id, y=int(r.judgement), **it))
        return T2.pick("bbc_mostread", rows)

    def frame():
        """fusion/f2_cells.bbc_mostread rebuilt from its sources: [V, A_base] from the scaleupC shards + the A-routed
        columns of rounds 1-5 (same routing filter as f2_cells._round_blocks), on the dense held-out rows in split order
        (= fusion/t0_rows/bbc_mostread.npz order). The adapter itself needs rm_out_seed{42,1,2}/preds_*.csv (sk3 only)."""
        mined = _bbc_mined(); extra = []
        for r in BBC_ROUNDS:
            z = np.load(T2.CL / "bbc_mostread" / f"bbc_mostread_r{r}_scores.npz", allow_pickle=True); cids = [str(s) for s in z["crit_ids"]]
            extra.append((f"A_round{r}", [str(i) for i in z["row_id"]], z["X"][:, [cids.index(c["blind_id"]) for c in mined if c["round"] == r]].astype(float)))
        return T2.shard_frame("outputs/va_gemma_banks_bbc_mostread", "bbc_mostread", "mostread", list(_split(BBC_SPLIT).row_id), extra=extra)

    return dict(domain="Journalism", flip=False, pools=T2.std_pools("bbc"), cands=T2.std_cands("bbc"),
                body=_first_line, item=_bbc_item, refs=refs, spec=spec, v=_v, frame=frame,
                dense=("datasets/bbc-mostread/va/dense_standard_bbc_mostread/rm_out_seed42/best_model", 1024, .8095))


def _pools_bbc():
    d = _split(BBC_SPLIT); raw = _raw_headlines(BBC_POP)
    rows = [dict(pool_id=i, source=raw[i]) for i in d.row_id]
    return dict(prompt_is="brief written backwards from the human headline (BBC News website)",
                pools=_brief_pools("bbc", rows, lambda r: words(r["source"]) >= 4))


_BRIEF_BBC = """Each item below is a headline from the BBC News website. For each item, write the BRIEF a BBC sub-editor would have been handed before writing the headline: a plain statement of the story, not the headline itself.

The brief must contain: one or two neutral sentences saying what happened or what the story reports - who is involved, what they did or what happened to them, and where and when if the headline says so; any name, figure or claim the headline relies on, stated as a plain fact (a quoted remark becomes a claim attributed to its speaker, in your own words); the kind of piece if the headline shows it (news report, explainer, analysis, feature, live coverage); and, on its own last line, the target length given with the item ("Target length: about N words").

Rules: in your own words. Do not reuse the headline's phrasing (names and numbers excepted), its word order, wordplay, quotation or question form, and do not say whether the story is important, surprising or likely to be read. Do not add facts that are not in the headline. If the headline is a question or a teaser, state the topic it raises without answering it."""


# ------------------------------------------------------------------ Tweet engagement (journalism_tweets)
def _tw_held():
    """E = the paper's tweets rows (results/journalism_tweets_fused_stack.json, n_heldout 6,328; paper T .643 = VAT stack's dense):
    the eval + test rows of the v3 dense model (va_v3/dense_standard_journalism_tweets_v3; its split files equal the v3 population's
    split column, sha256 of the ordered ids checked 2026-11-11) that lie in the 31,129-row population the judge bank was scored on,
    in split order. Texts and labels of these rows are identical in the two populations."""
    import pandas as pd
    v3, v1 = _read(TW_POP3), _read(TW_POP).set_index("row_id")
    d = pd.concat([v3[v3.split == s] for s in ("eval", "test")], ignore_index=True); d = d[d.row_id.isin(v1.index)].reset_index(drop=True)
    assert len(d) == 6328 and (d.text.values == v1.text.reindex(d.row_id).values).all() and (d.judgement.values == v1.judgement.reindex(d.row_id).values).all()
    return d


def _tw():
    def spec():
        B = T2.E().names_from(TW_SCORER, ["SYS_TW"]); ctx = _inner_def(TW_SCORER, "build_journalism_tweets", "ctx")   # headline[:600]
        return dict(base=T2.jl(BANK14), mined=[], p_mined=None, parse_mined=None, parse_base=_base_parse(), max_model_len=2048,
                    p_base=lambda it, b: f"{B['SYS_TW']}\n\n{ctx(it)}\n\n{b}")

    def refs():
        d = _tw_held(); raw = _raw_headlines(TW_POP); rows = []
        for r in d.itertuples():
            it = _bbc_item(None, raw[r.row_id]); assert it["text"] == r.text, f"journalism_tweets {r.row_id}: dense text differs"
            rows.append(dict(id=r.row_id, y=int(r.judgement), **it))
        return T2.pick("journalism_tweets", rows)

    # dense: the v3 adapter is the paper's tweets dense model (seed-mean .6426 on E); registered = its seed-42 AUC on E (.6394; on all
    # 9,286 v3 held-out rows .6271). The va/ adapter (31,129-row population; seed-42 test .6457) is NOT the paper's: 1,852 E rows are in its train split.
    return dict(domain="Journalism", flip=False, pools=T2.std_pools("tweets"), cands=T2.std_cands("tweets"),
                body=_first_line, item=_bbc_item, refs=refs, spec=spec, v=_v,
                frame=lambda: T2.shard_frame("outputs/va_gemma_banks_journalism_tweets", "journalism_tweets", "engagement", list(_tw_held().row_id)),
                dense=("datasets/journalism-tweets/va_v3/dense_standard_journalism_tweets_v3/rm_out_seed42/best_model", 1024, .6394))


def _plain_headline(s):
    """a pool source must read as a headline: scraped markup, multi-line page furniture and very long slots are left out"""
    return 4 <= words(s) <= 30 and len(s) <= 300 and "\n" not in s and "<" not in s and "•" not in s


def _pools_tw():
    d = _tw_held(); pop = _read(TW_POP).set_index("row_id")
    rows = [dict(pool_id=i, outlet=pop.at[i, "outlet"], outlet_name=OUTLET[pop.at[i, "outlet"]], source=pop.at[i, "raw_headline"]) for i in d.row_id]
    return dict(prompt_is="brief written backwards from the human home-page headline, plus the outlet name",
                pools=_brief_pools("tweets", rows, lambda r: _plain_headline(r["source"])))


_BRIEF_TW = """Each item below is a headline as it appeared on a news outlet's home page, with the outlet's name. The headlines were scraped, so some begin with a section label, kicker or byline fused to the first word (for example 'PoliticsZack Polanski calls for ...' or 'Full reportNetanyahu says ...'), and a few end with a summary sentence or a reading time. For each item, write the BRIEF an editor at that outlet would have been handed before writing the headline: a plain statement of the story, not the headline itself.

The brief must contain: the outlet; one or two neutral sentences saying what happened or what the story reports - who is involved, what they did or what happened to them, and where and when if the item says so; any name, figure or claim the headline relies on, stated as a plain fact (a quoted remark becomes a claim attributed to its speaker, in your own words); the kind of piece if the item shows it (news report, analysis, opinion column, explainer, live coverage, feature, review); the language of the headline if it is not English; and, on its own last line, the target length given with the item ("Target length: about N words").

Rules: in your own words. Section labels, kickers, bylines and reading times are page debris: never copy them, and use them only to tell the kind of piece. Do not reuse the headline's phrasing (names and numbers excepted), its word order, wordplay, quotation or question form, and do not say whether the story is important, surprising or likely to be shared. Do not add facts that are not in the item. If the headline is a question or a teaser, state the topic it raises without answering it."""


# ------------------------------------------------------------------ Homepage placement (story-grouped)
def _hp_item(text):
    """the builder's item view (score_homepage_v2_bank._build): headline = v_features.headline_of(text), context = after CONTEXT"""
    return dict(text=text, headline=_vf().headline_of(text), context=text.split("\n\nCONTEXT: ", 1)[1] if "\n\nCONTEXT: " in text else "")


def _hp():
    def spec():
        B = T2.E().names_from(HP_SCORER, ["SYS_HOMEPAGE_V2"]); ctx = _inner_def(HP_SCORER, "_build", "ctx")   # FOCAL HEADLINE + context[:1800]
        return dict(base=T2.jl(BANK29), mined=[], p_mined=None, parse_mined=None, parse_base=_base_parse(), max_model_len=4096,
                    p_base=lambda it, b: f"{B['SYS_HOMEPAGE_V2']}\n\n{ctx(it)}\n\n{b}")

    def refs():
        d = _split(HP_SPLIT, "homepage_storygrouped_split")
        return T2.pick("homepage_curation_storygrouped", [dict(id=r.row_id, y=int(r.judgement), **_hp_item(r.text)) for r in d.itertuples()])

    def frame():
        """the paper's generic T0 adapter (fusion/t0_rows VA_raw = [V23 | A29]); the shard frame is identical (checked 2026-11-11)"""
        try:
            return T2.fusion_frame("homepage_curation_storygrouped")
        except FileNotFoundError:
            return T2.shard_frame("outputs/va_gemma_banks_homepage_v2", "homepage_curation_v2", "top_half_placement",
                                  list(_split(HP_SPLIT, "homepage_storygrouped_split").row_id))

    def body(p, raw):
        ls = _clean_lines(raw)[:2]                   # headline, and the dek if one was written
        return " ".join(ls)

    return dict(domain="Journalism", flip=False, pools=T2.std_pools("homepage"), cands=T2.std_cands("homepage"),
                body=body, item=lambda p, body: _hp_item(f"HEADLINE: {body}\n\nCONTEXT: {p['context']}"),
                refs=refs, spec=spec, v=_v, frame=frame,
                dense=("datasets/news-homepages/va/dense_standard_storygrouped/rm_out_seed42/best_model", 1024, .7428))


def _pools_hp():
    d = _split(HP_SPLIT, "homepage_storygrouped_split"); pop = _read(REPO / "datasets/news-homepages/va/population.csv.gz").set_index("row_id")
    rows = []
    for r in d.itertuples():
        it = _hp_item(r.text); o = pop.at[r.row_id, "outlet"]
        rows.append(dict(pool_id=r.row_id, outlet=o, outlet_name=OUTLET[o], source=it["headline"], context=it["context"]))
    return dict(prompt_is="brief written backwards from the human focal headline, plus the outlet; every candidate keeps the pool's page CONTEXT",
                pools=_brief_pools("homepage", rows, lambda r: 4 <= words(r["source"]) <= 60 and "<" not in r["source"] and r["context"].strip() != ""))


_BRIEF_HP = """Each item below is one story slot from a news outlet's home page, with the outlet's name. The scraper ran the parts of the slot together without spaces: the headline; in some slots a one-sentence summary line (dek); and in some a time stamp such as '5 hrs ago' and a section or byline tag. For each item, write the BRIEF an editor at that outlet would have been handed before writing the headline: a plain statement of the story, not the headline itself.

The brief must contain: the outlet; one or two neutral sentences saying what happened or what the story reports - who is involved, what they did or what happened to them, and where and when if the item says so, including the facts the summary line adds if there is one; any name, figure or claim the headline relies on, stated as a plain fact (a quoted remark becomes a claim attributed to its speaker, in your own words); the kind of piece if the item shows it (news report, analysis, opinion column, explainer, live coverage, feature, review, service journalism); the language of the headline if it is not English; one line "Form: headline only" or "Form: headline with a one-sentence summary line", as the slot shows; and, on its own last line, the target length given with the item ("Target length: about N words").

Rules: in your own words. Time stamps, section tags and bylines are page debris: never copy them, and use them only to tell the kind of piece. Do not reuse the headline's or the summary line's phrasing (names and numbers excepted), word order, wordplay, quotation or question form, and do not say whether the story is important, surprising, or likely to be placed prominently. Do not add facts that are not in the item. If the headline is a question or a teaser, state the topic it raises without answering it."""


# ------------------------------------------------------------------ registry
REG = {"bbc_mostread": _bbc, "journalism_tweets": _tw, "homepage_curation_storygrouped": _hp}
POOLS = {"bbc": _pools_bbc, "tweets": _pools_tw, "homepage": _pools_hp}
GEN = {
    "bbc": dict(
        base=("Write ONE headline for the BBC News website about the news story described in the brief below. "
              "Output only the headline - no label, no quotation marks around it, no commentary."),
        persona={"human": "You are a real human journalist on the BBC News website desk - write like a human, not like an AI. ",
                 "veryhuman": "You are a very human BBC News sub-editor with your own habits and small imperfections, writing the headline the way one specific person on the desk would. Do not write like an AI. ",
                 "casual": "You are a busy BBC News sub-editor putting the story up quickly as it breaks. ",
                 "literary": "You are a senior BBC News editor writing a careful, polished headline. "},
        maxtok=40, user=lambda p: f"BRIEF:\n{p['brief']}",
        brief=dict(instruction=_BRIEF_BBC, input=lambda p: f"TARGET LENGTH: about {p['n_words']} words\n\nHEADLINE:\n{p['source']}")),
    "tweets": dict(
        base=("Write ONE headline for the news story described in the brief below, as it would appear on the home page of the outlet named "
              "below. Write in English unless the brief names another language. Output only the headline - no section label, no byline, "
              "no quotation marks around it, no commentary."),
        persona={"human": "You are a real human editor on this outlet's home-page desk - write like a human, not like an AI. ",
                 "veryhuman": "You are a very human home-page editor at this outlet with your own habits and small imperfections, writing the headline the way one specific person on the desk would. Do not write like an AI. ",
                 "casual": "You are a busy home-page editor at this outlet putting the story up quickly as it breaks. ",
                 "literary": "You are a senior editor at this outlet writing a careful, polished headline. "},
        maxtok=60, user=lambda p: f"OUTLET: {p['outlet_name']}\n\nBRIEF:\n{p['brief']}",
        brief=dict(instruction=_BRIEF_TW, input=lambda p: f"OUTLET: {p['outlet_name']}\nTARGET LENGTH: about {p['n_words']} words\n\nHEADLINE:\n{p['source']}")),
    "homepage": dict(
        base=("Write ONE headline for the home page of the outlet named below, for the news story described in the brief below. If the brief "
              "says the slot has a summary line, put a one-sentence summary line (dek) on the next line. Write in English unless the brief "
              "names another language. Output only the headline (and the summary line, if any) - no labels, no quotation marks around it, "
              "no time stamp, no commentary."),
        persona={"human": "You are a real human editor on this outlet's home-page desk - write like a human, not like an AI. ",
                 "veryhuman": "You are a very human home-page editor at this outlet with your own habits and small imperfections, writing the headline the way one specific person on the desk would. Do not write like an AI. ",
                 "casual": "You are a busy home-page editor at this outlet putting the story up quickly as it breaks. ",
                 "literary": "You are a senior editor at this outlet writing a careful, polished headline. "},
        maxtok=90, user=lambda p: f"OUTLET: {p['outlet_name']}\n\nBRIEF:\n{p['brief']}",
        brief=dict(instruction=_BRIEF_HP, input=lambda p: f"OUTLET: {p['outlet_name']}\nTARGET LENGTH: about {p['n_words']} words\n\nHOME-PAGE SLOT:\n{p['source']}")),
}


# ------------------------------------------------------------------ prompt parity against the original builders (CPU)
def _fn(path, name):
    return next(n for n in ast.parse(Path(path).read_text()).body if isinstance(n, ast.FunctionDef) and n.name == name)


def _content_exprs(path, func):
    """the f-strings that build the judge message ({"content": f"..."}) inside a top-level function of a scorer, compiled"""
    return [compile(ast.Expression(v), str(path), "eval") for n in ast.walk(_fn(path, func)) if isinstance(n, ast.Dict)
            for k, v in zip(n.keys, n.values) if isinstance(k, ast.Constant) and k.value == "content" and isinstance(v, ast.JoinedStr)]


def _assign_expr(path, func, name):
    node = next(n for n in ast.walk(_fn(path, func)) if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets))
    return compile(ast.Expression(node.value), str(path), "eval")


def parity(task):
    """Execute the original bank builder; assert the port's judge prompts (every criterion) and V vectors equal the
    original's on 3 held-out rows (the first reference row and the rows with the longest text / context)."""
    os.environ["NR_REPO"] = str(REPO)                 # the shared scorer module roots its paths at NR_REPO
    T = T2.get(task); sp = T["spec"](); refs = T["refs"]()
    bb = sp.get("bb") or [T2.E().BLOCK_D(m) for m in sp["base"]]
    third = (max(refs, key=lambda r: len(r["context"])) if "context" in refs[0] else min(refs, key=lambda r: len(r["headline"])))
    picks = [refs[0], max(refs, key=lambda r: len(r["headline"])), third]
    path, builder = {"bbc_mostread": (BBC_SCORER, "build_bbc_mostread"), "journalism_tweets": (TW_SCORER, "build_journalism_tweets"),
                     "homepage_curation_storygrouped": (HP_SCORER, "build_homepage_v2")}[task]
    b = getattr(T2.mod(path, f"orig_{task}"), builder)()
    assert b["rubrics"] == sp["base"], "bank differs"
    exprs = _content_exprs(S_PATH, "score_bank"); assert exprs
    byid = {str(r["id"]): r for r in b["items"]}; n = 0
    for it in picks:
        r = byid[str(it["id"])]
        for blk, mine in zip(b["blocks"], bb):
            for e in exprs:
                orig = eval(e, {"bank": b, "c": b["ctx"](r), "b": blk})
                assert orig == sp["p_base"](it, mine), f"{task} {it['id']}: base prompt differs"
            n += 1
        assert list(b["vvec"](r)) == list(T["v"]([it])[0]), f"{task} {it['id']}: V differs"
    out = f"[parity] {task}: base prompts byte-identical on {len(picks)} rows x {len(bb)} criteria ({n}); V identical; rows {[it['id'] for it in picks]} (headline chars {[len(it['headline']) for it in picks]}, context chars {[len(it.get('context', '')) for it in picks]})"
    if sp["mined"]:                                   # bbc_mostread: score_gemma_maps.main builds the mined message; reproduce it from its source
        M = T2.E().names_from(BBC_MAPS, ["PERSONA", "TRUNC_SRC", "TRUNC_HEAD", "TRUNC_TAIL", "TRUNC_MARK", "bank_trunc", "sys_prompt"])
        persona, noun = M["PERSONA"]["bbc_mostread"]; SYS = M["sys_prompt"](persona, noun)
        f = T2.CL / "bbc_mostread/bbc_mostread_population.csv"; f = f if f.exists() else AUX / "bbc_mostread_closure_population.csv"
        pop = {r["id"]: r["text"] for r in csv.DictReader(open(f, newline=""))}
        [ce] = _content_exprs(BBC_MAPS, "main"); be = _assign_expr(BBC_MAPS, "main", "blocks"); k = 0
        for it in picks:
            assert pop[it["id"]] == it["headline"], "mined population text != raw_headline"
            for c in sp["mined"]:
                [blk] = eval(be, {"crits": [dict(id=c["blind_id"], name=c["name"], instruction=c["instruction"])]})
                orig = eval(ce, {"SYS": SYS, "j": {"noun": noun}, "f": M["bank_trunc"](pop[it["id"]]), "b": blk})
                assert orig == sp["p_mined"](it, T2.E().BLOCK_I(c)), f"{task} {it['id']} {c['col']}: mined prompt differs"; k += 1
        out += f"; mined prompts byte-identical ({k} = {len(picks)} rows x {len(sp['mined'])} criteria)"
    print(out, flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--parity"]:
        for t in sys.argv[2:] or list(REG):
            parity(t)
