#!/usr/bin/env python3
"""Pool extension, second wave: the Fiction tasks (fills tasks2.REG / GEN / POOLS).

  cw_wigleaf_curation  Wigleaf Top 50 (editor's cut of longlisted flash fiction)    pool set "wigleaf"
  kindle_scout         Kindle Scout publisher accept (novel openings)                pool set "kindle"
  rr_community         RoyalRoad follower count above the (genre, year) median     pool set "rr_blurb"
                       (X = the author's blurb)

All three use the CW criteria bank (datasets/creative-writing/va_bank_v2/rubrics_initial.jsonl, 45 criteria;
criterion block with GUIDANCE), the CW surface features (va_bank_v2/v_features.py, 15), no mined rounds, and
the Gemma-4-31B judge. System prompts, truncation and parser are read out of the original scorers by name:
  Wigleaf  datasets/va_gemma_banks/score_cw_expert_banks.py   SYS_WIGLEAF, token_trunc (1,600 JUDGE TOKENS:
           960 head + marker + 640 tail, Gemma-4 tokenizer), _load_bank_blocks
  Kindle   datasets/va_gemma_banks/score_scaleupD_banks.py    _trunc (9,500 chars: 6,000 head + marker + 3,000 tail)
           + score_va_gemma_banks.SYS_CW (the creative-writing bank's system prompt)
  RR       datasets/va_gemma_banks/score_rr_unified_banks.py  SYS_RR_COMMUNITY, text[:6000]
None of the three populations stores a natural prompt, so each pool set writes a brief backwards from the
human text. Files copied from sk3 into aux/: wigleaf_population.csv.gz (+ manifest; same md5 as the sk3
population), kindle_scout_heldout_ids.csv (row ids of the dense model's eval + test split).
"""
from __future__ import annotations

import csv, os, sys
from pathlib import Path

import numpy as np

import tasks2 as T2

HERE = Path(__file__).resolve().parent; AUX = HERE / "aux"
REG, GEN, POOLS = {}, {}, {}
VA = T2.REPO / "datasets/va_gemma_banks"; CW = T2.REPO / "datasets/creative-writing"
BANK, VF = CW / "va_bank_v2/rubrics_initial.jsonl", CW / "va_bank_v2/v_features.py"
words = lambda t: len(str(t).split())


def _first(*paths):
    for p in paths:
        if Path(p).exists():
            return Path(p)
    raise FileNotFoundError(f"none of {[str(p) for p in paths]}")


def _vf(alias):
    return T2.mod(VF, alias)


def _bank():
    """(rubrics, criterion blocks) of the CW bank, built by the Wigleaf scorer's own _load_bank_blocks.
    The Kindle (S.build_creative) and RR (_cw_bank) scorers build the same CRITERION / DESCRIPTION / GUIDANCE
    blocks from the same file; equality is asserted against both original builders in the parity check."""
    return T2.E().names_from(VA / "score_cw_expert_banks.py", ["_load_bank_blocks"], extra={"BANK": BANK})["_load_bank_blocks"]()


def _parse():
    return T2.E().names_from(VA / "score_va_gemma_banks.py", ["parse_tok"])["parse_tok"]


_TOK = {}


def _gemma_tokenizer():
    """The judge's tokenizer (Gemma-4-31B), loaded lazily: GEMMA4_PATH, else the scorers' default snapshot (sk3),
    else score_bank_ext's default (sk2). None when no copy exists on this machine."""
    if "tok" not in _TOK:
        S = T2.E().names_from(VA / "score_va_gemma_banks.py", ["GEMMA4"], extra={"os": os})
        tok, src = None, None
        for c in (S["GEMMA4"], T2.E().GEMMA4):
            p = Path(c)
            if not p.exists():
                continue
            p = sorted((p / "snapshots").iterdir())[-1] if (p / "snapshots").exists() else p
            from transformers import AutoTokenizer
            tok, src = AutoTokenizer.from_pretrained(str(p)), str(p)
            break
        _TOK.update(tok=tok, src=src)
    return _TOK["tok"]


# ------------------------------------------------------------------ Wigleaf Top 50
WIG_SPLIT = "datasets/creative-writing/wigleaf/dense_standard/split"


def _wig_held():
    """held-out rows (dense eval + test) of the scorer's population, read as the scorer reads it (pd.read_csv, no dtype)"""
    import pandas as pd
    pop = pd.read_csv(_first(CW / "wigleaf/va/population.csv.gz", AUX / "wigleaf_population.csv.gz"))
    ids = set(T2.held_rows(WIG_SPLIT).row_id)
    return [r for r in pop.itertuples() if str(r.row_id) in ids]


def _wigleaf():
    CWX = VA / "score_cw_expert_banks.py"

    def spec():
        W = T2.E().names_from(CWX, ["SYS_WIGLEAF", "TRUNC_TOKENS_SOURCE", "TRUNC_TOKENS_HEAD", "TRUNC_TOKENS_TAIL", "TRUNC_MARKER", "token_trunc"])
        tok = _gemma_tokenizer()
        if tok is None:
            if "--build-only" not in sys.argv and not os.environ.get("T2_APPROX_TRUNC"):
                raise RuntimeError("cw_wigleaf_curation: the Gemma-4 tokenizer is not on this machine; the judge context is token-truncated "
                                   "(set GEMMA4_PATH). T2_APPROX_TRUNC=1 allows the approximate character cut.")
            print("[t2_fiction] WARNING: Gemma-4 tokenizer not found; Wigleaf judge contexts use an APPROXIMATE character cut "
                  "(4 chars per token). Never score with this.", file=sys.stderr)
        cache = {}

        def judged(text):
            if text not in cache:
                if tok is not None:
                    cache[text] = W["token_trunc"](text, tok)[0]
                else:
                    t = (text or "").strip(); n = 4 * W["TRUNC_TOKENS_SOURCE"]
                    cache[text] = t if len(t) <= n else t[:4 * W["TRUNC_TOKENS_HEAD"]] + W["TRUNC_MARKER"] + t[-4 * W["TRUNC_TOKENS_TAIL"]:]
            return cache[text]
        rubrics, blocks = _bank()
        return dict(base=rubrics, bb=blocks, mined=[], p_mined=None, parse_mined=None, parse_base=_parse(), max_model_len=4096,
                    p_base=lambda it, b: f"{W['SYS_WIGLEAF']}\n\nSHORT PROSE PIECE:\n{judged(it['text'])}\n\n{b}")

    def refs():
        return T2.pick("cw_wigleaf_curation", [dict(id=str(r.row_id), y=int(r.judgement), text=str(r.text)) for r in _wig_held()])

    def v(items):                                    # the scorer's vvec: feature_vector of the FULL text
        vf = _vf("vf_t2_wigleaf")
        return np.array([vf.feature_vector(it["text"]) for it in items], float)

    return dict(domain="Fiction", flip=False, pools=T2.std_pools("wigleaf"), cands=T2.std_cands("wigleaf"),
                body=lambda p, raw: raw.strip() if raw and raw.strip() else "",
                item=lambda p, body: dict(text=body), refs=refs, spec=spec, v=v,
                frame=lambda: T2.shard_frame("outputs/va_gemma_banks_cw_expert", "cw_wigleaf_curation", "judgement", list(T2.held_rows(WIG_SPLIT).row_id)),
                dense=("datasets/creative-writing/wigleaf/dense_standard/rm_out_seed42/best_model", 1024, .6162))


def _pools_wigleaf():
    rows = [dict(pool_id=str(r.row_id), source=str(r.text).strip(), n_words=words(r.text)) for r in _wig_held() if 800 <= len(str(r.text)) <= 9000]
    return dict(prompt_is="brief written backwards from the human story (800-9,000 characters)", pools=T2.pick_pools("wigleaf", rows))


REG["cw_wigleaf_curation"] = _wigleaf
POOLS["wigleaf"] = _pools_wigleaf
GEN["wigleaf"] = dict(
    base=("Write ONE piece of flash fiction for a literary magazine, telling the story described in the brief below. Keep to the events "
          "in the brief and to its target length. Output only the story - no title, no preamble, no commentary."),
    persona={"human": "You are a real human fiction writer - write like a human, not like an AI. ",
             "veryhuman": "You are a very human writer of flash fiction: idiosyncratic voice, small imperfections, the kind of piece only one specific person would write. Do not write like an AI. ",
             "casual": "You are a writer dashing off a quick piece for an online magazine's open submission window. ",
             "literary": "You are an accomplished literary writer crafting a careful, polished piece of flash fiction. "},
    maxtok=1500,
    user=lambda p: f"BRIEF:\n{p['brief']}",
    brief=dict(
        instruction=(
            "Each item below is a short prose piece (flash fiction or a very short story) published in a small online literary magazine. "
            "The text was taken from the magazine's web page, so it may also contain the title, the author's name, an author bio, or site "
            "navigation and footer text, which you should ignore. For each item, write the BRIEF the author would have had in hand before "
            "writing the piece: notes on the story, not the story itself.\n\n"
            "The brief must contain: the premise or situation; the characters and how they relate to each other (with names only where the "
            "piece uses them); the setting, as far as the piece shows it; what happens, as plain events in the order they occur; how the "
            "piece ends; the point of view, tense or form only where it is a fact of the piece (for example second person, present tense, a "
            "list, numbered sections, a single paragraph, a letter); and the target length given with the item.\n\n"
            "Rules: neutral note form (short bullet lines), in your own words. Do not copy phrases or sentences from the piece, and do not "
            "give its title. Do not reproduce its opening, its images or metaphors, its dialogue, or its tone, and do not describe its style "
            "or quality. Do not add events that are not in the piece. The brief should be much shorter than the piece."),
        input=lambda p: f"TARGET LENGTH: about {p['n_words']} words\n\nSHORT PROSE PIECE:\n{p['source']}"))


# ------------------------------------------------------------------ Kindle Scout publisher accept
KS_DENSE = "datasets/creative-writing/kindle_scout_cell/dense_standard_kindle_scout"
KS_MARK = "\n\nExcerpt:\n"                            # every population text is "Title: ...\nGenres: ...\n\nExcerpt:\n<excerpt>"


def _ks_pop():
    # the scorer reads kindle_scout_cell/ (sk3); the laptop copy sits in kindle_scout/ (same md5, 5ef6a3ea...)
    return T2.jl(_first(CW / "kindle_scout_cell/ks_verdict_population.jsonl.gz", CW / "kindle_scout/ks_verdict_population.jsonl.gz"))


def _ks_held_ids():
    """row ids of the dense model's eval + test split (53 + 60): the split directory where it exists (sk3), else the aux copy"""
    aux = AUX / "kindle_scout_heldout_ids.csv"
    ids_aux = [r["row_id"] for r in csv.DictReader(open(aux))] if aux.exists() else None
    if (T2.REPO / KS_DENSE / "split/eval.csv").exists():
        ids = list(T2.held_rows(KS_DENSE + "/split").row_id)
        assert ids_aux is None or set(ids_aux) == set(ids), "aux/kindle_scout_heldout_ids.csv differs from the dense split"
        return ids
    assert ids_aux is not None, f"no dense split under {KS_DENSE} and no {aux}"
    return ids_aux


def _kindle():
    def spec():
        D = T2.E().names_from(VA / "score_scaleupD_banks.py", ["TRUNC_MARK", "_trunc"])
        S = T2.E().names_from(VA / "score_va_gemma_banks.py", ["SYS_CW"])
        rubrics, blocks = _bank()
        return dict(base=rubrics, bb=blocks, mined=[], p_mined=None, parse_mined=None, parse_base=_parse(), max_model_len=8192,
                    p_base=lambda it, b: f"{S['SYS_CW']}\n\nNOVEL EXCERPT (opening pages submitted to a publisher):\n{D['_trunc'](it['text'])}\n\n{b}")

    def refs():                                      # only the 113 held-out rows (the dense model trained on the other 613)
        held = set(_ks_held_ids())
        return T2.pick("kindle_scout", [dict(id=r["row_id"], y=int(r["judgement"]), text=str(r["text"])) for r in _ks_pop() if r["row_id"] in held])

    def v(items):                                    # the scorer stores the TRUNCATED text as the item text, and vvec reads it
        vf = _vf("vf_t2_kindle"); tr = T2.E().names_from(VA / "score_scaleupD_banks.py", ["TRUNC_MARK", "_trunc"])["_trunc"]
        return np.array([vf.feature_vector(tr(it["text"])) for it in items], float)

    def frame():                                     # ALL 726 rows: 113 held-out rows are too few to fit the head; it is cross-fitted
        return T2.shard_frame("outputs/va_gemma_banks_scaleupC", "kindle_scout", "publisher_accept", [r["row_id"] for r in _ks_pop()])

    return dict(domain="Fiction", flip=False, pools=T2.std_pools("kindle"), cands=T2.std_cands("kindle"),
                body=lambda p, raw: raw.strip() if raw and raw.strip() else "",
                item=lambda p, body: dict(text=p["header"] + body), refs=refs, spec=spec, v=v, frame=frame,
                # registered .7085 = the 3-seed MEAN dense AUC on the 113 held-out rows (results/kindle_scout_fused_stack.json,
                # dense_T_same_rows); seed 42 alone: eval .6473 (53), test .5504 (60), eval + test .6017 (113)
                # three seeds, mean probability: the seeds differ widely on 113 rows (seed 42 alone .60); .7085 is the three-seed value
                dense=([KS_DENSE + f"/rm_out_seed{s}/best_model" for s in (42, 1, 2)], 1024, .7085))


def _pools_kindle():
    held, rows = set(_ks_held_ids()), []
    for r in _ks_pop():
        if r["row_id"] not in held:
            continue
        hd, ex = str(r["text"]).split(KS_MARK, 1); l1, l2 = hd.split("\n")
        rows.append(dict(pool_id=r["row_id"], title=l1.removeprefix("Title: ").strip(), genres=l2.removeprefix("Genres: ").strip(),
                         header=hd + KS_MARK, source=ex[:6000], n_words=1500, source_words=words(ex)))
    return dict(prompt_is="title + genres + a brief written backwards from the first 6,000 characters of the human excerpt; "
                          "candidate = the row's own Title/Genres header + a generated opening of about 1,500 words", pools=T2.pick_pools("kindle", rows))


REG["kindle_scout"] = _kindle
POOLS["kindle"] = _pools_kindle
GEN["kindle"] = dict(
    base=("Write the opening pages of the novel described by the title, genres and brief below, as its author would submit them to a "
          "publisher. Keep to the events in the brief and stop at about its target length; the novel goes on after these pages. Output "
          "only the opening pages - no title, no preamble, no commentary."),
    persona={"human": "You are a real human novelist - write like a human, not like an AI. ",
             "veryhuman": "You are a very human novelist with an idiosyncratic voice and small imperfections, writing the way one specific author would. Do not write like an AI. ",
             "casual": "You are a first-time author writing the opening of your novel quickly to make the submission deadline. ",
             "literary": "You are an experienced, published novelist writing careful, polished opening pages. "},
    maxtok=2200,
    user=lambda p: f"TITLE: {p['title']}\nGENRES: {p['genres']}\n\nBRIEF:\n{p['brief']}",
    brief=dict(
        instruction=(
            "Each item below is the opening of a novel that its author submitted to a publisher (Kindle Scout), with the novel's title and "
            "genres; the text stops after its first 6,000 characters. For each item, write the BRIEF the author would have had in hand before "
            "writing these opening pages: notes on the opening, not the text itself.\n\n"
            "The brief must contain: the premise, as far as the opening shows it; the characters who appear, with names, roles and "
            "relationships; the setting (place, period, world); the events of the opening, as plain events in the order they occur; the "
            "narration (first or third person, past or present tense, one or several viewpoints) and any prologue, chapter or section "
            "headings the opening uses; and the target length given with the item.\n\n"
            "Rules: neutral note form (short bullet lines), in your own words. Ignore any front matter (copyright notice, dedication, table "
            "of contents). Do not copy phrases or sentences from the text. Do not reproduce its first line, its images, its dialogue, or its "
            "tone, and do not describe its style or quality. Do not add events that are not in the text, and do not guess how the novel "
            "continues. The brief should be much shorter than the text."),
        input=lambda p: (f"TITLE: {p['title']}\nGENRES: {p['genres']}\nTARGET LENGTH: about {p['n_words']:,} words (the opening pages only)\n\n"
                         f"OPENING OF THE NOVEL (first 6,000 characters):\n{p['source']}")))


# ------------------------------------------------------------------ RoyalRoad follower count (author blurb)
RR_SPLIT = "datasets/creative-writing/royalroad_community_cell/dense_standard_rr_community/split"


def _rr_held():
    ids = set(T2.held_rows(RR_SPLIT).row_id)
    return [r for r in T2.jl(CW / "royalroad_community_cell/rr_community_population.jsonl.gz") if r["row_id"] in ids]


def _rr_body(p, raw):
    t = (raw or "").strip()
    if len(t) > 1 and t[0] == t[-1] == '"' and t.count('"') == 2:     # a blurb the generator wrapped in quotes
        t = t[1:-1].strip()
    return t


def _rr():
    def spec():
        R = T2.E().names_from(VA / "score_rr_unified_banks.py", ["SYS_RR_COMMUNITY"])
        rubrics, blocks = _bank()
        return dict(base=rubrics, bb=blocks, mined=[], p_mined=None, parse_mined=None, parse_base=_parse(), max_model_len=8192,
                    p_base=lambda it, b: f"{R['SYS_RR_COMMUNITY']}\n\n" + 'FICTION DESCRIPTION (author blurb for a serialised web novel):\n"'
                    + it["text"][:6000] + '"' + f"\n\n{b}")

    def refs():
        return T2.pick("rr_community", [dict(id=r["row_id"], y=int(r["judgement"]), text=str(r["text"])) for r in _rr_held()])

    def v(items):                                    # the scorer stores text[:6000] and vvec reads it
        vf = _vf("vf_t2_rr")
        return np.array([vf.feature_vector(it["text"][:6000]) for it in items], float)

    return dict(domain="Fiction", flip=False, pools=T2.std_pools("rr_blurb"), cands=T2.std_cands("rr_blurb"),
                body=_rr_body, item=lambda p, body: dict(text=body), refs=refs, spec=spec, v=v,
                frame=lambda: T2.shard_frame("outputs/va_gemma_banks_scaleupC", "rr_community", "followers_above_stratum_median", list(T2.held_rows(RR_SPLIT).row_id)),
                dense=("datasets/creative-writing/royalroad_community_cell/dense_standard_rr_community/rm_out_seed42/best_model", 1024, .692))      # seed 42 on eval + test (preds on sk3)


def _pools_rr():
    rows = [dict(pool_id=r["row_id"], title=str(r["title"]).strip(), genre=str(r["genre"]).replace("_", " "), source=str(r["text"]).strip(),
                 n_words=words(r["text"])) for r in _rr_held() if len(str(r["text"])) >= 200]
    return dict(prompt_is="title + main genre + a brief written backwards from the human blurb", pools=T2.pick_pools("rr_blurb", rows))


REG["rr_community"] = _rr
POOLS["rr_blurb"] = _pools_rr
GEN["rr_blurb"] = dict(
    base=("Write ONE description (blurb) for the RoyalRoad page of the serialised web novel described below, as its author would post it. "
          "Use the content in the brief and do not invent new plot points. Output only the blurb - no title, no preamble, no commentary."),
    persona={"human": "You are the real author of this web serial - write like a human, not like an AI. ",
             "veryhuman": "You are the author, a very human web-fiction writer with an idiosyncratic voice and small imperfections. Do not write like an AI. ",
             "casual": "You are the author, dashing off the description quickly so you can post your first chapter. ",
             "literary": "You are an experienced author writing a careful, polished description that will make readers click. "},
    maxtok=500,
    user=lambda p: f"TITLE: {p['title']}\nGENRE: {p['genre']}\n\nBRIEF:\n{p['brief']}",
    brief=dict(
        instruction=(
            "Each item below is the description (blurb) an author posted on the RoyalRoad page of their serialised web novel, with the "
            "fiction's title and main genre. For each item, write the BRIEF the author would have had in hand before writing the blurb: "
            "notes on the fiction, not the blurb itself.\n\n"
            "The brief must contain: the premise; the protagonist and any other characters the blurb names; the setting or world; the genre "
            "elements the blurb relies on (for example a game system, reincarnation, a summoning, progression, a dungeon, cultivation, "
            "romance); any further lines the blurb states, such as content warnings, release schedule, chapter length, completion status, "
            "cover-art credit, statements about AI use, or links to other sites; and the target length given with the item.\n\n"
            "Rules: neutral note form (short bullet lines), in your own words. Do not copy phrases or sentences from the blurb, including any "
            "tagline. Do not reproduce its opening, its ordering of points, or its tone, and do not describe its style or quality. Do not add "
            "content that is not in the blurb. The brief should be shorter than the blurb where possible."),
        input=lambda p: f"TITLE: {p['title']}\nGENRE: {p['genre']}\nTARGET LENGTH: about {p['n_words']} words\n\nBLURB:\n{p['source']}"))
