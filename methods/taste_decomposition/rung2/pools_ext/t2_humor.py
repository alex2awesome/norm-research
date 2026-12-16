#!/usr/bin/env python3
"""Pool extension, second wave: the two pooled comment-removal tasks and the Style Invitational.

  chandra_humor_v2   Macro-norm removals (5 humor subs)       label 1 = REMOVED -> flip
  chandra_cw_v2      Macro-norm removals (4 long-form subs)   label 1 = REMOVED -> flip
  si_v2              Style Invitational tiers                 label 1 = winner or runner-up

Prompts, truncation and parsers are read from the original scorers
(datasets/va_gemma_banks/score_scaleupD_banks.py build_chandra, datasets/humor/style_invitational/score_si_v2_bank.py).

Removal tasks, pool sources: the pools are built from held-out comments that the moderators KEPT, so that no
generator is asked to reproduce a removed comment (abuse, spam, off-topic). The label is used for this
selection only; it is not written into the pools and plays no part in the readout, which compares
generated candidates with each other.
"""
import json
import re

import numpy as np

import tasks2 as T2

REPO = T2.REPO
VAG = REPO / "datasets/va_gemma_banks"


# ------------------------------------------------------------------ pooled comment removals
def _chandra_norm():
    B = T2.E().names_from(REPO / "datasets/humor/reddit_jokes/build_removal_v2_normalized.py", ["INVIS", "MD", "norm"],
                          extra={"html": __import__("html"), "unicodedata": __import__("unicodedata")})["norm"]
    return lambda t: B(re.sub(r"%0[aAdD]", " ", str(t)))        # datasets/prior_norms_cells/build_chandra_cells_v2.py norm()


def _chandra(cell, domain, poolset, reg):
    def build():
        import pandas as pd
        SPLIT = f"datasets/prior_norms_cells/dense_standard_{cell}/split"; humor = cell.startswith("chandra_humor"); norm = _chandra_norm()

        def spec():
            S = T2.E().names_from(VAG / "score_va_gemma_banks.py", ["parse_tok", "SYS_CW"])
            C = T2.E().names_from(VAG / "score_scaleupC_banks.py", ["SYS_JOKES"])
            sysp = C["SYS_JOKES"] if humor else S["SYS_CW"]
            base = T2.jl(REPO / ("datasets/humor/reddit_jokes/va/rubrics.jsonl" if humor else "datasets/creative-writing/va_bank_v2/rubrics_initial.jsonl"))
            return dict(base=base, mined=[], p_mined=None, parse_mined=None, parse_base=S["parse_tok"], max_model_len=4096,
                        p_base=lambda it, b: f"{sysp}\n\n" + 'REDDIT COMMENT:\n"' + it["text"][:4000] + '"' + f"\n\n{b}")

        def refs():
            d = T2.held_rows(SPLIT)
            return T2.pick(cell, [dict(id=r.row_id, y=int(r.judgement), text=r.text) for r in d.itertuples()])

        def v(items):
            if humor:
                vf = T2.mod(REPO / "datasets/humor/reddit_jokes/va/v_features.py", f"vf_{cell}"); f = vf.vector
            else:
                vf = T2.mod(REPO / "datasets/creative-writing/va_bank_v2/v_features.py", f"vf_{cell}"); f = vf.feature_vector
            return np.array([f(it["text"][:4000]) for it in items], float)

        return dict(domain=domain, flip=True, pools=T2.std_pools(poolset), cands=T2.std_cands(poolset),
                    body=lambda p, raw: norm(raw.strip().strip('"').strip()) if raw and raw.strip() else "",
                    item=lambda p, body: dict(text=body), refs=refs, spec=spec, v=v,
                    frame=lambda: T2.shard_frame("outputs/va_gemma_banks_scaleupC", cell, "removed", list(T2.held_rows(SPLIT).row_id)),
                    dense=(f"datasets/prior_norms_cells/dense_standard_{cell}/rm_out_seed42/best_model", 1024, reg))
    return build


def _chandra_pools(cell, poolset):
    def build():
        d = T2.held_rows(f"datasets/prior_norms_cells/dense_standard_{cell}/split")
        rows = [dict(pool_id=r.row_id, subreddit=r.group, source=r.text, n_words=len(r.text.split()))
                for r in d.itertuples() if int(r.judgement) == 0 and 80 <= len(r.text) <= 1200]
        return dict(prompt_is="brief written backwards from a held-out comment that the moderators kept, plus its subreddit", pools=T2.pick_pools(poolset, rows))
    return build


_BRIEF_COMMENT = """Each item below is one comment posted in a Reddit discussion, with the subreddit it was posted in. For each item, write the BRIEF a person would have in mind before writing that comment: notes on what the comment says, not the comment itself.

The brief must contain: what the comment appears to be responding to, as far as the comment itself shows; the point, claim, joke or reaction it delivers; every concrete fact, example, name or recommendation it gives; its stance (agreeing, disagreeing, advising, joking, asking); and the target length given with the item.

Rules: neutral note form (two to four short bullet lines), in your own words. Do not copy phrases or sentences from the comment, do not reproduce its wording of a joke, and do not describe its style or quality. Do not add content that is not in the comment."""


def _gen_comment(poolset):
    return dict(
        base=("Write ONE comment for a discussion thread in the subreddit named below, making the point described by the brief. Use the content "
              "of the brief and do not invent new facts. Keep to about the target length. Output only the comment - no preamble, no commentary."),
        persona={"human": "You are a real human redditor - write like a human, not like an AI. ",
                 "veryhuman": "You are a very human redditor with an idiosyncratic voice, small imperfections and personal texture, writing the way one specific person would. Do not write like an AI. ",
                 "casual": "You are a redditor dashing off a quick comment on your phone. ",
                 "literary": "You are a thoughtful, articulate redditor writing a careful, well-put comment. "},
        maxtok=320, user=lambda p: f"SUBREDDIT: r/{p['subreddit']}\nTARGET LENGTH: about {p['n_words']} words\n\nBRIEF:\n{p['brief']}",
        brief=dict(instruction=_BRIEF_COMMENT, input=lambda p: f"SUBREDDIT: r/{p['subreddit']}\nTARGET LENGTH: about {p['n_words']} words\n\nCOMMENT:\n{p['source']}"))


# ------------------------------------------------------------------ Style Invitational tiers
def _si():
    import pandas as pd
    SI = REPO / "datasets/humor/style_invitational"
    render = lambda prompt, entry: f"CONTEST PROMPT: {prompt}\n\n" + 'ENTRY: "' + entry + '"'      # population.text, verified equal on every row

    def pop():
        d = pd.read_csv(SI / "va_v2/population.csv.gz", keep_default_na=False); d = d[d.is_fragment.astype(str) == "False"].copy(); d["row_id"] = d.row_id.astype(str)
        return d

    def spec():
        S = T2.E().names_from(VAG / "score_va_gemma_banks.py", ["parse_tok"])
        B = T2.E().names_from(SI / "score_si_v2_bank.py", ["SYS_SI2"])
        return dict(base=T2.jl(SI / "va_v2/rubrics.jsonl"), mined=[], p_mined=None, parse_mined=None, parse_base=S["parse_tok"], max_model_len=4096,
                    p_base=lambda it, b: f"{B['SYS_SI2']}\n\n{it['text']}\n\n{b}")

    def refs():
        d = pop(); d = d[d.split.isin(["eval", "test"])]
        return T2.pick("si_v2", [dict(id=r.row_id, y=int(r.y_top_tier), text=r.text, entry_text=str(r.entry_text), contest_prompt=str(r.contest_prompt)) for r in d.itertuples()])

    def v(items):
        vf = T2.mod(SI / "va/v_features.py", "vf_si2_ext")
        return np.array([vf.vector(it["entry_text"], it["contest_prompt"]) for it in items], float)

    def frame():
        d = pop(); held = list(d[d.split.isin(["eval", "test"])].row_id)
        gate = json.load(open(T2.TD / "results/si_v2_ledger.json"))["collapse_gate"]["dropped"]      # the head of record drops these columns
        return T2.shard_frame("outputs/va_gemma_banks_si_v2", "si_v2", "top_tier", held, drop_a=tuple(g["criterion"] for g in gate))

    def body(p, raw):
        t = re.sub(r"\s+", " ", raw or "").strip()
        t = re.sub(r"^(ENTRY|Entry)\s*:\s*", "", t).strip().strip('"').strip()
        return t

    return dict(domain="Humor", flip=False, pools=T2.std_pools("si"), cands=T2.std_cands("si"), body=body,
                item=lambda p, b: dict(text=render(p["prompt"], b), entry_text=b, contest_prompt=p["prompt"]),
                refs=refs, spec=spec, v=v, frame=frame, unit=lambda pid: pid.split("__s")[0],
                dense=("datasets/humor/style_invitational/va_v2/dense_standard_si_clean/rm_out_seed42/best_model", 1024, .6401))


def _si_pools():
    import pandas as pd
    d = pd.read_csv(REPO / "datasets/humor/style_invitational/va_v2/population.csv.gz", keep_default_na=False)
    d = d[(d.is_fragment.astype(str) == "False") & d.split.isin(["eval", "test"])]
    pools = []
    for wk, sub in sorted(d.groupby("week_id"), key=lambda kv: int(kv[0])):
        for k in range(2):                           # two independent samples per condition and contest week
            pools.append(dict(pool_id=f"w{int(wk)}__s{k:02d}", week=int(wk), sample=k, prompt=str(sub.contest_prompt.iloc[0])))
    return dict(prompt_is="the week's contest prompt (natural); 2 independent samples per condition and held-out week", pools=pools)


REG = {
    "chandra_humor_v2": _chandra("chandra_humor_v2", "Humor", "chandra_humor", .8068),
    "chandra_cw_v2": _chandra("chandra_cw_v2", "Fiction", "chandra_cw", .8837),
    "si_v2": _si,
}
GEN = {
    "chandra_humor": _gen_comment("chandra_humor"),
    "chandra_cw": _gen_comment("chandra_cw"),
    "si": dict(
        base=("Write ONE entry for The Washington Post's Style Invitational, a weekly humor contest, responding to this week's contest prompt "
              "below. Like the published entries, it should be short: usually one or two sentences. Output only the entry - no name, no preamble, no commentary."),
        persona={"human": "You are a real human reader who enters the Style Invitational - write like a human, not like an AI. ",
                 "veryhuman": "You are a very human contest regular: idiosyncratic voice, small imperfections, the kind of entry only a specific person would send in. Do not write like an AI. ",
                 "casual": "You are a reader dashing off a quick entry before the deadline. ",
                 "literary": "You are a practiced humor writer crafting a tight, polished entry. "},
        maxtok=140, user=lambda p: f"CONTEST PROMPT: {p['prompt']}", brief=None),
}
POOLS = {"chandra_humor": _chandra_pools("chandra_humor_v2", "chandra_humor"), "chandra_cw": _chandra_pools("chandra_cw_v2", "chandra_cw"), "si": _si_pools}
