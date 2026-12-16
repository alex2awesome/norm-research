"""Additional residual-battery cells. Import frozen scorers; never edit their prompts.

One cell per process: legacy closure modules import bare names such as ``cells``.
Pilot processes and their launch scripts are intentionally independent of this module.
"""
from __future__ import annotations

import csv
import functools
import gzip
import json
import os
from pathlib import Path

import numpy as np

import rescoring_battery as R

ROOT, TD, CLOSURE, FUSION = R.REPO, R.TD, R.CLOSURE, R.FUSION
VB = ROOT / "datasets/va_gemma_banks"
PILOT_BUILDERS = dict(R.BUILDERS)
os.environ.setdefault("NR_REPO", str(ROOT))

STANDARD = {
    "hashtagwars_verdict": ("datasets/va_gemma_banks/score_va_gemma_banks.py", "build_hashtagwars"),
    "mathse_accepted_verdict": ("datasets/va_gemma_banks/score_scaleupC_banks.py", "build_mathse_multiy"),
    "mathse_vote_score": ("datasets/va_gemma_banks/score_scaleupC_banks.py", "build_mathse_multiy"),
    "aops_curation": ("datasets/va_gemma_banks/score_scaleupC_banks.py", "build_aops_curation"),
    "bbc_mostread": ("datasets/bbc-mostread/score_mostread_bank.py", "build_bbc_mostread"),
    "homepage_curation_storygrouped": ("datasets/va_gemma_banks/score_homepage_v2_bank.py", "build_homepage_v2"),
    "mathse_bounty": ("datasets/stackoverflow-votes/score_bounty_banks.py", "build_mathse_bounty"),
    "so_bounty": ("datasets/stackoverflow-votes/score_bounty_banks.py", "build_so_bounty"),
    "so_accepted": ("datasets/stackoverflow-votes/score_so_votes_bank.py", "build_so_votes"),
    "so_votes": ("datasets/stackoverflow-votes/score_so_votes_bank.py", "build_so_votes"),
    "kindle_scout": ("datasets/va_gemma_banks/score_scaleupD_banks.py", "build_kindle_scout"),
    "jokes_removal_v2": ("datasets/va_gemma_banks/score_scaleupD_banks.py", "jokes_removal_v2"),
    "rr_community": ("datasets/va_gemma_banks/score_rr_unified_banks.py", "build_rr_community"),
    "si_v2": ("datasets/humor/style_invitational/score_si_v2_bank.py", "build_si_v2"),
    "journalism_tweets": ("datasets/journalism-tweets/score_tweets_bank.py", "build_journalism_tweets"),
    "chandra_cw_v2": ("datasets/va_gemma_banks/score_scaleupD_banks.py", "chandra_cw_v2"),
    "chandra_humor_v2": ("datasets/va_gemma_banks/score_scaleupD_banks.py", "chandra_humor_v2"),
}
ROUNDS = {
    "press_verdict": ("press_verdict", "press_verdict", 2),
    "peer_curation": ("peer_curation_ext", "peer_curation", 5),
    "hashtagwars_verdict": ("maps_hw_si", "hashtagwars_verdict", 4),
    "mathse_accepted_verdict": ("mathse_accepted", "mathse_accepted", 2),
    "mathse_vote_score": ("mathse_vote", "mathse_vote", 3),
    "nc_outcome": ("maps_batch1", "nc_outcome", 2),
    "nc_agree": ("maps_batch1", "nc_agree", 2),
    "bbc_mostread": ("bbc_mostread", "bbc_mostread", 5),
}
TIER1 = tuple(R.BUILDERS) + (
    "peer_curation", "press_verdict", "hashtagwars_verdict", "mathse_accepted_verdict",
    "mathse_vote_score", "nc_responded", "nc_outcome", "nc_agree", "aops_curation",
    "code_v3", "bbc_mostread", "homepage_curation_storygrouped",
)


def read_population(path, key="id"):
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    result = {str(r[key]): r for r in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate population ids: {path}")
    return result


def t0_docs(cell):
    z = np.load(FUSION / "t0_rows" / f"{cell}.npz", allow_pickle=True)
    uid_to_id = dict(zip(z["uids"].astype(str), z["ids"].astype(str)))
    docs = {}
    with gzip.open(FUSION / "t0_rows" / f"{cell}.texts.jsonl.gz", "rt") as fh:
        for line in fh:
            r = json.loads(line)
            rid = str(r["id"]) if "id" in r else uid_to_id[str(r["uid"])]
            docs[rid] = r["text"]
    return docs


def code_block(ids, docs):
    path = CLOSURE / "code_v3/abank_rescore/score_code_abank_v3.py"
    M = R._mod(path, "scale_code_base", [path.parent])
    M.OUTDIR = path.parent
    criteria = M.load_criteria("portable")
    cache = ROOT / "outputs/residual_battery/scaling/inputs/code_v3.judge_texts.jsonl.gz"
    if cache.exists():
        with gzip.open(cache, "rt") as fh:
            views = {r["id"]: r["text"] for r in map(json.loads, fh)}
    else:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(R.GEMMA4, local_files_only=True)
        # Frozen scorer used exactly 11,600 Gemma tokens, decoded only when truncated.
        views = {}
        for rid in ids:
            text = docs[rid]; tokens = tok.encode(text, add_special_tokens=False)
            views[rid] = tok.decode(tokens[:11600]) if len(tokens) > 11600 else text
        cache.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(cache, "wt") as fh:
            for rid in ids:
                fh.write(json.dumps(dict(id=rid, text=views[rid])) + "\n")
    crits = []
    for c, text in zip(criteria, M.blocks_for(criteria)):
        criterion = R._crit(c["aspect_id"], c["name"], c["description"], "DESCRIPTION")
        criterion["text"] = text; crits.append(criterion)
    return dict(tag="base", scale="4tok", sys=M.SYS, parse=M.parse_tok,
                crits=crits, ctx=lambda r: M.ctx(r["text"]), source=str(path.relative_to(ROOT))), views


def standard_bank(cell):
    path, fn = STANDARD[cell]
    mod = R._mod(ROOT / path, f"scale_source_{cell}", [VB, (ROOT / path).parent])
    if cell == "journalism_tweets":
        # The v3 dense population is paired with its complete v3 bank. Only
        # the source population changes; the imported scoring prompt is frozen.
        mod.TW_DIR = ROOT / "datasets/journalism-tweets/va_v3"
    bank = (getattr(mod, fn) if hasattr(mod, fn) else mod.BUILDERS[fn])()
    S = R._mod(VB / "score_va_gemma_banks.py", "scale_four_token", [VB])
    crits = []
    for rubric, text in zip(bank["rubrics"], bank["blocks"]):
        cid = rubric.get("rubric_id", rubric.get("id"))
        if cid is None:
            raise ValueError(f"No rubric id in {path}: {rubric.keys()}")
        c = R._crit(cid, rubric["name"], rubric.get("description", ""), "DESCRIPTION")
        c["text"] = text  # exact frozen block, including GUIDANCE or other fields
        crits.append(c)
    assert len(crits) == len(bank["blocks"]) == len(bank["rubrics"])
    block = dict(tag="base", scale="4tok", sys=bank["sys"], parse=S.parse_tok,
                 crits=crits, ctx=bank["ctx"], source=f"{path}::{fn}")
    return bank, block


def species_blocks(cell):
    directory, name, n_rounds = ROUNDS[cell]
    directory = CLOSURE / directory
    M = R._mod(directory / "score_gemma_maps.py", f"scale_maps_{cell}", [directory])
    persona, noun = M.PERSONA[name]
    blocks = []
    for rr in range(1, n_rounds + 1):
        tag = f"{name}_r{rr}"
        selected = {c["blind_id"]: c for c in json.loads((directory / f"{tag}_species.json").read_text())["selected"]}
        routing = json.loads((directory / f"{tag}_routing_final.json").read_text())["final"]
        # F2 assembles columns in ROUTING order, not species order.
        keep = [c["blind_id"] for c in routing if c["final_route"] == "A"]
        if not keep:
            continue
        crits = [R._crit(i, selected[i]["name"], selected[i]["instruction"], "INSTRUCTION") for i in keep]
        blocks.append(dict(tag=f"r{rr}", scale="0-10", sys=M.sys_prompt(persona, noun),
                           parse=M.parse_tok, crits=crits,
                           ctx=lambda row, noun=noun, limit=M.MAXCHARS: f"{noun}:\n{row['_closure_text'][:limit]}",
                           source=f"{directory.relative_to(ROOT)}/{tag}_species.json; score_gemma_maps.py"))
    return blocks, read_population(directory / f"{name}_population.csv")


def nc_base():
    R._safe_import_vllm_stub()
    path = ROOT / "datasets/notice-and-comment/v4/score_va_gemma_nc.py"
    N = R._mod(path, "scale_nc_base", [path.parent])
    rubrics = [json.loads(line) for line in (path.parent / "nc_rubrics.jsonl").read_text().splitlines() if line.strip()]
    rubrics = [m for m in rubrics if m.get("name")]
    return dict(tag="base", scale="4tok", sys=N.SYS, parse=N.parse_tok,
                crits=[R._crit(m["rubric_id"], m["name"], m.get("description", ""), "DESCRIPTION") for m in rubrics],
                ctx=lambda r: f"PUBLIC COMMENT:\n{r['text'][:4000]}", source=str(path.relative_to(ROOT)))


def nc_rounds():
    directory = CLOSURE / "nc_responded"
    M = R._mod(directory / "score_round_gemma.py", "scale_nc_rounds", [directory])
    blocks = []
    for rr in range(1, 6):
        criteria = json.loads((directory / f"round{rr}_proposals_blinded.json").read_text())["criteria"]
        by = {c["id"]: c for c in criteria}
        routing = json.loads((directory / f"round{rr}_routing_final.json").read_text())["final"]
        ids = [c["blind_id"] for c in routing if c["final_route"] == "A"]
        if ids:
            blocks.append(dict(tag=f"r{rr}", scale="0-10", sys=M.SYS, parse=M.parse_tok,
                               crits=[R._crit(i, by[i]["name"], by[i]["instruction"], "INSTRUCTION") for i in ids],
                               ctx=lambda r: f"PUBLIC COMMENT:\n{r['text'][:4000]}",
                               source=f"closure/nc_responded/round{rr}_proposals_blinded.json; score_round_gemma.py"))
    return blocks, read_population(directory / "nc_responded_population.csv", "doc_id")


@functools.lru_cache(maxsize=1)
def build(cell):
    if cell in PILOT_BUILDERS:
        b=PILOT_BUILDERS[cell]()
        if cell=="peer_revealed":
            from scaling_alignment import canonical_order
            for block in b["blocks"]:
                by={c["id"]:c for c in block["crits"]}
                block["crits"]=[by[key] for key in canonical_order(cell,block["tag"],list(by))]
                block["legacy_criterion_order"]=True
        return b
    if cell not in TIER1:
        from scaling_tier2 import build_tier2
        return build_tier2(cell)
    ids, y, groups = R._E_ids(cell)
    docs = t0_docs(cell)
    pop = {}
    n_v = None
    if cell in STANDARD:
        bank, base = standard_bank(cell)
        items = {str(r["id"]): r for r in bank["items"]}
        assert len(items) == len(bank["items"]), f"{cell}: duplicate frozen bank ids"
        rows = [dict(items[i]) for i in ids]
        for row, i in zip(rows, ids):
            row.setdefault("text", docs[i])
        blocks, n_v = [base], len(bank["vnames"])
    elif cell == "peer_curation":
        blocks, n_v = [R._peer_base_block()], 17
        rows = [dict(id=i, text=docs[i]) for i in ids]
    elif cell == "press_verdict":
        # H needs the stored columns, not a new score. These descriptors record
        # column order only; they are explicitly forbidden as GPU prompts.
        z=np.load(TD/"results/press_verdict_pr_A_k3_scores_CACHE.npz",allow_pickle=True)
        blocks=[dict(tag="base",scale="historical-joint-json",sys=None,
                     crits=[R._crit(str(j),str(name),"historical prompt not recovered","DESCRIPTION")
                            for j,name in enumerate(z["names"])],
                     ctx=lambda r:r["text"][:3600],source="historical 70B joint scorer; unresolved prompt provenance")]
        n_v=88;rows=[dict(id=i,text=docs[i]) for i in ids]
    elif cell.startswith("nc_"):
        blocks = [nc_base()]
        meta = json.loads((FUSION / "t0_rows" / f"{cell}.meta.json").read_text())
        n_v = meta["n_features_raw"]["V"]
        rows = [dict(id=i, text=docs[i]) for i in ids]
    elif cell == "code_v3":
        base, views = code_block(ids, docs)
        blocks, n_v = [base], 36
        rows = [dict(id=i, text=views[i]) for i in ids]
    else:
        raise NotImplementedError(f"{cell}: frozen scorer inventory is not yet available")
    if cell in ROUNDS:
        rounds, pop = species_blocks(cell)
        blocks.extend(rounds)
    elif cell == "nc_responded":
        rounds, pop = nc_rounds()
        blocks.extend(rounds)
    for row, i, yy, group in zip(rows, ids, y, groups):
        row.update(id=i, y=int(yy), group=group)
        if pop:
            row["_closure_text"] = pop[i]["text"]
            if cell not in STANDARD:
                row["text"] = pop[i]["text"]
    # Scramble the actual scored item field, preserving the full row's context.
    item_field = next((k for k in ("story", "answer", "headline", "tweet", "entry_text", "entry", "text") if k in rows[0]), "text")
    return dict(cell=cell, rows=rows, blocks=blocks, n_v=n_v,
                scoring_ready=cell!="press_verdict",
                a_indicators=83 if cell == "code_v3" else 0,
                max_model_len=12288 if cell == "code_v3" else 8192,
                item_field=item_field, holistic=dict(question=R._question(cell), docs=docs))


BUILDERS = {cell: functools.partial(build, cell) for cell in set(TIER1) | set(STANDARD)}
