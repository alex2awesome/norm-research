#!/usr/bin/env python3
"""Cross-outcome study (2026-11-15): does the tacit part of the models of judgement X predict a DIFFERENT outcome Y recorded
on the same kind of item, beyond the articulated part?

An item set (one entry of PAIRS) is a set of human items that carry outcome Y, rendered in task X's own item format and
scored by X's two models (articulated: V + judge criteria + head refitted on X's held-out rows; dense: Llama-3.1-8B LoRA).
Every Y item falls in one of four classes with respect to X:
  train     the item (or, for papers, any version of it with the same normalised title) is a training row of X's dense
            model: its dense score is in-sample. EXCLUDED, counted in the manifest.
  stored    the item is one of X's held-out human rows with stored scores (out-of-fold articulated score + held-out dense
            score: the open-tag reference rows select/dense_scores_<X>__open.csv, or results/goodhart_v2/<X>.npz). Not
            judged again; the readout reads the stored scores (key = the id under which they are stored).
  frame     the item is one of X's held-out human rows (the frame the articulated head is cross-fitted on) WITHOUT stored
            scores. It is scored through the pipeline under its frame id, and its articulated score is valid only if
            select_ext gives x items that lie in the frame their out-of-fold score (the one-line fix in the report);
            xoutcome_readout.py checks this from the select report and drops these items otherwise.
  fresh     anything else: not a row of X at all. Scored through the pipeline (mean of the fold models, as a candidate).
Only frame + fresh items are returned by items() (they cost judge prompts); they are capped at CAP per item set: every
positive of Y first (at most CAP - min(#negatives, CAP/2), so that half of the cap stays for negatives), then negatives
matched to the positives' strata (year, venue-year, question, docket ...) in stable-hash order.

  python3 xoutcome.py --build [name ...]    build xoutcome/<name>.jsonl.gz and xoutcome/manifest.json   (CPU, laptop)
  python3 xoutcome.py --table               per pair: items, positives, exclusions, judge prompts, the three commands

Scoring one item set (GPU box; rows of X's open tag are copied, only the x items are judged):
  score_bank_ext.py --task <X> --sources x:<name> --tag x_<name>      (X with base_from: run the sibling first, same flags)
  dense_score_ext.py --task <X> --sources x:<name> --tag x_<name>
  select_ext.py --task <X> --sources x:<name> --tag x_<name>          (laptop; needs bank_scores_<X>__x_<name>.npz)
"""
from __future__ import annotations

import gzip, hashlib, json, math, os, re, sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("NR_REPO", HERE.parents[3])); TD = REPO / "methods/taste_decomposition"; CL = TD / "closure"
GV2 = TD / "results/goodhart_v2"
OUT = HERE / "xoutcome"
CAP = 3000
# tasks whose spec takes the base block from another run (spec base_from): items() serves the item set to them too
SIBLING = {"so_votes": "so_accepted", "nc_cosign": "nc_responded", "nc_outcome": "nc_responded", "nc_agree": "nc_responded"}
ALIASES = {"so_votes": {"so_accepted", "so_accepted_baseonly"}, "nc_cosign": {"nc_responded"}}
PR = REPO / "datasets/peer-review"; VAT = PR / "vat_3y"
SOD = REPO / "datasets/stackoverflow-votes"
NCD = REPO / "datasets/notice-and-comment"
ML_VENUES = ("ICML", "NeurIPS", "AAAI", "IJCAI", "ACL", "CVPR", "ICCV", "KDD")
ABS_MIN = 300                                        # abstracts shorter than this are dropped (peer_verdict population minimum: 340)

h = lambda s: hashlib.sha256(f"xoutcome|{s}".encode()).hexdigest()


# ------------------------------------------------------------------ registry
def _p(x, y, y_from, group, strata, covariates, notes, y_flip=False):
    return dict(x=x, y=y, y_from=y_from, group=group, strata=strata, covariates=covariates, notes=notes, y_flip=y_flip)


PAIRS = {
    # P1 Science -------------------------------------------------------------------------------------------------------
    "verdict_to_citation": _p(
        "peer_verdict", "citation class: top (1) vs bottom (0) quartile of within-year citation percentile (OpenAlex)",
        "closure/peer_revealed/peer_revealed_population.csv (2,387 ICLR papers; percentile, cited_by_count from "
        "datasets/peer-review/openalex_citations/openalex_citations_v2.csv.gz)", "paper (normalised title)", "year",
        ["x_label", "year", "n_chars"],
        "Rendered as peer_verdict's text (abstract only): the verdict record's own abstract when the paper is an ICLR "
        "submission of datasets/peer-review/vat_3y/verdict.jsonl (matched by normalised title through unified_papers), "
        "otherwise the OpenAlex abstract of the revealed record (title line removed). Excluded: any verdict record with "
        "the same title in the verdict dense training split. x_label = verdict accept (nearly all 1: these are published "
        "papers). log_cites / percentile define Y and are stored for description only, never as covariates."),
    "verdict_to_oral": _p(
        "peer_verdict", "oral / spotlight (1) vs poster (0) among accepted ICLR papers",
        "datasets/peer-review/vat_3y/curation.jsonl (11,021 = peer_curation's dense data; the closure population "
        "peer_curation_ext/peer_curation_population.csv is a 7,941-row subsample with the same label)", "paper",
        "year", ["x_label", "year", "n_chars"],
        "Rendered with the verdict record of the same OpenReview id (its abstract, exactly the verdict text). "
        "Excluded: the verdict record, or any verdict record with the same title, in the verdict dense training split."),
    "verdict_to_bestpaper": _p(
        "peer_verdict", "best-paper award (1) vs same-venue-year non-award (0)",
        "datasets/peer-review/best_papers/built/best_papers_v2_{train,eval,test}.csv.gz, ML/AI venues only "
        f"({', '.join(ML_VENUES)}; no ICLR in the file)", "venue-year", "venue_year",
        ["log_cites", "year", "n_chars"],
        "Rendered as abstract only (abstract_raw, S2). Only venue-years with at least one award. Excluded: titles of "
        "verdict records in the verdict dense training split. log_cites (S2) is post-treatment."),
    "revealed_to_oral": _p(
        "peer_revealed", "oral / spotlight (1) vs poster (0) among accepted ICLR papers",
        "datasets/peer-review/vat_3y/curation.jsonl (11,021)", "paper", "year",
        ["percentile", "year", "n_chars"],
        "Rendered as peer_revealed's text '<title>\\n\\n<abstract>': the revealed record (OpenAlex abstract) when the "
        "title is in vat_3y/revealed.jsonl with an abstract, otherwise the curation record re-rendered. Excluded: titles "
        "in the revealed dense training split. x_label = revealed class (top/bottom quartile) where defined (none of the "
        "fresh items: the labelled revealed rows are all training or stored); percentile / log_cites = X's own outcome, "
        "known for the papers in vat_3y/revealed.jsonl (middle quartiles included), the covariate used."),
    "revealed_to_bestpaper": _p(
        "peer_revealed", "best-paper award (1) vs same-venue-year non-award (0)",
        "best_papers_v2 (ML/AI venues, as verdict_to_bestpaper)", "venue-year", "venue_year",
        ["log_cites", "year", "n_chars"],
        "Rendered '<title_raw>\\n\\n<abstract_raw>'. Excluded: titles in the revealed dense training split."),
    # P3 Question answering ----------------------------------------------------------------------------------------------
    "sovotes_to_accepted": _p(
        "so_votes", "the asker accepted this answer",
        "datasets/stackoverflow-votes/va/population.csv.gz (16,001 answers; y_accepted)", "question", "group",
        ["x_label_vote", "vote_diff", "log_score", "position", "n_answers_q", "year", "n_chars"],
        "One population for both labels. so_votes' dense data = the 12,202 rows with y_vote; its held-out split "
        "(so_accepted_qtrunc/split eval+test = 2,440) is the frame; the rest of the 12,202 is training (excluded). The "
        "3,799 rows with y_vote = NaN (score equal to the question median) are not rows of so_votes: fresh. "
        "x_train_group = the answer's question has answers in so_votes' training split (flag; the split is by question). "
        "Run so_accepted first (so_votes takes its base scores, spec base_from)."),
    "sovotes_to_bounty": _p(
        "so_votes", "the bounty was awarded to this answer",
        "datasets/stackoverflow-votes/so_bounty/population.csv.gz, answers of the bounty questions held out by the "
        "so_bounty dense model (the only ones whose question body/tags are local: aux/so_bounty_questions.json)",
        "question", "group", ["log_score", "n_answers_q", "n_chars", "x_label_vote"],
        "Rendered in so_votes' format (title, tags, question body, answer; dense text = the qtrunc view). Tags are "
        "converted from the bounty dump's array string to so_votes' 'a|b|c'. The bounty dump's question body is cut at "
        "2,000 characters (so_votes' judge context keeps head 1,600 + tail 800 of longer bodies). Answers that are also "
        "rows of the so_votes population take its fields and its class (train / frame / stored / fresh). Run so_accepted first."),
    "msevotes_to_accepted": _p(
        "mathse_vote_score", "the asker accepted this answer",
        "closure/mathse_accepted/mathse_accepted_population.csv (13,001 answers; the same answers as the vote population "
        "plus the median ties); raw votes from datasets/math-stackexchange/v2_va/population.csv.gz", "question", "group",
        ["x_label", "slog_score", "answer_position", "n_answers", "year", "n_chars"],
        "First-wave pool task: not reachable through load_items until it is registered (t2_xports.py + one line in "
        "tasks2.GROUPS, see the report). Its held-out rows (dense_split eval+test = results/goodhart_v2/"
        "mathse_vote_score.npz) are stored and need nothing; the median-tie answers (no vote label) are fresh; its "
        "training split is excluded. Rendered as the vote population: text 'QUESTION: <title>\\n\\nANSWER:\\n<answer>' "
        "(closure text, CR-free), title, body."),
    "msevotes_to_bounty": _p(
        "mathse_vote_score", "the bounty was awarded to this answer",
        "datasets/math-se/mathse_bounty/population.csv.gz (23,972 answers on bounty questions)", "question", "group",
        ["slog_score", "n_answers", "n_chars", "x_label"],
        "Needs the port (as msevotes_to_accepted). Answers shared with the vote population (by row_id) take its class. "
        "Rendered with the title HTML-unescaped (the vote population's titles carry no entities) and universal newlines."),
    # P2 Fiction ----------------------------------------------------------------------------------------------------------
    "wpvotes_to_award": _p(
        "cw_community", "Reddit award (gilded / awards received) or r/bestofWritingPrompts pick of the story",
        "datasets/creativepreferences_release/staging/data/fiction_reddit_awards_bestof_wp/full.parquet + "
        "datasets/creative-writing/wp_removals_raw/wp_awarded_bodies.jsonl, linked by sha1(story body); negatives = "
        "stories of the same prompt without an award", "prompt (prompt_id)", "group",
        ["x_label", "log_score", "year", "n_chars"],
        "The cw population (closure/cw_community/cw_honest_population.csv, 7,008 held-out stories) is stored: Y = its "
        "story's sha1 is an award / best-of body; log_score = raw upvotes (cw_position_covariates.csv), year. Fresh: "
        "stories of datasets/creative-writing/va_bank_v2/writingprompts_modeling_clean_reconstructed.csv.gz whose prompt "
        "is held out by the dense model (cw_promptid_dense_split.csv) and that are not in the population: the awarded ones "
        "and same-prompt non-awarded ones; their raw upvotes are not local (x_label = upvotes >= 10 is). Award stories "
        "outside the modelling file have no prompt locally and are not used. Needs the cw_community port (see the report)."),
    # P5 Humor -------------------------------------------------------------------------------------------------------------
    "jokevotes_to_removal": _p(
        "jokes_community", "moderator removal (1 = removed); read as kept = preferred",
        "datasets/humor/reddit_jokes/removal_cell/population_v2.jsonl.gz (18,879; 2020-07 to 2024-12)", "month", "group",
        ["year", "n_chars"],
        "Needs the jokes_community port. Only rows with a timestamp: the 8,209 removed rows of jokes_wayback_text2 have none "
        "(and no kept rows share their stratum). Removal is fully determined by the collection source (wayback = removed, "
        "kept_universe = kept), so text-format artefacts of the two sources are confounded with Y. The removal texts are "
        "normalised (norm(): whitespace collapsed); jokes_community's models read raw 'title selftext' text, so the "
        "rendering departs from X's on texts with newlines, curly quotes or markdown.", y_flip=True),
    "removal_to_jokevotes": _p(
        "jokes_removal_v2", "upvote class of the joke (top vs bottom quartile within length x format x topic)",
        "closure/jokes_community/jokes_community_population.csv (16,000; 2015-03 to 2020-04)", "topic", "group",
        ["year", "n_chars"],
        "Rendered as jokes_removal_v2 renders: norm(text) (build_removal_v2_normalized.norm). Excluded: texts in the removal "
        "dense training split; the 2 texts in its held-out split are dropped. Different era from X's population."),
    # P4 Law ---------------------------------------------------------------------------------------------------------------
    "cosign_to_responded": _p(
        "nc_cosign", "the agency responded to the comment", "closure/nc_responded/nc_responded_population.csv (y)",
        "docket", "group", ["x_label", "log_cosign_count", "log_docket_docs", "year", "n_chars"],
        "Same comment population. nc_cosign's held-out rows (cosign_population split eval+test, 1,903) are its open-tag "
        "reference rows: stored. Its training split is excluded. Nothing is judged."),
    "cosign_to_change": _p(
        "nc_cosign", "the agency made a rule change in response (nc_outcome)", "closure/maps_batch1/nc_outcome_population.csv",
        "docket", "group", ["x_label", "log_cosign_count", "log_docket_docs", "year", "n_chars"], "As cosign_to_responded."),
    "cosign_to_agree": _p(
        "nc_cosign", "the agency agreed with the comment (nc_agree)", "closure/maps_batch1/nc_agree_population.csv",
        "docket", "group", ["x_label", "log_cosign_count", "log_docket_docs", "year", "n_chars"], "As cosign_to_responded."),
    "responded_to_cosign": _p(
        "nc_responded", "at least one other submitter filed the same text (co-signing)",
        "datasets/notice-and-comment/cosigning/cosign_population.jsonl (y_cosign)", "docket", "group",
        ["x_label", "log_docket_docs", "year", "n_chars"],
        "nc_responded's held-out rows (dense_split eval+test, 1,904) have stored scores in results/goodhart_v2/"
        "nc_responded.npz: stored. Its training split is excluded. Nothing is judged. (log_cosign_count defines Y and is "
        "not a covariate here.)"),
}


# ------------------------------------------------------------------ reading built item sets (GPU box: only these are needed)
_CACHE = {}


def _rows(name):
    if name not in _CACHE:
        f = OUT / f"{name}.jsonl.gz"
        assert f.exists(), f"{f} missing: run `python3 xoutcome.py --build {name}` on the laptop and sync xoutcome/"
        _CACHE[name] = [json.loads(l) for l in gzip.open(f, "rt") if l.strip()]
    return _CACHE[name]


def items(task, name):
    """item dicts in task X's own format (id + every field X's prompts, V features and dense text read) for the items of
    item set `name` that need scoring (classes frame + fresh). `task` may be X or X's base_from sibling (same rendering)."""
    P = PAIRS[name]; ok = {P["x"]} | ALIASES.get(P["x"], set())
    assert task in ok, f"item set {name} is rendered for {P['x']}, not {task}"
    return [dict(id=r["id"], **r["item"]) for r in _rows(name) if r["cls"] in ("frame", "fresh")]


def labels(name):
    """id -> dict(y, group, cls, key (id of the stored scores; None unless cls == stored), covariates ...) for every usable item"""
    return {r["id"]: dict(y=r["y"], group=r["group"], cls=r["cls"], key=r.get("key"), **r["cov"]) for r in _rows(name)}


# ------------------------------------------------------------------ building helpers
def _E():
    sys.path.insert(0, str(HERE))
    import score_bank_ext as E_
    return E_


def _npz_ids(task):
    import numpy as np
    ids = [str(i) for i in np.load(GV2 / f"{task}.npz", allow_pickle=True)["ids"]]
    c = Counter(ids)
    return {i for i in ids if c[i] == 1}, {i for i in ids if c[i] > 1}      # unique ids, ambiguous (duplicated) ids


def _open_real(task):
    """ids of the open-tag reference rows that have both stored scores"""
    import csv
    csv.field_size_limit(10 ** 9)
    fa, fd = HERE / f"select_scores_{task}__open.csv", HERE / f"dense_scores_{task}__open.csv"
    if not (fa.exists() and fd.exists()):
        return set()
    d = {r["id"] for r in csv.DictReader(open(fd)) if r["kind"] == "real"}
    return {r["id"] for r in csv.DictReader(open(fa)) if r["kind"] == "real" and r["id"] in d}


def _l1(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else math.log1p(max(float(x), 0.0))


def _num(x):
    try:
        v = float(x)
        return None if math.isnan(v) else v
    except (TypeError, ValueError):
        return None


def _take(pos, neg, strat, cap=CAP):
    """capped selection: positives first (hash order), then negatives matched to the positives' strata (largest-remainder quotas
    proportional to the positives taken per stratum, hash order inside a stratum; leftover budget from negatives of strata with
    positives, then any). -> (rows, info)"""
    res = min(len(neg), cap // 2)
    P = sorted(pos, key=lambda r: h(r["id"])); P = P[:min(len(P), cap - res)]
    budget = min(len(neg), cap - len(P))
    by = defaultdict(list)
    for r in sorted(neg, key=lambda r: h(r["id"])):
        by[strat(r)].append(r)
    cp = Counter(strat(r) for r in P); tot = sum(cp.values()) or 1
    q = {s: budget * c / tot for s, c in cp.items()}; take = {s: min(len(by[s]), int(v)) for s, v in q.items()}
    for s in sorted(q, key=lambda s: -(q[s] - int(q[s]))):           # largest remainder
        if sum(take.values()) >= budget:
            break
        if take[s] < len(by[s]):
            take[s] += 1
    N = [r for s in take for r in by[s][:take[s]]]; used = {r["id"] for r in N}
    rest = [r for r in sorted(neg, key=lambda r: (strat(r) not in cp, h(r["id"]))) if r["id"] not in used]
    N += rest[:budget - len(N)]
    capped = len(P) < len(pos) or len(N) < len(neg)
    return P + N, dict(capped=capped, pos_avail=len(pos), neg_avail=len(neg), pos_taken=len(P), neg_taken=len(N),
                       neg_in_pos_strata=sum(strat(r) in cp for r in N))


def _finish(name, rows, info):
    """rows: dicts(id, cls in train/stored/frame/fresh/drop:<why>, y, group, strat, cov, item?, key?) -> write the set + manifest entry"""
    keep = [r for r in rows if r["cls"] in ("stored", "frame", "fresh")]
    ids = [r["id"] for r in keep]; dup = [i for i, c in Counter(ids).items() if c > 1]
    assert not dup, f"{name}: duplicate ids {dup[:3]}"
    toscore = [r for r in keep if r["cls"] in ("frame", "fresh")]; stored = [r for r in keep if r["cls"] == "stored"]
    sel, capinfo = _take([r for r in toscore if r["y"] == 1], [r for r in toscore if r["y"] == 0], lambda r: r["strat"])
    final = stored + sorted(sel, key=lambda r: h(r["id"]))
    OUT.mkdir(exist_ok=True)
    with gzip.open(OUT / f"{name}.jsonl.gz", "wt") as f:
        for r in final:
            f.write(json.dumps({k: v for k, v in r.items() if k != "strat"}) + "\n")
    cls = Counter(r["cls"] for r in rows); pos = Counter(r["cls"] for r in rows if r.get("y") == 1)
    fin = Counter(r["cls"] for r in final); finp = Counter(r["cls"] for r in final if r["y"] == 1)
    m = dict(x=PAIRS[name]["x"], n_population=len(rows), by_class=dict(cls), positives_by_class=dict(pos),
             final=dict(n=len(final), positives=sum(finp.values()), by_class=dict(fin), positives_by_class=dict(finp),
                        n_groups=len({r["group"] for r in final})),
             cap=capinfo, **info)
    man = json.loads((OUT / "manifest.json").read_text()) if (OUT / "manifest.json").exists() else {}
    man[name] = m; (OUT / "manifest.json").write_text(json.dumps(man, indent=1))
    print(f"[{name}] population {len(rows)} {dict(cls)} | final {len(final)} (positives {sum(finp.values())}) {dict(fin)}"
          f"{' CAPPED ' + str(capinfo) if capinfo['capped'] else ''}", flush=True)
    return m


# ------------------------------------------------------------------ P1 Science
_PEER = {}


def _peer():
    """verdict / curation / revealed records, the title map, held-out frames, dense training splits"""
    if _PEER:
        return _PEER
    import numpy as np, pandas as pd
    norm = _E().names_from(VAT / "build_vat_3y.py", ["norm"])["norm"]
    V = pd.read_json(VAT / "verdict.jsonl", lines=True, dtype=False); C = pd.read_json(VAT / "curation.jsonl", lines=True, dtype=False)
    R = pd.read_json(VAT / "revealed.jsonl", lines=True, dtype=False)
    U = pd.read_csv(PR / "unified_papers.csv.gz", dtype=str, keep_default_na=False, usecols=["paper_id", "title"])
    U = U[U.paper_id.str.startswith("iclr_")]; tmap = dict(zip(U.paper_id, U.title.map(norm)))
    V["nt"] = V.id.map(tmap); assert V.nt.notna().all(), "verdict ids without a unified title"
    vrec = V.to_dict("records"); by_nt = defaultdict(list)
    for r in vrec:
        by_nt[r["nt"]].append(r)
    O = pd.read_csv(PR / "openalex_citations/openalex_citations_v2.csv.gz", dtype=str, keep_default_na=False, usecols=["id", "percentile", "cited_by_count"])
    ocit = {r.id: (_num(r.percentile), _num(r.cited_by_count)) for r in O.itertuples()}
    rrec = {r["ntitle"]: r for r in R.to_dict("records")}
    rtrain = set(pd.read_csv(VAT / "dense_llama/revealed/split/train.csv", dtype=str, keep_default_na=False).group)
    EV, EVamb = _npz_ids("peer_verdict"); ER, _ = _npz_ids("peer_revealed")
    # the verdict dense split = verdict.jsonl's split (split_of(ntitle)); assert against the split files' row counts
    for s in ("train", "eval", "test"):
        n = sum(1 for _ in open(VAT / f"dense_llama/verdict/split/{s}.csv", "rb"))       # quick size check (rows may hold newlines)
        assert (V.split == s).sum() > 0 and n > 0
    prtext = dict(zip(*[pd.read_csv(CL / "peer_revealed/peer_revealed_population.csv", dtype=str, keep_default_na=False)[c] for c in ("id", "text")]))
    _PEER.update(prtext=prtext, norm=norm, V=V, by_nt=by_nt, byid={r["id"]: r for r in vrec}, C=C, rrec=rrec, ocit=ocit, rtrain=rtrain,
                 EV=EV, EVamb=EVamb, ER=ER | _open_real("peer_revealed"))
    return _PEER


def _abstract_of_revealed(text):
    return text.split("\n\n", 1)[1].strip() if "\n\n" in text else ""


def _vstatus(recs, P):
    """verdict records of one paper -> (class, record): train | stored (record in the verdict frame with stored scores; key =
    its ntitle) | drop:ambiguous_stored_id (its ntitle occurs twice in the stored ids) | fresh (record = the accepted, latest
    version, or None when the paper is not a verdict submission)"""
    if any(r["split"] == "train" for r in recs):
        return "train", None
    for r in recs:
        if r["ntitle"] in P["EV"]:
            return "stored", r
    if any(r["ntitle"] in P["EVamb"] for r in recs):
        return "drop:ambiguous_stored_id", None
    rr = sorted(recs, key=lambda r: (-int(r["judgement"]), -int(r["year"])))
    return "fresh", (rr[0] if rr else None)


def _vitem(text):
    return dict(body=text, text=text, statement="")    # first-wave peer_verdict item: render() returns the body


def build_verdict_to_citation(name):
    import pandas as pd
    P = _peer(); pop = pd.read_csv(CL / "peer_revealed/peer_revealed_population.csv", dtype=str, keep_default_na=False)
    rows = []
    for r in pop.itertuples():
        rec = P["rrec"][r.id]; pct, cites = P["ocit"].get(rec["id"], (None, None)); recs = P["by_nt"].get(r.id, [])
        cls, x = _vstatus(recs, P)
        cov = dict(x_label=max([int(v["judgement"]) for v in recs]) if recs else None, log_cites=_l1(cites), percentile=pct,
                   year=int(rec["year"]), in_verdict=bool(recs))
        row = dict(id=f"x_rev{r.i}", cls=cls, y=int(r.judgement), group=r.id, strat=str(rec["year"]), cov=cov)
        if cls == "stored":
            row["key"] = x["ntitle"]; cov.update(n_chars=len(x["text"]), text_source="verdict")
        elif cls == "fresh":
            text = x["text"] if x is not None else _abstract_of_revealed(r.text)
            src = "verdict" if x is not None else "openalex"
            if len(text) < ABS_MIN:
                row["cls"] = "drop:no_abstract"
            else:
                row["item"] = _vitem(text); cov.update(n_chars=len(text), text_source=src)
        rows.append(row)
    return _finish(name, rows, dict(note="x_label: verdict accept of a same-title verdict record"))


def build_verdict_to_oral(name):
    P = _peer(); rows = []
    for c in P["C"].to_dict("records"):
        v = P["byid"][c["id"]]; same = [r for r in P["by_nt"][v["nt"]] if r["id"] != v["id"]]
        cls, x = _vstatus([v] + same, P)
        if cls == "train" and v["split"] != "train":
            cls = "train"                                # a same-title verdict record (resubmission) is a training row
        rr = P["rrec"].get(c["ntitle"]); pct, cites = P["ocit"].get(rr["id"], (None, None)) if rr else (None, None)
        cov = dict(x_label=int(v["judgement"]), year=int(c["year"]), log_cites=_l1(cites), title_dup_in_verdict=bool(same))
        row = dict(id=f"x_{c['id']}", cls=cls, y=int(c["judgement"]), group=c["id"], strat=str(c["year"]), cov=cov)
        if cls == "stored":
            row["key"] = x["ntitle"]; cov["n_chars"] = len(x["text"])
        elif cls == "fresh":
            text = v["text"]                             # the verdict text of this very submission
            row["item"] = _vitem(text); cov.update(n_chars=len(text), text_source="verdict")
        rows.append(row)
    n_title = sum(1 for c in P["C"].to_dict("records") if P["byid"][c["id"]]["split"] != "train"
                  and any(r["split"] == "train" for r in P["by_nt"][P["byid"][c["id"]]["nt"]]))
    return _finish(name, rows, dict(excluded_by_title_only=n_title))


def _best():
    import pandas as pd
    d = pd.concat([pd.read_csv(PR / f"best_papers/built/best_papers_v2_{s}.csv.gz", dtype=str, keep_default_na=False) for s in ("train", "eval", "test")])
    d = d[d.venue.isin(ML_VENUES)].copy(); d["vy"] = d.venue + "_" + d.year
    vy_pos = set(d[d.label == "1"].vy)
    return d, vy_pos


def build_bestpaper(name, x):
    P = _peer(); d, vy_pos = _best(); rows = []
    for r in d.itertuples():
        nt = P["norm"](r.title_raw); cov = dict(log_cites=_l1(_num(r.cited_by_count)), year=int(r.year), venue=r.venue)
        row = dict(id=f"x_bp_{r.dblp_key}", y=int(r.label), group=r.vy, strat=r.vy, cov=cov)
        ab = r.abstract_raw.strip()
        if r.vy not in vy_pos:
            row["cls"] = "drop:venue_year_without_award"
        elif len(ab) < ABS_MIN:
            row["cls"] = "drop:no_abstract"
        else:
            if x == "peer_verdict":                      # a same-title ICLR submission: training row -> excluded; frame row -> dropped
                recs = P["by_nt"].get(nt, []); text = ab
                cls = "train" if any(v["split"] == "train" for v in recs) else (
                    "drop:title_in_verdict_frame" if any(v["ntitle"] in P["EV"] | P["EVamb"] for v in recs) else "fresh")
            else:
                cls = "train" if nt in P["rtrain"] else ("drop:title_in_revealed_frame" if nt in P["ER"] else "fresh")
                text = f"{r.title_raw.strip()}\n\n{ab}"
            row["cls"] = cls
            if cls == "fresh":
                row["item"] = _vitem(text) if x == "peer_verdict" else dict(text=text); cov["n_chars"] = len(text)
        rows.append(row)
    return _finish(name, rows, dict(venues=list(ML_VENUES), n_venue_years_with_award=len(vy_pos)))


def build_revealed_to_oral(name):
    P = _peer(); rows = []
    for c in P["C"].to_dict("records"):
        nt = c["ntitle"]; rr = P["rrec"].get(nt); pct, cites = P["ocit"].get(rr["id"], (None, None)) if rr else (None, None)
        xl = None if rr is None or rr["judgement"] is None or (isinstance(rr["judgement"], float) and math.isnan(rr["judgement"])) else int(rr["judgement"])
        cov = dict(x_label=xl, year=int(c["year"]), log_cites=_l1(cites), percentile=pct)
        row = dict(id=f"x_{c['id']}", y=int(c["judgement"]), group=c["id"], strat=str(c["year"]), cov=cov)
        if nt in P["rtrain"]:
            row["cls"] = "train"
        elif nt in P["ER"]:
            row["cls"] = "stored"; row["key"] = nt; cov["n_chars"] = len(P["prtext"][nt])
        else:
            if rr is not None and _abstract_of_revealed(rr["text"]):
                text, src = rr["text"], "openalex"
            else:
                m = re.match(r"\ATITLE: (?P<t>[^\n]*)\n\nABSTRACT: (?P<a>.*)\Z", c["text"], re.S)
                text, src = (f"{m['t']}\n\n{m['a']}", "curation") if m else ("", "none")
            row["cls"] = "fresh" if len(text) >= ABS_MIN else "drop:no_abstract"
            if row["cls"] == "fresh":
                row["item"] = dict(text=text); cov.update(n_chars=len(text), text_source=src)
        rows.append(row)
    return _finish(name, rows, {})


# ------------------------------------------------------------------ P3 Stack Overflow
def _so():
    sys.path.insert(0, str(HERE))
    import tasks2 as T2, t2_qa as Q, pandas as pd
    P = pd.read_csv(SOD / "va/population.csv.gz"); P["row_id"] = P.row_id.astype(str)
    held = {r["id"]: r for r in Q._so_rows()}                       # so_votes' (= so_accepted's) held-out rows, stored dense text
    trainq = set(); dense = set(P[P.y_vote.notna()].row_id)
    for r in P.itertuples():
        if r.row_id in dense and r.row_id not in held:
            trainq.add(str(r.group))
    return dict(T2=T2, Q=Q, P=P, pop=Q._so_pop(), held=held, dense=dense, trainq=trainq, refs=_open_real("so_votes") & _open_real("so_accepted"))


def _so_class(S, rid):
    if rid in S["dense"] and rid not in S["held"]:
        return "train"
    if rid in S["held"]:
        return "stored" if rid in S["refs"] else "frame"
    return "fresh"


def _so_item(S, rid, fields=None):
    """so_accepted / so_votes item: base-bank fields, the qtrunc dense text, and (t2_qa of 2026-11-15) the mined-round view
    mquestion / mtags / mq_body / manswer, built exactly as t2_qa's item() and _so_rows() build them"""
    if fields is None and rid in S["held"]:
        r = S["held"][rid]; return {k: r[k] for k in ("question", "tags", "q_body", "answer", "text", "mquestion", "mtags", "mq_body", "manswer") if k in r}
    q = fields or S["pop"][rid]
    it = dict(question=q["q_title"], tags=q["tags"], q_body=q["q_body"], answer=q["body"])
    it["text"] = S["Q"].qtrunc(it)
    if hasattr(S["Q"], "_so_mfields"):
        it.update(S["Q"]._so_mfields(q["q_title"], q["tags"], q["q_body"], q["body"]))
    return it


def build_sovotes_to_accepted(name):
    S = _so(); rows = []
    for r in S["P"].itertuples():
        rid = r.row_id; cls = _so_class(S, rid)
        yv = None if r.y_vote != r.y_vote else int(r.y_vote)
        cov = dict(x_label_vote=yv, vote_diff=float(r.Score - r.q_median_score), log_score=_l1(r.Score), position=_num(r.position),
                   n_answers_q=_num(r.n_answers_q), year=int(r.year), n_chars=len(str(r.body)), x_train_group=str(r.group) in S["trainq"])
        row = dict(id=rid if cls in ("frame", "stored") else f"x_so{rid}", cls=cls, y=int(r.y_accepted), group=str(r.group), strat=str(r.group), cov=cov)
        if cls == "stored":
            row["key"] = rid
        elif cls in ("frame", "fresh"):
            row["item"] = _so_item(S, rid)
        rows.append(row)
    return _finish(name, rows, dict(note="frame items need the select_ext fix (x items in the frame get their out-of-fold score)"))


def build_sovotes_to_bounty(name):
    import pandas as pd
    S = _so(); Qs = S["Q"]._sb_q(); B = pd.read_csv(SOD / "so_bounty/population.csv.gz"); B["group"] = B.group.astype(str)
    body2rid = {}
    for rid, q in S["pop"].items():
        body2rid.setdefault(q["body"], rid)
    rows = []
    for r in B.itertuples():
        if r.group not in Qs:                            # question fields exist locally only for the held-out bounty questions
            continue
        body = r.text.split("\n\nANSWER:\n", 1)[1]; rid = body2rid.get(body); q = Qs[r.group]
        cov = dict(log_score=_l1(r.answer_score), n_answers_q=_num(r.n_answers_on_q), n_chars=len(body),
                   x_label_vote=S["pop"][rid]["y_vote"] if rid else None, in_so_votes_population=rid is not None)
        cls = _so_class(S, rid) if rid else "fresh"
        row = dict(id=(rid if cls in ("frame", "stored") else f"x_sb{r.row_id}"), cls=cls, y=int(r.judgement), group=r.group, strat=r.group, cov=cov)
        if cls == "stored":
            row["key"] = rid
        elif cls in ("frame", "fresh"):
            if rid:
                row["item"] = _so_item(S, rid)
            else:
                tags = "|".join(re.findall(r"'([^']+)'", str(q["tags"]))) if str(q["tags"]).startswith("[") else str(q["tags"])
                row["item"] = _so_item(S, None, dict(q_title=str(q["q_title"]), tags=tags, q_body=str(q["q_body"]), body=body))
        rows.append(row)
    return _finish(name, rows, dict(n_bounty_population=len(B), n_with_local_question=len(rows)))


# ------------------------------------------------------------------ P4 Law (all stored)
def _nc():
    import pandas as pd
    U = pd.DataFrame([json.loads(l) for l in open(NCD / "cosigning/cosign_population.jsonl")])
    R = pd.read_csv(CL / "nc_responded/nc_responded_population.csv", dtype=str, keep_default_na=False)
    return U.set_index("doc_id", drop=False), R.set_index("doc_id", drop=False)


def _yr(s):
    m = re.match(r"(\d{4})", str(s or "")); return int(m.group(1)) if m else None


def build_cosign_to(name, ysrc):
    import pandas as pd
    U, R = _nc(); ref = _open_real("nc_cosign")
    if ysrc == "responded":
        Y = {d: int(v) for d, v in zip(R.doc_id, R.y)}
    else:
        p = pd.read_csv(CL / f"maps_batch1/nc_{ysrc}_population.csv", dtype=str, keep_default_na=False); Y = dict(zip(p.id, p.judgement.astype(int)))
    rows = []
    for d, y in Y.items():
        row = dict(id=f"x_nc_{d}", y=int(y), group=None, strat=None, cov={})
        if d not in U.index:
            row.update(cls="drop:not_in_cosign_population", group=d); rows.append(row); continue
        u = U.loc[d]; row["group"] = row["strat"] = u["docket"]
        row["cov"] = dict(x_label=int(u["y_cosign"]), log_cosign_count=_l1(_num(u["cosign_count"])), log_docket_docs=_l1(_num(u["docket_n_docs"])),
                          year=_yr(u["posted"]), n_chars=len(u["text"]), agency=u["agency"])
        if u["split"] == "train":
            row["cls"] = "train"
        elif d in ref:
            row.update(cls="stored", key=d)
        else:
            row["cls"] = "drop:held_out_without_stored_scores"
        rows.append(row)
    return _finish(name, rows, {})


def build_responded_to_cosign(name):
    U, R = _nc(); EN, _ = _npz_ids("nc_responded"); rows = []
    for d, u in U.iterrows():
        row = dict(id=f"x_nc_{d}", y=int(u["y_cosign"]), group=u["docket"], strat=u["docket"],
                   cov=dict(log_docket_docs=_l1(_num(u["docket_n_docs"])), year=_yr(u["posted"]), n_chars=len(u["text"]), agency=u["agency"],
                            log_cosign_count=_l1(_num(u["cosign_count"]))))
        if d not in R.index:
            row["cls"] = "drop:not_in_nc_responded_population"; rows.append(row); continue
        r = R.loc[d]; row["cov"]["x_label"] = int(r["y"])
        if r["dense_split"] == "train":
            row["cls"] = "train"
        elif d in EN:
            row.update(cls="stored", key=d)
        else:
            row["cls"] = "drop:held_out_without_stored_scores"
        rows.append(row)
    return _finish(name, rows, {})


def _slog(x):
    v = _num(x)
    return None if v is None else math.copysign(math.log1p(abs(v)), v)


# ------------------------------------------------------------------ P3 Math.SE (X = mathse_vote_score, first-wave pool task)
def _mse():
    import pandas as pd
    V = pd.read_csv(CL / "mathse_vote/mathse_vote_population.csv", dtype=str, keep_default_na=False).set_index("id", drop=False)
    v2 = pd.read_csv(REPO / "datasets/math-stackexchange/v2_va/population.csv.gz", dtype=str, keep_default_na=False).set_index("row_id", drop=False)
    EN, _ = _npz_ids("mathse_vote_score")
    return V, v2, EN


def _mse_item(text):
    q, a = text.split("\n\nANSWER:\n", 1)
    return dict(text=text, title=q.removeprefix("QUESTION: "), body=a)       # rung2_score_bank_e1.load_items: text, title, body


def _mse_class(V, EN, rid):
    if rid not in V.index:
        return "fresh"
    if V.at[rid, "dense_split"] == "train":
        return "train"
    return "stored" if rid in EN else "frame"


def build_msevotes_to_accepted(name):
    import pandas as pd
    V, v2, EN = _mse(); A = pd.read_csv(CL / "mathse_accepted/mathse_accepted_population.csv", dtype=str, keep_default_na=False)
    rows = []
    for r in A.itertuples():
        cls = _mse_class(V, EN, r.id); w = v2.loc[r.id]
        cov = dict(x_label=int(V.at[r.id, "judgement"]) if r.id in V.index else None, slog_score=_slog(w["score"]), answer_position=_num(r.answer_position),
                   n_answers=_num(r.n_answers), year=_num(r.answer_year), n_chars=len(r.text.split("\n\nANSWER:\n", 1)[1]))
        row = dict(id=r.id if cls in ("stored", "frame") else f"x_mse{r.id}", cls=cls, y=int(r.judgement), group=r.group, strat=r.group, cov=cov)
        if cls == "stored":
            row["key"] = r.id
        elif cls in ("frame", "fresh"):
            row["item"] = _mse_item(r.text)
        rows.append(row)
    return _finish(name, rows, {})


def build_msevotes_to_bounty(name):
    import html, io, pandas as pd
    V, v2, EN = _mse(); B = pd.read_csv(REPO / "datasets/math-se/mathse_bounty/population.csv.gz", dtype=str, keep_default_na=False)
    rows = []
    for r in B.itertuples():
        cls = _mse_class(V, EN, r.row_id)
        cov = dict(x_label=int(V.at[r.row_id, "judgement"]) if r.row_id in V.index else None, slog_score=_slog(r.answer_score),
                   n_answers=_num(r.n_answers_on_q), in_vote_population=r.row_id in V.index)
        row = dict(id=r.row_id if cls in ("stored", "frame") else f"x_mb{r.row_id}", cls=cls, y=int(r.judgement), group=r.group, strat=r.group, cov=cov)
        if r.row_id in v2.index and cls in ("frame", "fresh"):
            text = V.at[r.row_id, "text"] if r.row_id in V.index else v2.at[r.row_id, "text"].replace("\r\n", "\n")
        else:
            t = io.StringIO(r.text, newline=None).read(); q, a = t.split("\n\nANSWER:\n", 1)
            text = f"QUESTION: {html.unescape(q.removeprefix('QUESTION: '))}\n\nANSWER:\n{a}"
        cov["n_chars"] = len(text.split("\n\nANSWER:\n", 1)[1])
        if cls == "stored":
            row["key"] = r.row_id
        elif cls in ("frame", "fresh"):
            row["item"] = _mse_item(text)
        rows.append(row)
    return _finish(name, rows, {})


# ------------------------------------------------------------------ P2 WritingPrompts (X = cw_community, first-wave pool task)
def build_wpvotes_to_award(name):
    import pandas as pd
    sha = lambda t: hashlib.sha1(str(t).encode()).hexdigest()
    W = REPO / "datasets/creative-writing"
    rel = pd.read_parquet(REPO / "datasets/creativepreferences_release/staging/data/fiction_reddit_awards_bestof_wp/full.parquet")
    pos = {}                                         # sha1(body) -> dict(bestof, awards)
    for r in rel.itertuples():
        if r.text is not None and str(r.text) not in ("", "[removed]", "[deleted]"):
            pos.setdefault(sha(r.text), dict(bestof=False, award=False))
            pos[sha(r.text)]["bestof"] |= bool(r.bestof_pick); pos[sha(r.text)]["award"] |= r.source == "award"
    for l in open(W / "wp_removals_raw/wp_awarded_bodies.jsonl"):
        j = json.loads(l); b = j.get("body")
        if b and b not in ("[removed]", "[deleted]"):
            pos.setdefault(sha(b), dict(bestof=False, award=True))["award"] = True
    P = pd.read_csv(CL / "cw_community/cw_honest_population.csv", dtype=str, keep_default_na=False)
    pc = pd.read_csv(CL / "cw_community/cw_position_covariates.csv", dtype=str, keep_default_na=False).set_index("id")
    EN, _ = _npz_ids("cw_community"); split = dict(pd.read_csv(CL / "cw_community/cw_promptid_dense_split.csv", dtype=str).values)
    rows, seen = [], set()
    for r in P.itertuples():
        k = sha(r.story); seen.add(r.id)
        cov = dict(x_label=int(r.judgement), n_chars=len(r.story), bestof=bool(pos.get(k, {}).get("bestof")),
                   log_score=_l1(_num(pc.at[r.id, "raw_score"])) if r.id in pc.index else None,
                   year=int(pd.Timestamp(int(float(pc.at[r.id, "created_utc"])), unit="s").year) if r.id in pc.index and pc.at[r.id, "created_utc"] else None)
        rows.append(dict(id=r.id, cls="stored" if r.id in EN else "drop:population_row_without_stored_scores", key=r.id, y=int(k in pos),
                         group=r.prompt_id, strat=r.prompt_id, cov=cov))
    M = pd.read_csv(W / "va_bank_v2/writingprompts_modeling_clean_reconstructed.csv.gz", dtype=str, keep_default_na=False)
    for r in M.itertuples():
        m = re.match(r"\APROMPT: (?P<p>.*?)\n\nSTORY: (?P<s>.*)\Z", r.text, re.S)
        rid = f"{r.prompt_id}_{sha(r.text)[:10]}"
        if rid in seen or m is None:
            continue
        seen.add(rid); y = int(sha(m["s"]) in pos)
        cls = "train" if split.get(r.prompt_id) == "train" else ("fresh" if split.get(r.prompt_id) in ("eval", "test") else "drop:prompt_without_split")
        row = dict(id=f"x_{rid}", cls=cls, y=y, group=r.prompt_id, strat=r.prompt_id,
                   cov=dict(x_label=int(r.judgement), n_chars=len(m["s"]), bestof=bool(pos.get(sha(m["s"]), {}).get("bestof")), log_score=None, year=None))
        if cls == "fresh":
            row["item"] = dict(prompt=m["p"], story=m["s"], text=r.text)     # rung2_score_bank_cw: prompt, story; dense text = the modelling text
        rows.append(row)
    return _finish(name, rows, dict(n_award_bodies=len(pos), note="fresh items need the cw_community port"))


# ------------------------------------------------------------------ P5 r/Jokes
def _jnorm():
    JD = REPO / "datasets/humor/reddit_jokes"
    import html, unicodedata
    return _E().names_from(JD / "build_removal_v2_normalized.py", ["INVIS", "MD", "norm"], extra={"html": html, "unicodedata": unicodedata})["norm"]


def build_removal_to_jokevotes(name):
    import pandas as pd
    norm = _jnorm(); JD = REPO / "datasets/humor/reddit_jokes/dense_standard_jokes_removal_v2/split"
    tr = set(pd.read_csv(JD / "train.csv", dtype=str, keep_default_na=False).text)
    ho = set(pd.concat([pd.read_csv(JD / f"{s}.csv", dtype=str, keep_default_na=False) for s in ("eval", "test")]).text)
    J = pd.read_csv(CL / "jokes_community/jokes_community_population.csv", dtype=str, keep_default_na=False); rows = []
    for r in J.itertuples():
        t = norm(r.text); cov = dict(year=int(pd.Timestamp(int(float(r.created_utc)), unit="s").year) if r.created_utc else None, n_chars=len(t))
        cls = "train" if t in tr else ("drop:in_removal_heldout_split" if t in ho else ("fresh" if t else "drop:empty"))
        row = dict(id=f"x_jk{r.id}", cls=cls, y=int(r.judgement), group=r.group, strat=r.group, cov=cov)
        if cls == "fresh":
            row["item"] = dict(text=t)                  # tasks2._jokes_removal: item = dict(text=norm(title + " " + body))
        rows.append(row)
    return _finish(name, rows, {})


def build_jokevotes_to_removal(name):
    import pandas as pd
    norm = _jnorm(); J = pd.read_csv(CL / "jokes_community/jokes_community_population.csv", dtype=str, keep_default_na=False)
    tr = {norm(t) for t in J[J.dense_split == "train"].text}; EN, _ = _npz_ids("jokes_community")
    ho = {norm(t): i for t, i in zip(J.text, J.id) if i in EN}
    rows = []
    for l in gzip.open(REPO / "datasets/humor/reddit_jokes/removal_cell/population_v2.jsonl.gz", "rt"):
        r = json.loads(l); ts = _num(r.get("created_utc"))
        mo = pd.Timestamp(int(ts), unit="s").strftime("%Y-%m") if ts else "unknown"
        row = dict(id=f"x_rm{r['row_id']}", y=int(r["judgement"]), group=mo, strat=mo,
                   cov=dict(year=int(mo[:4]) if ts else None, n_chars=len(r["text"]), source=r["source"]))
        t = r["text"]
        if not ts:
            row["cls"] = "drop:no_timestamp"
        elif t in tr:
            row["cls"] = "train"
        elif t in ho:
            row.update(cls="stored", key=ho[t])
        else:
            row["cls"] = "fresh"; row["item"] = dict(text=t, title="", body=t)    # rung2_score_bank_e1 jokes items: text (+ title, body)
        rows.append(row)
    return _finish(name, rows, dict(note="removed rows come from wayback captures, kept rows from the kept universe: source == Y"))


BUILD = {
    "verdict_to_citation": build_verdict_to_citation,
    "verdict_to_oral": build_verdict_to_oral,
    "verdict_to_bestpaper": lambda n: build_bestpaper(n, "peer_verdict"),
    "revealed_to_oral": build_revealed_to_oral,
    "revealed_to_bestpaper": lambda n: build_bestpaper(n, "peer_revealed"),
    "sovotes_to_accepted": build_sovotes_to_accepted,
    "sovotes_to_bounty": build_sovotes_to_bounty,
    "cosign_to_responded": lambda n: build_cosign_to(n, "responded"),
    "cosign_to_change": lambda n: build_cosign_to(n, "outcome"),
    "cosign_to_agree": lambda n: build_cosign_to(n, "agree"),
    "responded_to_cosign": build_responded_to_cosign,
    "msevotes_to_accepted": build_msevotes_to_accepted,
    "msevotes_to_bounty": build_msevotes_to_bounty,
    "wpvotes_to_award": build_wpvotes_to_award,
    "jokevotes_to_removal": build_jokevotes_to_removal,
    "removal_to_jokevotes": build_removal_to_jokevotes,
}


# ------------------------------------------------------------------ the table for the GPU runs
FIRST_POOL = {"jokes_community": ("rung2_e1_bank_scores_jokes.report.json", None), "mathse_vote_score": ("rung2_e1_bank_scores_mathse.report.json", None),
              "cw_community": ("rung2_bank_scores_cw.report.json", 129)}           # first-wave pool tasks: criteria counts of the rung2 banks


def prompts_per_item(x):
    """judge prompts one new item costs: X's base + mined criteria (the base block of a base_from task is judged once, by the sibling)"""
    rep = lambda t: json.loads((HERE / f"bank_scores_{t}__open.report.json").read_text())
    if x in FIRST_POOL:
        f, n = FIRST_POOL[x]; r = json.loads((HERE.parent / f).read_text())
        return (n, f"{n} (rung2 bank)") if n else (r["n_base"] + r["n_mined"], f"{r['n_base']}+{r['n_mined']} (rung2 E1 bank; +400 reference rows on the first x run)")
    r = rep(x)
    if x in SIBLING:                                 # the base block is judged once, under the sibling (or its base-only file)
        return r["n_base"] + r["n_mined"], f"{r['n_base']} base (judged under {SIBLING[x]}) + {r['n_mined']} mined"
    return r["n_base"] + r["n_mined"], f"{r['n_base']}+{r['n_mined']}"


def base_from(x):
    """the live spec's base_from (the registry is edited while this study is prepared), or None"""
    try:
        sys.path.insert(0, str(HERE)); import tasks2 as T2
        return T2.get(x)["spec"]().get("base_from") if x in T2.REG else None
    except Exception as e:                           # noqa: BLE001  (a spec that cannot be built on this box)
        return f"?({type(e).__name__})"


NOT_REGISTERED = {
    "jokes_community": "# NEEDS: add \"t2_xports\" to tasks2.GROUPS (registry entry written and checked: t2_xports.py)",
    "mathse_vote_score": "# BLOCKED: no registry entry; its frame does not load (closure/mathse_vote/cells.py: OOF length 16000 != population 11629)",
    "cw_community": "# BLOCKED: no registry entry (port not written: the F2 adapter is one 144-column round7 block; see the report)",
}


def commands(name):
    x = PAIRS[name]["x"]; fl = f"--sources x:{name} --tag x_{name}"
    if x in NOT_REGISTERED:
        return [NOT_REGISTERED[x], f"python score_bank_ext.py --task {x} {fl}", f"python dense_score_ext.py --task {x} {fl}", f"python3 select_ext.py --task {x} {fl}"]
    bf = base_from(x); pre = []
    if bf:
        import tasks2 as T2
        pre = [f"python score_bank_ext.py --task {bf} {fl}" if bf in T2.REG else
               f"# BLOCKED: {x} takes its base block from bank_scores_{bf}__x_{name}.npz, and no registry task writes it"]
    return pre + [f"python score_bank_ext.py --task {x} {fl}", f"python dense_score_ext.py --task {x} {fl}", f"python3 select_ext.py --task {x} {fl}"]


def table():
    man = json.loads((OUT / "manifest.json").read_text())
    print(f"{'item set':24s} {'X':16s} {'items':>6s} {'pos':>5s} {'stored':>6s} {'score':>6s} {'excl.train':>10s} {'prompts':>8s}  capped")
    for name in PAIRS:
        if name not in man:
            print(f"{name:24s} (not built)"); continue
        m = man[name]; f = m["final"]; ns = f["by_class"].get("frame", 0) + f["by_class"].get("fresh", 0)
        k, _ = prompts_per_item(m["x"]) if ns else (0, "")
        if m["x"] == "jokes_community" and ns:
            ns += 400                                    # no open tag for this task: its 400 reference rows are judged in the first x run
        print(f"{name:24s} {m['x']:16s} {f['n']:6d} {f['positives']:5d} {f['by_class'].get('stored', 0):6d} {ns:6d} {m['by_class'].get('train', 0):10d} "
              f"{ns * k:8d}  {m['cap']['capped']}")
    for name in PAIRS:
        if name in man and man[name]["final"]["by_class"].get("frame", 0) + man[name]["final"]["by_class"].get("fresh", 0):
            print(f"\n# {name}\n" + "\n".join(commands(name)))


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--build" in args:
        for n in [a for a in args if not a.startswith("--")] or list(BUILD):
            BUILD[n](n)
    if "--table" in args:
        table()
