#!/usr/bin/env python3
"""Pool extension, second wave (2026-11-11): Law & policy and Academia.

  nc_outcome     N&C: the agency made a rule change in response to the comment (expert majority label)
  nc_agree       N&C: the agency agreed with the comment (vs disagreed)
  peer_curation  ICLR accepted papers: oral / spotlight (1) vs poster (0)
  peer_revealed  ICLR papers: citation-percentile cell (label 1 = the higher-cited class)
  nc_cosign      N&C: at least one other submitter filed the same comment text
  peer_bestpaper best-paper / outstanding-paper award at the venue-year (32 CS venues; see _bestpaper)

nc_outcome and nc_agree are two more labels on the population of nc_responded: the same comment text
(raw, at most 4,000 characters), the same 27 V features, the same 198-criterion base bank and base
prompt. They reuse nc_responded's pool set and candidates, and the base judge scores already stored for
them (base_from="nc_responded"); only the label, the mined rounds (closure/maps_batch1) and the dense
adapter differ. Their reference rows are therefore the real items of pools_nc_responded.json that lie
in the task's held-out frame (the only human rows with stored base scores).

peer_curation and peer_revealed have their own pool sets (150 held-out rows each, a brief written
backwards from title + abstract). The generator writes "TITLE: ...\\n\\nABSTRACT: ..."; body() parses that
layout and renders the population format of the task (unparseable outputs are dropped):
  peer_curation  "TITLE: <title>\\n\\nABSTRACT: <abstract>"
  peer_revealed  "<title>\\n\\n<abstract>"

RENDERING QUIRK (peer_curation). The stored V block and base-bank block were computed on the text of
datasets/peer-review/vat_3y/union_toscore.jsonl, whose setdefault order is revealed -> curation ->
verdict. For 852 of the 1,571 held-out curation rows the title also occurs in revealed.jsonl, so the
judge and V saw the revealed record ("<Title>\\n\\n<abstract>", and for 585 of them a different
abstract version) instead of the population text. The mined rounds were scored on the population text
for every row (closure/peer_curation_ext/score_gemma_maps.py reads peer_curation_population.csv), and
the dense model reads the population text. Candidates are rendered in the population format. refs()
keeps only held-out rows whose judged text equals the population text (719 rows; 221 positive, .31,
against .25 on the whole frame; every one of the 398 held-out rows that occur only through revealed is
a negative), so the recomputed-against-stored check of V, the base bank and the mined rounds covers
exactly the path the candidates take. It does not cover the 852 rows whose stored V / base cells were
computed on the other rendering; those rows stay in the frame the articulated model is fitted on.
For peer_revealed the judged text equals the population text on every row.

Nothing of a judge prompt is retyped beyond the prompt template; constants, parsers and the truncation
length are read out of the original scorers (names_from, and the slice in main() for the inline
truncation). `python3 t2_lawacad.py --parity` rebuilds the prompts of 3 reference rows by executing the
original scorers' own prompt-building statements (taken from their main() by ast) and asserts that
they are byte-identical to spec()'s prompts, for the base bank and for every mined round.
"""
from __future__ import annotations

import ast, csv, gzip, json, os, re, sys, unicodedata
from pathlib import Path

import numpy as np

import tasks2 as T2

REG, GEN, POOLS = {}, {}, {}
NCV4 = T2.REPO / "datasets/notice-and-comment/v4"
VAT = T2.REPO / "datasets/peer-review/vat_3y"
NC_DIR = T2.CL / "maps_batch1"
PEER = {  # task -> (closure dir, mined rounds, population csv, dense adapter, registered held-out AUC)
    "peer_curation": ("peer_curation_ext", ("1", "2", "3", "4", "5"), "peer_curation_ext/peer_curation_population.csv",
                      "datasets/peer-review/vat_3y/dense_llama/curation/rm_out/best_model", .5936),
    "peer_revealed": ("peer_revealed", ("1", "2", "3", "4", "5"), "peer_revealed/peer_revealed_population.csv",
                      "datasets/peer-review/vat_3y/dense_llama/revealed/rm_out/best_model", .8842),
}
NC = {  # task -> (dense adapter, registered held-out AUC)
    "nc_outcome": ("datasets/notice-and-comment/v4/dense_llama/outcome/rm_out/best_model", .6238),
    "nc_agree": ("datasets/notice-and-comment/v4/dense_llama/agree/rm_out/best_model", .6034),
}


# ------------------------------------------------------------------ helpers
def _held(pop):
    import pandas as pd
    d = pd.read_csv(pop, dtype=str, keep_default_na=False)
    return d[d.dense_split.isin(["eval", "test"])]


def _main_stmts(path, starts):
    """statements of the original scorer's main() whose source text starts with one of `starts` (outermost first)"""
    src = Path(path).read_text(); tree = ast.parse(src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    out = {}
    for node in ast.walk(fn):
        if isinstance(node, ast.stmt):
            s = ast.get_source_segment(src, node) or ""
            for p in starts:
                if s.startswith(p) and p not in out:
                    out[p] = node
    missing = [p for p in starts if p not in out]
    assert not missing, f"{path}: main() has no statement starting with {missing}"
    return {p: compile(ast.Module([n], []), str(path), "exec") for p, n in out.items()}


def _trunc(path, var="f"):
    """the inline truncation of the original scorer: `<var> = <text>[:N]` in main() -> N"""
    fn = next(n for n in ast.parse(Path(path).read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "main")
    for node in ast.walk(fn):
        if (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == var
                and isinstance(node.value, ast.Subscript) and isinstance(node.value.slice, ast.Slice) and isinstance(node.value.slice.upper, ast.Constant)):
            return int(node.value.slice.upper.value)
    raise AssertionError(f"{path}: no `{var} = ...[:N]` in main()")


def _mined_spec(d_, task, rounds):
    """mined rounds of a closure/maps-style campaign: <task>_rN_species.json["selected"], routing, scores; prompt of its score_gemma_maps.py"""
    M = T2.E().names_from(d_ / "score_gemma_maps.py", ["PERSONA", "NUM", "MAXCHARS", "sys_prompt", "parse_tok"])
    sysm = M["sys_prompt"](*M["PERSONA"][task]); noun = M["PERSONA"][task][1]
    mined = T2.E().routed(d_, f"{task}_r%s", rounds, (f"{task}_r%s_species.json", "selected"), "blind_id")
    return mined, (lambda it, b: f"{sysm}\n\n{noun}:\n{it['text'][:M['MAXCHARS']]}\n\n{b}"), M["parse_tok"]


def _v_from(path):
    ns = T2.E().names_from(path, ["NUMTOK", "SENT_RE", "KW", "v_features", "V_NAMES"])
    return lambda items: np.array([[F[k] for k in ns["V_NAMES"]] for F in (ns["v_features"](it["text"]) for it in items)], float)


# ------------------------------------------------------------------ N&C: rule change made / agency agreed
def _nc(task):
    dense_dir, auc = NC[task]
    pop = NC_DIR / f"{task}_population.csv"

    def refs():
        """400 held-out rows of the task. The real items of the nc_responded pool set come first: they are the only human rows with
        base scores under the sibling task, so the recomputed-vs-stored base check runs on them (about 99 / 77 rows). The other
        reference rows carry no recomputed base block (score_bank_ext leaves NaN); their articulated score is the out-of-fold score
        on the stored bank in any case, and they make the normalisation and the dense check less noisy."""
        real = {r["id"]: r["text"] for p in T2.std_pools("nc_responded")() for r in p["real"]}
        allr = [dict(id=r.id, y=int(r.judgement), text=r.text) for r in _held(pop).itertuples()]
        rows = [r for r in allr if r["id"] in real]
        bad = [r["id"] for r in rows if real[r["id"]] != r["text"]]
        assert not bad, f"{task}: population text differs from the nc_responded pool text for {bad[:3]}"
        return rows + T2.pick(task, [r for r in allr if r["id"] not in real], n=T2.N_REF - len(rows))

    def spec():
        f = NCV4 / "score_va_gemma_nc.py"
        B = T2.E().names_from(f, ["SYS", "parse_tok"]); n = _trunc(f)
        mined, p_mined, parse_mined = _mined_spec(NC_DIR, task, ("1", "2"))
        return dict(base=T2.jl(NCV4 / "nc_rubrics.jsonl"), base_from="nc_responded", mined=mined,
                    p_base=lambda it, b: f"{B['SYS']}\n\nPUBLIC COMMENT:\n{it['text'][:n]}\n\n{b}",
                    p_mined=p_mined, parse_base=B["parse_tok"], parse_mined=parse_mined, max_model_len=4096)

    def body(p, raw):
        import gen_spec as G
        return G.clean("nc_responded", raw)          # exactly the body nc_responded scored (base scores are reused)

    return dict(domain="Law & policy", flip=False, pools=T2.std_pools("nc_responded"), cands=T2.std_cands("nc_responded"),
                body=body, item=lambda p, body: dict(text=body), refs=refs, spec=spec, v=_v_from(NCV4 / "aggregate_vat_nc.py"),
                frame=lambda: T2.fusion_frame(task), dense=(dense_dir, 1024, auc))


# ------------------------------------------------------------------ Academia: oral/spotlight pick, citation percentile
_RX_POP = {"peer_curation": re.compile(r"\ATITLE: (?P<t>[^\n]*)\n\nABSTRACT: (?P<a>.*)\Z", re.S),
           "peer_revealed": re.compile(r"\A(?P<t>[^\n]*)\n\n(?P<a>.*)\Z", re.S)}
_RENDER = {"peer_curation": lambda t, a: f"TITLE: {t}\n\nABSTRACT: {a}", "peer_revealed": lambda t, a: f"{t}\n\n{a}"}
_RX_TITLE = re.compile(r"\A[\s#*_>]*title[ *_]*:[ *_]*(?P<t>[^\n]*?)[ *_]*\n(?P<rest>.*)\Z", re.I | re.S)
_RX_ABS = re.compile(r"\A\s*[#*_>]*[ *_]*abstract[ *_]*(?::[ *_]*|[ *_]*\n)(?P<a>.*)\Z", re.I | re.S)
_RX_EXTRA = re.compile(r"^[\s#*_>]*(title|abstract|keywords?|notes?|tl;?dr)[ *_]*:", re.I | re.M)


def split_population(task, text):
    """population text -> (title, abstract), or None (title-only rows of peer_revealed)"""
    m = _RX_POP[task].match(text)
    return (m["t"], m["a"]) if m else None


def parse_generation(raw):
    """generator output in the layout "TITLE: <one line>\\n\\nABSTRACT: <text>" (markdown decoration tolerated) -> (title, abstract) or None"""
    t = (raw or "").replace("\r\n", "\n").strip()
    m = _RX_TITLE.match(t)
    if not m:
        return None
    title = m["t"].strip().strip('"').strip()
    m2 = _RX_ABS.match(m["rest"])
    if not m2:
        return None
    ab = m2["a"].strip()
    if not title or len(title) > 300 or len(ab) < 200 or _RX_EXTRA.search(ab):
        return None                                  # empty / runaway title, stub abstract, or a further labelled section
    return title, ab


def _peer(task):
    d_name, rounds, pop_rel, dense_dir, auc = PEER[task]; d_ = T2.CL / d_name; pop = T2.CL / pop_rel

    def judged():
        """ntitle -> the text the base judge and V saw (union_toscore.jsonl; first source wins: revealed, curation, verdict)"""
        return {r["ntitle"]: r["text"] for r in T2.jl(VAT / "union_toscore.jsonl")}

    def refs():
        """held-out rows whose judged text equals the population text (all rows for peer_revealed, 719 of 1,571 for peer_curation)"""
        U = judged()
        rows = [dict(id=r.id, y=int(r.judgement), text=r.text) for r in _held(pop).itertuples() if U.get(r.id) == r.text]
        return T2.pick(task, rows)

    def spec():
        f = VAT / "score_va_gemma_3y.py"
        B = T2.E().names_from(f, ["SYS", "parse_tok"]); n = _trunc(f)
        mined, p_mined, parse_mined = _mined_spec(d_, task, rounds)
        return dict(base=T2.jl(VAT / "rubrics_peer154.jsonl"), mined=mined,
                    p_base=lambda it, b: f"{B['SYS']}\n\nABSTRACT:\n{it['text'][:n]}\n\n{b}",
                    p_mined=p_mined, parse_base=B["parse_tok"], parse_mined=parse_mined, max_model_len=4096)

    def body(p, raw):
        import gen_spec as G                         # aops_curation's clean = the repair of LaTeX commands a JSON reply turned into control characters
        ta = parse_generation(G.clean("aops_curation", raw))
        return _RENDER[task](*ta) if ta else ""

    return dict(domain="Academia", flip=False, pools=T2.std_pools(task), cands=T2.std_cands(task),
                body=body, item=lambda p, body: dict(text=body), refs=refs, spec=spec, v=_v_from(VAT / "score_va_gemma_3y.py"),
                frame=lambda: T2.fusion_frame(task), dense=(dense_dir, 1024, auc))


def _peer_pools(task):
    def f():
        rows = []
        for r in _held(T2.CL / PEER[task][2]).itertuples():
            ta = split_population(task, r.text)
            if ta is None or len(ta[1]) < 500:       # as peer_verdict: abstracts of at least 500 characters (drops title-only rows)
                continue
            rows.append(dict(pool_id=f"{task}_{r.i}", row_id=r.id, source=r.text, n_words=len(ta[1].split()), prompt=None))
        return dict(prompt_is="brief written backwards from the human title + abstract (the brief does not carry the title's wording)",
                    pools=T2.pick_pools(task, rows))
    return f


PEER_BRIEF = (
    "Each item below is the title and abstract of a machine-learning research paper. For each item, write the BRIEF an author would "
    "have in hand before writing the title and the abstract: notes on the paper, not the abstract itself.\n\n"
    "The brief must contain: the research area and the specific problem; why prior approaches fall short, if the abstract says so; "
    "what the paper does (method, model, dataset, theory or analysis), with its named components; the experiments or evidence, with "
    "every concrete result, number, benchmark and comparison the abstract reports; the claimed contributions; any stated limitations "
    "or released artifacts; and the target length given with the item.\n\n"
    "Rules: neutral note form (short bullet lines), in your own words. Do not copy phrases or sentences from the title or the abstract. "
    "Do not reuse the title's wording and do not suggest a title (the names of methods, models and datasets may be kept). Do not "
    "reproduce the abstract's opening, its ordering of points, or its framing, and do not describe its style or quality. Do not add "
    "content that is not in the title or the abstract. The brief should be shorter than the abstract where possible.")


def _brief_input(task):
    def f(p):
        t, a = split_population(task, p["source"])
        return f"TARGET LENGTH: about {p['n_words']} words for the abstract\n\nTITLE:\n{t}\n\nABSTRACT:\n{a}"
    return f


PEER_BASE = ("Write the title and the abstract of the research paper described by the notes below, as they would appear on the submitted "
             "paper. Use the content in the notes and do not invent new results. Output only the title and the abstract, in exactly this "
             "layout:\nTITLE: <the title, on one line>\n\nABSTRACT: <the abstract>\nNo other heading, no commentary.")
PEER_PERSONA = {"human": "You are a real human researcher and an author of this paper - write like a human, not like an AI. ",
                "veryhuman": "You are a very human researcher with an idiosyncratic voice and small imperfections, writing the title and abstract the way one specific author would. Do not write like an AI. ",
                "casual": "You are a graduate student writing the title and abstract quickly on the night of the submission deadline. ",
                "literary": "You are an experienced senior researcher writing a careful, polished title and a well-structured abstract. "}

for _t in NC:
    REG[_t] = (lambda t=_t: _nc(t))


# ------------------------------------------------------------------ N&C: comment co-signing (2026-11-15)
COS = T2.REPO / "datasets/notice-and-comment/cosigning"
COS_DENSE = "datasets/notice-and-comment/cosigning/dense_llama/cosign"


def _cosign():
    """Comment co-signing: label 1 = at least one other submitter filed the same text in the docket
    (datasets/notice-and-comment/cosigning/build_cosign_y.py; 342 of 9,520). The same comment text (raw, at most 4,000 characters),
    27 V features and 198-criterion base bank as nc_responded: methods/taste_decomposition/nc_cosigning_layer1.py attaches the new
    label to the stored scores, and no mining campaign ran. So nothing is judged again: candidates take nc_responded's base scores.

    Pool set = nc_responded's, restricted to the prompts whose source comment is held out by the co-signing dense model. Its split
    is its own (81 of the 150 source comments are in its training split), which leaves 69 prompts.
    Positives are rare, so the articulated model is fitted on the whole population by grouped folds (as in the task's ledger) and
    every held-out row is a reference row (1,903 rows, 68 positive). The dense score is the mean of the three seeds of record
    (pooled held-out AUC .8016; single seeds .785, .805, .781)."""
    memo = {}

    def data():
        if not memo:
            sys.path.insert(0, str(T2.TD)); sys.path.insert(0, str(NCV4))
            import nc_layer1_stack as L
            X_m, _, _, a_names = L.load_shard_scores(L.MATCHED_SHARDS); X_u = L.load_shard_scores([str(L.UNMATCHED_NPZ)])[0]
            A = dict(X_u); A.update(X_m)             # matched wins on overlap, as in nc_cosigning_layer1.load_population
            units = [u for u in (json.loads(l) for l in open(COS / "cosign_population.jsonl")) if u["doc_id"] in A]
            memo.update(units=units, A=A, a_names=[str(n) for n in a_names])
        return memo

    held = lambda: [u for u in data()["units"] if u["split"] in ("eval", "test")]

    def pools():
        h = {u["doc_id"] for u in held()}
        return [p for p in T2.std_pools("nc_responded")() if p["pool_id"] in h]

    def refs():
        real = {r["id"]: r["text"] for p in T2.std_pools("nc_responded")() for r in p["real"]}
        rows = [dict(id=u["doc_id"], y=int(u["y_cosign"]), text=u["text"]) for u in held()]
        bad = [r["id"] for r in rows if r["id"] in real and real[r["id"]] != r["text"]]
        assert not bad, f"nc_cosign: population text differs from the nc_responded pool text for {bad[:3]}"
        return rows

    def frame():
        d = data(); v = _v_from(NCV4 / "aggregate_vat_nc.py")
        V = v([dict(text=u["text"]) for u in d["units"]])
        return dict(ids=[u["doc_id"] for u in d["units"]], y=np.array([int(u["y_cosign"]) for u in d["units"]]), groups=np.array([u["docket"] for u in d["units"]]),
                    bank=np.column_stack([V, np.array([d["A"][u["doc_id"]] for u in d["units"]], float)]),
                    blocks=[("V", V.shape[1]), ("A_base", len(d["a_names"]))], family="impute_perfold", a_names=d["a_names"])

    def spec():
        f = NCV4 / "score_va_gemma_nc.py"
        B = T2.E().names_from(f, ["SYS", "parse_tok"]); n = _trunc(f)
        return dict(base=T2.jl(NCV4 / "nc_rubrics.jsonl"), base_from="nc_responded", mined=[], p_mined=None, parse_mined=None,
                    p_base=lambda it, b: f"{B['SYS']}\n\nPUBLIC COMMENT:\n{it['text'][:n]}\n\n{b}", parse_base=B["parse_tok"], max_model_len=4096)

    def body(p, raw):
        import gen_spec as G
        return G.clean("nc_responded", raw)          # exactly the body nc_responded scored (base scores are reused)

    return dict(domain="Law & policy", flip=False, pools=pools, cands=T2.std_cands("nc_responded"), body=body, item=lambda p, body: dict(text=body),
                refs=refs, spec=spec, v=_v_from(NCV4 / "aggregate_vat_nc.py"), frame=frame,
                dense=([f"{COS_DENSE}/rm_out_seed{s}/best_model" for s in (42, 1, 2)], 1024, .8016))


REG["nc_cosign"] = _cosign
for _t in PEER:
    REG[_t] = (lambda t=_t: _peer(t))
    GEN[_t] = dict(base=PEER_BASE, persona=PEER_PERSONA, maxtok=650, user=lambda p: f"BRIEF:\n{p['brief']}",
                   brief=dict(instruction=PEER_BRIEF, input=_brief_input(_t)))
    POOLS[_t] = _peer_pools(_t)


# ------------------------------------------------------------------ Academia: best-paper awards (2026-11-15)
BP = T2.REPO / "datasets/peer-review/best_papers"
BP_POP = BP / "va/bestpaper_population.csv.gz"
BP_BANK = os.environ.get("BESTPAPER_BANK_DIR", "datasets/peer-review/best_papers/va/bank_gemma4")   # relative to the repo; the env var is for CPU layout tests
BP_RUNS = [f"datasets/peer-review/best_papers/dense_standard/rm_out_seed{s}_retrain20261115" for s in (42, 1, 2)]
_BP_RENDER = ("title = norm_pres(", "abs_n = norm_pres(", "text = (title")      # build_dataset.py main(): the population rendering


def _rank_auc(y, s):
    """Mann-Whitney AUC with average ranks for ties (numpy only: the registry is also built in the judge's environment)"""
    y = np.asarray(y, int); s = np.asarray(s, float)
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    r = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]; n1 = int(y.sum()); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _bestpaper():
    """Best-paper awards: label 1 = the paper received a best-paper or outstanding-paper award at its venue-year
    (datasets/peer-review/best_papers, v2 build: DBLP venue-year membership + Semantic Scholar abstracts; 32 CS venues, 1996-2025,
    605 venue-years). Text = "<title>\\n\\n<abstract>", presentation-normalized by v2_build/build_dataset.py; negatives = up to 40
    stably sampled non-award papers of the same venue-year with an abstract. Split = md5(dblp_key) % 10 (train 9,365 / 805 positive,
    eval 1,170 / 82, test 1,078 / 73). Group = venue-year.

    A (judge): the 154-criterion peer bank under the prompt, truncation and parser of vat_3y/score_va_gemma_3y.py, on a population of
    every held-out row, every training positive and 2 same-venue-year training negatives per positive (4,440 rows, 960 positive;
    va/build_bestpaper_inputs.py, va/score_bestpaper_bank.py). V = that scorer's 17 features. No mining campaign.
    Articulated model: fitted on ALL judged rows by grouped 5-fold cross-fitting on venue-year (as nc_cosign for rare positives):
    held-out rows alone give 155 positives for 171 columns (about 124 per training fold, and the boosting's early-stopping split sees
    about 12); the judged rows give 960. The training-split rows are a case-control sample matched within venue-year, so they add
    within-venue-year contrast, which is what a within-prompt pick uses. Reference rows = all 2,248 held-out rows (natural prevalence;
    the normalisation of both axes and the dense check); each keeps its out-of-fold score.
    T: Llama-3.1-8B LoRA, recipe of record unchanged (no class weighting, as nc_cosign), seeds 42, 1, 2; dense score = their mean
    probability; registered AUC = that mean on eval + test pooled, read from the eval pass's preds (dense_standard/run_bestpaper_dense.sh).

    Prompts and candidates = peer_curation's (ICLR accepted papers, brief written backwards from title + abstract). None of its 150
    source papers is a row of this task (ICLR is not one of the 32 venues), so all 150 pools remain. body() parses the generation
    and renders it with build_dataset.py's own statements (norm_pres on title and abstract, joined by a blank line), i.e. exactly as
    this task's rows. NO base_from: the judge prompt is the same function of the text under both tasks, but the texts differ for every
    candidate (peer_curation stored "TITLE: <t>\\n\\nABSTRACT: <a>" without normalization: 0 of 2,096 parsed candidates byte-identical;
    `python3 t2_lawacad.py --bestpaper-reuse`), so candidates and reference rows are judged afresh by score_bank_ext."""
    memo = {}

    def pop():
        if "rows" not in memo:
            with gzip.open(BP_POP, "rt", newline="") as f:
                memo["rows"] = list(csv.DictReader(f))
        return memo["rows"]

    held = lambda: [r for r in pop() if r["split"] in ("eval", "test")]

    def render(title_raw, abstract):
        if "render" not in memo:
            f = BP / "v2_build/build_dataset.py"
            memo["render"] = (T2.E().names_from(f, ["norm_pres"], extra={"unicodedata": unicodedata})["norm_pres"], _main_stmts(f, _BP_RENDER))
        norm, st = memo["render"]; ns = dict(norm_pres=norm, title_raw=title_raw, abstract=abstract)
        for k in _BP_RENDER:
            exec(st[k], ns)
        return ns["text"]

    def pools():
        nt = lambda s: re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
        with gzip.open(BP / "built/best_papers_v2_train.csv.gz", "rt", newline="") as f:
            tr = {nt(r["title"]) for r in csv.DictReader(f)}
        return [p for p in T2.std_pools("peer_curation")() if nt(split_population("peer_curation", p["source"])[0]) not in tr]

    def refs():
        return [dict(id=r["id"], y=int(r["label"]), text=r["text"]) for r in held()]

    def frame():
        rows = pop(); ids = [r["id"] for r in rows]
        fr = T2.shard_frame(BP_BANK, "best_papers_v2", "award", ids)
        assert fr["ids"] == ids and list(fr["y"]) == [int(r["label"]) for r in rows] and list(fr["groups"]) == [r["group"] for r in rows], \
            "stored bank does not hold the population rows, labels and groups in order"
        return fr

    def spec():
        f = VAT / "score_va_gemma_3y.py"
        B = T2.E().names_from(f, ["SYS", "parse_tok"]); n = _trunc(f)
        return dict(base=[m for m in T2.jl(VAT / "rubrics_peer154.jsonl") if m.get("name")], mined=[], p_mined=None, parse_mined=None,
                    p_base=lambda it, b: f"{B['SYS']}\n\nABSTRACT:\n{it['text'][:n]}\n\n{b}", parse_base=B["parse_tok"], max_model_len=4096)

    def body(p, raw):
        import gen_spec as G                         # as peer_curation: repair of control characters, then the TITLE/ABSTRACT parse
        ta = parse_generation(G.clean("aops_curation", raw))
        return render(*ta) if ta else ""

    def registered_auc():
        P, Y = [], None
        for run in BP_RUNS:
            fs = [T2.REPO / run / f"preds_{s}.csv" for s in ("eval", "test")]
            if not all(f.exists() for f in fs):
                print(f"[peer_bestpaper] no eval-pass preds under {run}: registered dense AUC = nan (run dense_standard/run_bestpaper_dense.sh)", file=sys.stderr)
                return float("nan")
            d = [r for f in fs for r in csv.DictReader(open(f))]; y = [int(r["judgement"]) for r in d]
            assert Y is None or y == Y, f"{run}: preds rows differ from the other seeds'"
            Y = y; P.append([float(r["prob"]) for r in d])
        assert Y == [int(r["label"]) for r in held()], "preds rows are not the held-out rows in split order"
        return round(_rank_auc(Y, np.mean(P, axis=0)), 4)

    return dict(domain="Academia", flip=False, pools=pools, cands=T2.std_cands("peer_curation"), body=body, item=lambda p, body: dict(text=body),
                refs=refs, spec=spec, v=_v_from(VAT / "score_va_gemma_3y.py"), frame=frame,
                dense=([f"{r}/best_model" for r in BP_RUNS], 1024, registered_auc()))


REG["peer_bestpaper"] = _bestpaper


def bestpaper_reuse(sources=("qwen14b", "phi4", "codex")):
    """is base_from="peer_curation" valid? (i) same prompt for the same text under both tasks; (ii) same text for the same candidate"""
    A, C = T2.get("peer_bestpaper"), T2.get("peer_curation"); sa, sc = A["spec"](), C["spec"]()
    bb = [T2.E().BLOCK_D(m) for m in sa["base"]]
    assert [m["name"] for m in sa["base"]] == [m["name"] for m in sc["base"]] and bb == [T2.E().BLOCK_D(m) for m in sc["base"]]
    texts = [r["text"] for r in A["refs"]()[:3]] + [r["text"] for r in C["refs"]()[:3]]
    assert all(sa["p_base"](dict(text=t), b) == sc["p_base"](dict(text=t), b) for t in texts for b in bb)
    pa, pc = {p["pool_id"]: p for p in A["pools"]()}, {p["pool_id"]: p for p in C["pools"]()}
    n = same = 0
    for r in C["cands"](list(sources)):
        if r["pool_id"] not in pa:
            continue
        ta, tc = A["body"](pa[r["pool_id"]], r["text"]), C["body"](pc[r["pool_id"]], r["text"])
        if ta and tc:
            n += 1; same += ta == tc
    print(f"[bestpaper-reuse] same text -> byte-identical prompt under both tasks: yes ({len(texts)} texts x {len(bb)} criteria); "
          f"pools kept {len(pa)} of {len(pc)}; candidates whose text is identical under both tasks: {same} of {n}"
          f" -> base_from='peer_curation' is {'valid' if same == n else 'NOT valid'}", flush=True)
    return same, n


# ------------------------------------------------------------------ prompt parity against the original scorers
BASE_SCORER = {"nc_outcome": NCV4 / "score_va_gemma_nc.py", "nc_agree": NCV4 / "score_va_gemma_nc.py",
               "peer_curation": VAT / "score_va_gemma_3y.py", "peer_revealed": VAT / "score_va_gemma_3y.py", "peer_bestpaper": VAT / "score_va_gemma_3y.py"}
MINED_DIR = {"nc_outcome": NC_DIR, "nc_agree": NC_DIR, "peer_curation": T2.CL / "peer_curation_ext", "peer_revealed": T2.CL / "peer_revealed"}


def parity(task, n_rows=3):
    """rebuild the prompts of n_rows reference rows with the original scorers' own statements; assert byte equality with spec()"""
    T = T2.get(task); sp = T["spec"](); refs = T["refs"]()[:n_rows]; E_ = T2.E()
    f = BASE_SCORER[task]
    if task.startswith("nc_"):
        st = _main_stmts(f, ["blocks = [", "for r in rows:"]); ns = dict(E_.names_from(f, ["SYS"]), rubrics=sp["base"])
    else:
        st = _main_stmts(f, ["blocks=[", "for r in rows:"]); ns = dict(E_.names_from(f, ["SYS", "metric_block"]), metrics=sp["base"])
    exec(st[next(k for k in st if k.startswith("blocks"))], ns)
    bb = sp.get("bb") or [E_.BLOCK_D(m) for m in sp["base"]]
    assert ns["blocks"] == bb, f"{task}: base criterion blocks differ"
    ns.update(rows=[dict(text=r["text"]) for r in refs], blocks=bb, convs=[]); exec(st["for r in rows:"], ns)
    mine = [sp["p_base"](r, b) for r in refs for b in bb]
    orig = [c[0]["content"] for c in ns["convs"]]
    assert orig == mine, f"{task}: base prompts differ"
    nb = len(mine)
    nm = 0
    if sp["mined"]:                                  # tasks without a mining campaign (peer_bestpaper) stop at the base bank
        g = MINED_DIR[task] / "score_gemma_maps.py"
        st = _main_stmts(g, ["SYS = sys_prompt(", "blocks = [", "for t in all_texts:"])
        M = E_.names_from(g, ["PERSONA", "MAXCHARS", "sys_prompt"]); persona, noun = M["PERSONA"][task]
    for r in sorted({c["round"] for c in sp["mined"]}, key=int):
        cs = [c for c in sp["mined"] if c["round"] == r]
        ns = dict(M, j=dict(persona=persona, noun=noun), crits=[dict(id=c["blind_id"], name=c["name"], instruction=c["instruction"]) for c in cs])
        exec(st["SYS = sys_prompt("], ns); exec(st["blocks = ["], ns)
        assert ns["blocks"] == [E_.BLOCK_I(c) for c in cs], f"{task} round {r}: mined criterion blocks differ"
        ns.update(all_texts=[r_["text"] for r_ in refs], convs=[]); exec(st["for t in all_texts:"], ns)
        orig = [c[0]["content"] for c in ns["convs"]]; mine = [sp["p_mined"](r_, b) for r_ in refs for b in ns["blocks"]]
        assert orig == mine, f"{task} round {r}: mined prompts differ"
        nm += len(mine)
    print(f"[parity] {task}: {nb} base prompts ({len(bb)} criteria) and {nm} mined prompts ({len(sp['mined'])} criteria, rounds "
          f"{sorted({c['round'] for c in sp['mined']}, key=int)}) of {len(refs)} reference rows are byte-identical to the original scorers'", flush=True)


def screen_briefs(task, n=4):
    """after the Codex brief pass: pools whose brief repeats a run of >= n consecutive words of the human title"""
    W = lambda s: re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", s.lower())
    f = T2.HERE / f"briefs_{task}.jsonl"; B = {j["id"]: j["output"] for j in T2.jl(f)} if f.exists() else {}
    hits = []
    for p in json.load(open(T2.HERE / f"pools_{task}.json"))["pools"]:
        if p["pool_id"] not in B:
            continue
        t, b = W(split_population(task, p["source"])[0]), " " + " ".join(W(B[p["pool_id"]])) + " "
        run = max([k for k in range(n, len(t) + 1) for i in range(len(t) - k + 1) if f" {' '.join(t[i:i + k])} " in b] or [0])
        if run:
            hits.append((p["pool_id"], run))
    print(f"[briefs] {task}: {len(B)} briefs, {len(hits)} repeat >= {n} consecutive title words {hits[:10]}")
    return hits


if __name__ == "__main__":
    if "--parity" in sys.argv:
        for t in [a for a in sys.argv[1:] if not a.startswith("--")] or list(REG):
            parity(t)
    if "--bestpaper-reuse" in sys.argv:
        bestpaper_reuse()
    if "--screen-briefs" in sys.argv:
        for t in [a for a in sys.argv[1:] if not a.startswith("--")] or list(PEER):
            screen_briefs(t)
