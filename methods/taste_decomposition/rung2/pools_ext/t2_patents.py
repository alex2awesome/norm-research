#!/usr/bin/env python3
"""Pool extension, second wave: patents, examiner outcome (2026-11-15).

  patent_outcome   USPTO examiner outcome of an application: label 1 = granted, 0 = abandoned; scored text = claim 1 of the
                   application as published before any examiner action                                  pool set "patent_outcome"

Why this is not the withdrawn row. The paper's "Patent application granted" row (59,937 claim rows, 21,447 applications) was
withdrawn because the prior-art candidate set every model read (eight retrieved passages per claim) carried the examiner's cited
reference for positives only (99.66% of positives, 0% of negatives; has_gold alone .998); its label was the claim-level
rejection and the claim's printed position alone scored .75. Its dense models read claim + references (eval .797 / test .839,
3 seeds); the claim-only rebuild (datasets/patents/v3_claimonly, text-only model, references dropped) still reads .719 / .783 with the claim
position channel in the text. This task uses the application-level Cohort A of the paper (579,084 rows, never modelled by an
honest dense model), keeps applications whose published text provably predates every examiner action, and scores claim 1 only:
no reference, no examiner citation, no rejection flag, no claim number in any text.

Population, label, split: datasets/patents/patent_outcome/va/build_patent_outcome_inputs.py (60,000 applications, 30,000
granted; balanced exactly within (CPC section x filing year); groups = applications sharing a normalized abstract; split =
sha256 of the group: train 48,065 / eval 6,047 / test 5,888). Class alone, filing year alone: AUC .500 in the population, .492
and .495 held-out from train rates; claim length alone .530; a hashing TF-IDF + logistic baseline on claim 1 .618 held-out.
  A (judge)   the claim-only patent-examiner bank (closure/patents_claimonly/score_gemma_maps.py with
              patents_claimonly_r0_species.json: 30 criteria from datasets/patents/online-rubrics, 0-10 / NA token, persona
              "an experienced patent examiner", item noun CLAIM ELEMENT, bank_trunc at 5,000 characters, max_model_len 4096),
              re-judged on the held-out rows (eval + test, 11,935) by va/score_patent_outcome_bank.py (the scorer of record:
              one offline vLLM batch job writing shards). PERSONA, sys_prompt, bank_trunc and parse_tok are read here by name.
  V           build_patents_v3_claimonly.feats (8 text-derived claim features of the claim-only V block), read by name.
  T (dense)   Llama-3.1-8B LoRA, recipe of record (pools_ext/run_dense_train.sh), seeds 42, 1, 2, no class weighting,
              text = "CLAIM ELEMENT:\\n" + claim (dense_text of the builder, the layout of the claim-only rebuild's text-only data), max_length 512 (WINDOW);
              the dense score = the mean probability of the seeds; registered AUC = that mean on eval + test pooled, read from
              the eval pass's preds (nan until dense_standard/run_patent_outcome_dense.sh has run).
  frame       the 11,935 judged held-out rows, [V 8 | A 30] as stored, family impute_perfold, grouped 5-fold cross-fitting
              (select_ext). Reference rows = 400 held-out rows (T2.pick).

Candidates. Natural prompt = the application's title (PatentsView application_title) and abstract (as published, normalized
like the claims) of 150 held-out applications (T2.pick_pools order). A generator writes claim 1 of that application. body()
removes Markdown bold and code fences, a leading "Claim 1:" / "1." label or a one-line preface ("Here is ..."), keeps the
first claim when the reply goes on with claim 2 or a note, normalizes it with the builder's norm (the storage rule of the human
claims), and drops a reply shorter than MIN_CHARS, one that refers to another claim, or one that does not end with a period
(99.3% of the human claims end with one; a reply cut at maxtok does not).

  python3 t2_patents.py --parity        judge-prompt parity (scorer of record and the claim-only scorer's own statements), V, norm
  python3 t2_patents.py --check-dense   dense text of every population row == dense_standard/data.csv; refs carry it
  python3 t2_patents.py --body-demo     body() on synthetic generations
  PATENTS_BANK_DIR=<dir> python3 t2_patents.py --frame    frame() on a stored bank (a --fake-judge layout bank for CPU tests)
  python3 t2_patents.py --leak-screen   stored bank (best column, logistic A and V+A, grouped 5-fold) and dense eval pass: fails above .85
"""
from __future__ import annotations

import ast, csv, gzip, json, os, re, sys
from pathlib import Path

import numpy as np

import tasks2 as T2

REPO, HERE = T2.REPO, T2.HERE
TASK = POOLSET = "patent_outcome"
PO = REPO / "datasets/patents/patent_outcome"
POP = PO / "va/patent_outcome_population.csv.gz"
SCORER = PO / "va/score_patent_outcome_bank.py"                          # the task's scorer of record
BUILDER = PO / "va/build_patent_outcome_inputs.py"                       # norm, dense_text, MIN_CHARS, DEP_REF
MAPS = T2.CL / "patents_claimonly/score_gemma_maps.py"                   # the claim-only bank's scorer (prompt, parser, truncation)
SPECIES = T2.CL / "patents_claimonly/patents_claimonly_r0_species.json"  # its 30 criteria
CO_POP = T2.CL / "patents_claimonly/patents_claimonly_population.csv"    # its population (parity on its own rows)
V3 = REPO / "datasets/patents/build_patents_v3_claimonly.py"             # feats
DDIR = "datasets/patents/patent_outcome/dense_standard"; SPLIT = DDIR + "/split"
BANK = os.environ.get("PATENTS_BANK_DIR", "datasets/patents/patent_outcome/va/bank_gemma4")   # relative to the repo; the env var is for CPU layout tests
_SEEDS = tuple(int(s) for s in __import__("os").environ.get("T2_DENSE_SEEDS", "42").replace(",", " ").split())   # 2026-11-16: seed 42 only (the single-seed model most tasks use); T2_DENSE_SEEDS="42 1 2" restores the 3-seed mean
RUNS = [f"{DDIR}/rm_out_seed{s}_retrain20261115" for s in _SEEDS]
WINDOW = 512                                                             # dense max_length, training and scoring (set 2026-11-15: claim 1 has a median of 124
                                                                         # Llama tokens, 99th percentile 529; 1.1% of claims exceed 512, 0.25% exceed 1,024; the trainer pads to max_length)

REG, GEN, POOLS = {}, {}, {}
_C = {}
csv.field_size_limit(10 ** 9)


def _once(key, f):
    if key not in _C:
        _C[key] = f()
    return _C[key]


def _S():
    """constants of the scorer of record"""
    return _once("S", lambda: T2.E().names_from(SCORER, ["NAME", "YKEY", "PERSONA_KEY", "JUDGE_SPLITS"]))


def _B():
    """the builder's storage rule and dense rendering"""
    return _once("B", lambda: T2.E().names_from(BUILDER, ["DENSE_HEAD", "MIN_CHARS", "WS", "DEP_REF", "norm", "dense_text"]))


def _pop():
    def load():
        with gzip.open(POP, "rt", newline="") as f:
            return list(csv.DictReader(f))
    return _once("pop", load)


def _judged():
    """the rows the scorer of record judged: population rows of JUDGE_SPLITS, file order"""
    sp = _S()["JUDGE_SPLITS"]
    return [r for r in _pop() if r["split"] in sp]


def _held_rows():
    """held-out rows (dense split eval + test, split order): population fields + the stored dense text"""
    def load():
        pop = {r["id"]: r for r in _pop()}; out = []
        for r in T2.held_rows(SPLIT).itertuples():
            p = pop[r.id]
            assert p["group"] == r.group and p["label"] == r.judgement and p["split"] in ("eval", "test"), r.id
            out.append(dict(id=r.id, y=int(r.judgement), group=r.group, title=p["title"], abstract=p["abstract"], claim=p["claim"], text=r.text))
        return out
    return _once("held", load)


def _maps():
    return _once("maps", lambda: T2.E().names_from(MAPS, ["PERSONA", "TRUNC_SRC", "TRUNC_HEAD", "TRUNC_TAIL", "TRUNC_MARK", "bank_trunc", "NUM",
                                                          "sys_prompt", "parse_tok"]))


def _max_model_len():
    A = T2.E().names_from(SCORER, ["fn_node", "arg_default"], extra={"ast": ast, "Path": Path})
    return int(A["arg_default"](MAPS, "--max-model-len"))


def _criteria():
    return [dict(blind_id=c["blind_id"], name=c["name"], instruction=c["instruction"]) for c in json.loads(SPECIES.read_text())["selected"]]


# ------------------------------------------------------------------ candidates -> population storage
FENCE = re.compile(r"^\s*```[^\n]*$", re.M)
BOLD = re.compile(r"\*\*(?=\S)([^*\n]+?)(?<=\S)\*\*")                   # Markdown bold; underscores are left alone (deposit blanks "PTA-____")
LEAD = re.compile(r"\A(?:(?:here is|here's|below is|sure)[^\n]*\n+)?\s*(?:(?:what is claimed is|we claim|i claim|claims?)\s*:\s*)?"
                  r"(?:(?:independent\s+)?claim\s*1\s*[:.)-]?\s*|1\s*[.):-]\s+)?", re.I)
NEXT = re.compile(r"\n\s*(?:claim\s*)?(?:[2-9]|[1-9]\d)\s*[.):-]\s+(?=(?:The|A|An|In|Use|Method|Apparatus|System|Device)\b)")
TAIL = re.compile(r"\n\s*\n\s*(?:notes?\b|explanation\b|this claim\b|---)", re.I)


def body(p, raw):
    """a generation as the population stores a claim 1: first claim only, the builder's norm; "" drops it"""
    B = _B()
    t = BOLD.sub(r"\1", (raw or "").replace("\r\n", "\n"))
    t = FENCE.sub("", t).strip()
    t = LEAD.sub("", t, count=1)
    m = NEXT.search(t); t = t[:m.start()] if m else t
    m = TAIL.search(t); t = t[:m.start()] if m else t
    c = B["norm"](t)
    if len(c) < B["MIN_CHARS"] or B["DEP_REF"].search(c) or not c.endswith("."):
        return ""
    return c


def item(p, body_):
    return dict(claim=body_, text=_B()["dense_text"](body_))


def _v(items):
    F = _once("v3", lambda: T2.E().names_from(V3, ["DEP", "feats"])); f = F["feats"]
    names = list(f("x", float("nan")).keys())
    return np.array([[f(it["claim"], float("nan"))[k] for k in names] for it in items], float)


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
            print(f"[patent_outcome] no eval-pass preds under {run}: registered dense AUC = nan (run dense_standard/run_patent_outcome_dense.sh)", file=sys.stderr)
            return float("nan")
        d = [r for f in fs for r in csv.DictReader(open(f))]; y = [int(r["judgement"]) for r in d]
        assert Y is None or y == Y, f"{run}: preds rows differ from the other seeds'"
        Y = y; P.append([float(r["prob"]) for r in d])
    assert Y == [r["y"] for r in _held_rows()], "preds rows are not the held-out rows in split order"
    return round(_rank_auc(Y, np.mean(P, axis=0)), 4)


def _patent_outcome():
    def spec():
        M = _maps(); persona, noun = M["PERSONA"][_S()["PERSONA_KEY"]]; sysm = M["sys_prompt"](persona, noun); trunc = M["bank_trunc"]
        base = _criteria()
        return dict(base=base, bb=[T2.E().BLOCK_I(c) for c in base], mined=[], p_mined=None, parse_mined=None, parse_base=M["parse_tok"],
                    max_model_len=_max_model_len(), p_base=lambda it, b: f"{sysm}\n\n{noun}:\n{trunc(it['claim'])}\n\n{b}")

    def refs():
        keep = ("id", "y", "title", "abstract", "claim", "text")
        return [{k: r[k] for k in keep} for r in T2.pick(TASK, _held_rows())]

    def frame():
        S = _S(); rows = _judged(); ids = [r["id"] for r in rows]
        fr = T2.shard_frame(BANK, S["NAME"], S["YKEY"], ids)
        assert fr["ids"] == ids and list(fr["y"]) == [int(r["label"]) for r in rows] and list(fr["groups"]) == [r["group"] for r in rows], \
            "stored bank does not hold the judged rows, labels and groups in order"
        return fr

    return dict(domain="Law & policy", flip=False, pools=T2.std_pools(POOLSET), cands=T2.std_cands(POOLSET), body=body, item=item,
                refs=refs, spec=spec, v=_v, frame=frame, dense=([f"{r}/best_model" for r in RUNS], WINDOW, _registered_auc()))


REG[TASK] = _patent_outcome


def _pools():
    rows = [dict(pool_id=r["id"], title=r["title"], abstract=r["abstract"]) for r in _held_rows()]
    return dict(prompt_is="the title (PatentsView application_title) and the abstract (as published, normalized like the claims) of an "
                          "application whose claim 1 is held out by the patent_outcome dense model (eval + test)",
                n_heldout_applications=len(rows), pools=T2.pick_pools(POOLSET, rows))


PAT_BASE = ("Write claim 1 of the US patent application described by the title and abstract below: ONE independent claim, as the "
            "applicant would file it with the application. Output only the claim text, beginning with its preamble (for example "
            "\"A method ...\" or \"An apparatus ...\"), with no claim number, no dependent claims, no heading and no commentary.")
PAT_PERSONA = {"human": "You are a real human patent practitioner drafting this application - write like a human, not like an AI. ",
               "veryhuman": "You are a very human patent agent with your own drafting habits and small imperfections, writing the claim the way one specific practitioner would. Do not write like an AI. ",
               "casual": "You are a busy patent agent drafting this claim quickly on the day of the filing deadline. ",
               "literary": "You are an experienced senior patent attorney drafting a careful, polished, well-structured claim. "}
GEN[POOLSET] = dict(base=PAT_BASE, persona=PAT_PERSONA, maxtok=900, user=lambda p: f"TITLE: {p['title']}\n\nABSTRACT:\n{p['abstract']}", brief=None)
POOLS[POOLSET] = _pools


# ------------------------------------------------------------------ CPU checks
def _orig_prompts(texts, crits):
    """the claim-only scorer's own main() statements (SYS, blocks, content expression) executed on `texts`"""
    E = T2.E(); A = E.names_from(SCORER, ["fn_node", "fn_stmts", "content_expr"], extra={"ast": ast, "Path": Path})
    M = _maps(); persona, noun = M["PERSONA"][_S()["PERSONA_KEY"]]; j = dict(persona=persona, noun=noun)
    st = A["fn_stmts"](MAPS, "main", ["SYS = sys_prompt(", "blocks = ["]); ns = dict(sys_prompt=M["sys_prompt"], j=j); exec(st["SYS = sys_prompt("], ns)
    SYS = ns["SYS"]; ns = dict(crits=crits); exec(st["blocks = ["], ns); blocks = ns["blocks"]
    ce = A["content_expr"](MAPS, "main")
    return [eval(ce, {"SYS": SYS, "j": j, "f": M["bank_trunc"](t), "b": b}) for t in texts for b in blocks], blocks


def parity(n_rows=3):
    """judge prompts of n_rows reference rows (the first, the longest claim, the shortest claim): (a) the scorer of record's Judge.convs;
    (b) the claim-only scorer's own main() statements executed from source; (c) the same on rows of the claim-only population itself;
    plus V (registry v() == the scorer's V on every judged row) and the storage rule (norm and body() on every human claim)"""
    T = T2.get(TASK); sp = T["spec"](); refs = T["refs"](); E = T2.E()
    picks = [refs[0], max(refs, key=lambda r: len(r["claim"])), min(refs, key=lambda r: len(r["claim"]))][:n_rows]
    mine = [sp["p_base"](r, b) for r in picks for b in sp["bb"]]
    S = T2.mod(SCORER, "patent_outcome_scorer"); JS = S.Judge(); pop = {r["id"]: r for r in _pop()}
    orig_a = [c[0]["content"] for c in JS.convs([pop[r["id"]] for r in picks])]
    crits_orig = JS.crits
    print(f"[parity] (a) score_patent_outcome_bank.Judge: {len(JS.blocks)} criteria, names == spec {JS.a_names == [m['name'] for m in sp['base']]}, "
          f"blocks == spec bb {JS.blocks == sp['bb']}, max_model_len {JS.max_model_len} == spec {sp['max_model_len']}; prompts identical "
          f"{sum(x == y for x, y in zip(orig_a, mine))}/{len(mine)} ({len(picks)} rows x {len(sp['bb'])} criteria; claim chars {[len(r['claim']) for r in picks]})")
    orig_b, blocks_b = _orig_prompts([r["claim"] for r in picks], crits_orig)
    print(f"[parity] (b) score_gemma_maps.main statements: blocks == spec bb {blocks_b == sp['bb']}; prompts identical {sum(x == y for x, y in zip(orig_b, mine))}/{len(mine)}")
    co = list(csv.DictReader(open(CO_POP, newline=""))) if CO_POP.exists() else []
    co = [r for r in co if not re.search(r"\bclaims?\s+\d", r["text"])][:n_rows]
    orig_c, _ = _orig_prompts([r["text"] for r in co], crits_orig)
    mine_c = [sp["p_base"](dict(claim=r["text"]), b) for r in co for b in sp["bb"]]
    print(f"[parity] (c) claim-only population rows {[r['id'] for r in co]} (independent claims): the registry's prompt == the original's "
          f"{sum(x == y for x, y in zip(orig_c, mine_c))}/{len(mine_c)}")
    J = _judged(); V1 = _v([dict(claim=r["claim"]) for r in J]); V2 = JS.V(J)
    print(f"[parity] V: registry v() == scorer V (build_patents_v3_claimonly.feats) on {int((V1 == V2).all(1).sum())}/{len(J)} judged rows, {V1.shape[1]} features")
    B = _B(); P = _pop()
    idem = sum(B["norm"](r["claim"]) == r["claim"] for r in P); bod = sum(body(None, r["claim"]) == r["claim"] for r in P)
    per = sum(r["claim"].endswith(".") for r in P)
    head = sum(r["claim"].endswith(".") and LEAD.match(r["claim"]).end() > 0 for r in P)
    print(f"[parity] storage rule: norm(claim) == claim on {idem}/{len(P)} population claims; body(claim) == claim on {bod}/{len(P)} "
          f"(claims ending with a period: {per}, of which {head} begin with a heading body() strips from a generation, e.g. 'What is claimed is:'; "
          f"body() drops claims without a final period)")
    ok = orig_a == mine and orig_b == mine and orig_c == mine_c and len(co) == n_rows and (V1 == V2).all() and idem == len(P) and bod == per - head
    print(f"[parity] {'PASS' if ok else 'FAIL'}")
    return ok


def check_dense():
    """dense_text of every population row == the stored dense text (data.csv); item() re-renders the stored held-out text"""
    import pandas as pd
    d = pd.read_csv(REPO / DDIR / "data.csv", dtype=str, keep_default_na=False); stored = dict(zip(d.id, d.text))
    rows = _pop(); same = sum(item(None, r["claim"])["text"] == stored[r["id"]] for r in rows)
    h = _held_rows(); ih = sum(item(None, r["claim"])["text"] == r["text"] for r in h)
    print(f"[dense] dense_text(claim) of the population row == data.csv text on {same}/{len(rows)}; item() re-renders the stored held-out text on {ih}/{len(h)}")
    return same == len(rows) and ih == len(h)


def check_frame():
    fr = T2.get(TASK)["frame"]()
    print(f"[frame] {BANK}: rows {len(fr['ids'])}, bank {fr['bank'].shape}, blocks {fr['blocks']}, positives {int(fr['y'].sum())}, family {fr['family']}")
    return True


LEAK_AUC = .85                                                           # an articulated or dense AUC above this from claim 1 alone is read as a leak


def leak_screen():
    """after population judging: AUC of the stored bank on the judged rows (best single column, and grouped 5-fold logistic regression
    on A and on [V | A], median-imputed); after dense training: the eval / test AUC of every seed. Any value above LEAK_AUC fails."""
    out, ok = {}, True
    try:
        fr = T2.get(TASK)["frame"]()
    except (AssertionError, FileNotFoundError) as e:
        fr = None; print(f"[leak] no stored bank yet ({type(e).__name__})")
    if fr is not None:
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import GroupKFold
        from sklearn.preprocessing import StandardScaler
        X, y, g = np.asarray(fr["bank"], float), np.asarray(fr["y"], int), np.asarray(fr["groups"]).astype(str)
        X = np.where(np.isnan(X), np.nanmedian(X, axis=0), X); X = np.where(np.isnan(X), 0.0, X)
        nv = fr["blocks"][0][1]
        single = [max(a, 1 - a) for a in (_rank_auc(y, X[:, j]) for j in range(X.shape[1])) if a == a]
        out["best_single_column"] = round(max(single), 4)
        for nm, cols in (("A_logistic_cv", slice(nv, None)), ("VA_logistic_cv", slice(None))):
            s = np.zeros(len(y))
            for tr, te in GroupKFold(5).split(X, y, g):
                sc = StandardScaler().fit(X[tr][:, cols]); m = LogisticRegression(max_iter=2000).fit(sc.transform(X[tr][:, cols]), y[tr])
                s[te] = m.decision_function(sc.transform(X[te][:, cols]))
            out[nm] = round(_rank_auc(y, s), 4)
    f = REPO / DDIR / "eval_pass_results.json"
    if f.exists():
        out["dense_eval_pass"] = json.loads(f.read_text())
    vals = [v for k, v in out.items() if isinstance(v, float)] + [v for d in out.get("dense_eval_pass", {}).values() for k, v in d.items() if k.endswith("_auc")]
    ok = all(v <= LEAK_AUC for v in vals)
    print(f"[leak] {json.dumps(out)} -> {'PASS' if ok else 'FAIL: an AUC above ' + str(LEAK_AUC) + ' from claim 1 alone; treat the task as leaking'}")
    return ok


def body_demo():
    demos = ["**Claim 1:** A method of filtering water, comprising:\n(a) passing water through a first membrane; and\n(b) irradiating the "
             "filtered water with ultraviolet light ( 254 nm ) , wherein the membrane has a pore size below 0.1 micron.\n\n2. The method of "
             "claim 1, wherein the membrane is ceramic.",
             "Here is claim 1:\n\n1. A system comprising: a processor; and a memory storing instructions that, when executed, cause the processor "
             "to receive a request and transmit a response.\n\nNote: this claim is broad.",
             "1. The method of claim 3, wherein the light is pulsed.",
             "An apparatus comprising: a housing; a fan mounted in the housing; and a controller configured to"]
    for raw in demos:
        print("----- raw -----\n" + raw + "\n----- body() -----\n" + repr(body(None, raw)))


if __name__ == "__main__":
    ok = True
    if "--parity" in sys.argv:
        ok &= parity(); ok &= check_dense()
    if "--check-dense" in sys.argv:
        ok &= check_dense()
    if "--frame" in sys.argv:
        ok &= check_frame()
    if "--leak-screen" in sys.argv:
        ok &= leak_screen()
    if "--body-demo" in sys.argv:
        body_demo()
    sys.exit(0 if ok else 1)
