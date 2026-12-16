#!/usr/bin/env python3
"""Pool extension, second wave: competitive programming (2026-11-15).

  compet_editorial   Competition editorial-approach (paper master table: V .743 / VA .734 / T .724 ModernBERT / VAT .737)
                     label 1 = the accepted AtCoder submission follows the editorial's core algorithmic idea, 0 = it does not;
                     group = problem (canonical_pid)                                                      pool set "compet_editorial"

Label. Model-assisted, not a platform outcome: Claude Sonnet read the editorial code and the submission side by side (8,000
characters each) under the strict R4 prompt (outputs/v2_analysis/ac_strict_label_pilot/r4_strict_ac.txt, L1 pathway only; the
"L1" relabel, outputs/v2_analysis/ac_l1_relabel/, merged into outputs/v2_analysis/dense_ceiling/cell_ac_l1.parquet: 2,495
submissions on 1,033 problems, 2,086 positive). Every submission is an accepted one (verdict AC). The editorial enters ONLY the
label: the judge prompt says the problem statement is not shown and forbids comparing with an editorial, and the dense model reads
the bare code. A generated candidate is therefore scored exactly as a human submission of the same problem, with no editorial in
any scored text; the label it would get is relative to the same editorial as the human submissions of its problem.

Scored text = the submission's source code as stored (competition_unified/candidates.parquet `code`, raw: carriage returns,
headers and comments kept); language = cpp / python (565 / 434 of the 999 bank rows).
  judge  score_cc_base_gemma.py (methods/taste_decomposition/code_competitions/va/, the bank of record since 2026-09-29):
         SYS + "\\n\\n" + context(language, code) + "\\n\\n" + block, context = "LANGUAGE: <lang>\\n\\nSOLUTION CODE:\\n```\\n<trunc(code)>\\n```",
         trunc = first 4,000 + last 2,000 characters when longer than 6,000; 35 criteria (cc_criteria.json), one prompt per (item,
         criterion), 1.0 / 0.5 / 0.0 / NA token, max_model_len 8192. Every constant, function and the parser are read from that file.
  V      the 27 deterministic code features of code_competitions/build_v_and_readout.v_features(code, language) (stored:
         code_competitions/ac_v_features.parquet). None is a test-execution or platform-verdict feature (an execution-pass V layer
         was tested in 2026-06 and not used), so nothing in V is held constant within a prompt and nothing is dropped.
  frame  ALL 999 bank rows (the master table's population), [V 27 | A 35] as stored, family clean_once (the row's prep: drop
         columns with < 5 off-modal values, median fill once; capagg.clean_cols is the same rule). Fitted on all judged rows as
         peer_bestpaper / nc_cosign are: the held-out rows alone hold 57 negatives; the 999 hold 149. Reference rows keep their
         out-of-fold score.
  dense  NEW: Llama-3.1-8B LoRA, recipe of record (pools_ext/run_dense_train.sh), max_length 2048, seeds 42, 1, 2, dense score = the
         mean probability. The paper's T (.724) is a ModernBERT-base cross-fit with no saved model; the Llama cross-fit adapters of
         the union study (code_competitions/dense_crossfit_uniont, AC-999 AUC .674) each trained on 4/5 of the reference rows, and
         the registry scores every item with every adapter, so they cannot give reference rows an honest score.
         Data and split: datasets/competition_unified/build_compet_editorial_inputs.py (by problem; held-out problems = 279 of the
         634 bank problems; eval + test = their 433 bank rows (57 negative); train = 1,716 rows of the 754 other problems).
         Registered AUC = the 3-seed mean probability on eval + test pooled, read from the eval pass's preds.
  refs   400 of the 433 held-out bank rows (T2.pick).

Candidates. Natural prompt = the problem statement of a held-out problem (English statement of HardTests,
sigcp/hardtests_problems; competition_unified/problems.parquet has none): datasets/competition_unified/compet_editorial/
ac_statements.json.gz (extract_ac_statements.py). 150 pools = held-out problems in sha256("poolsext2-compet_editorial|<pid>")
order; the pool's language = the majority language of its held-out human rows (tie: the first row in reference order). A
generator writes ONE program in that language; body() takes the code of its (first) fenced block, or the whole reply when it has
no fence, drops leading blank lines and trailing white space (94% of the human submissions are stored that way), and drops a reply
whose fence never closes (cut at maxtok) or whose code is not in the pool's language. Departure: the human population holds
accepted submissions only; a generated program is not run, so it may be wrong.

  python3 t2_compet.py            CPU checks (prompt parity against the original scorer, V, frame, split, pools, body)
"""
from __future__ import annotations

import ast, csv, gzip, json, os, re, sys, tempfile, types
from pathlib import Path

import numpy as np

import tasks2 as T2

REPO, HERE = T2.REPO, T2.HERE
TASK = POOLSET = "compet_editorial"
CC = T2.TD / "code_competitions"; VA = CC / "va"
SCORER = VA / "score_cc_base_gemma.py"                # bank scorer of record (2026-09-29)
VREAD = CC / "build_v_and_readout.py"                 # V features
CU = REPO / "datasets/competition_unified/compet_editorial"
DENSE = "datasets/competition_unified/compet_editorial/dense_standard"
_SEEDS = tuple(int(s) for s in __import__("os").environ.get("T2_DENSE_SEEDS", "42").replace(",", " ").split())   # 2026-11-16: seed 42 only (the single-seed model most tasks use); T2_DENSE_SEEDS="42 1 2" restores the 3-seed mean
RUNS = [f"{DENSE}/rm_out_seed{s}_retrain20261115" for s in _SEEDS]
MAXLEN = 2048                                         # dense max_length (run_compet_dense.sh MAXLEN)
N_POOLS = 150
LANG_NAME = {"cpp": "C++", "python": "Python 3"}

REG, GEN, POOLS = {}, {}, {}
_C = {}


def _once(key, f):
    if key not in _C:
        _C[key] = f()
    return _C[key]


def _rank_auc(y, s):
    """Mann-Whitney AUC with average ranks for ties (numpy only: the registry is also built in the judge's environment)"""
    y = np.asarray(y, int); s = np.asarray(s, float)
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    r = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]; n1 = int(y.sum()); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _argdefault(path, flag):
    """the default of an argparse option of a script (ast; e.g. the scorer's --max-model-len)"""
    for n in ast.walk(ast.parse(Path(path).read_text())):
        if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument" and n.args and getattr(n.args[0], "value", None) == flag:
            return next(ast.literal_eval(k.value) for k in n.keywords if k.arg == "default")
    raise KeyError(f"{path}: no {flag}")


# ------------------------------------------------------------------ judge (Gemma-4-31B)
def _judge():
    def load():
        E_ = T2.E()
        S = E_.names_from(SCORER, ["ROLE", "ITEM", "ART", "SYS", "HEAD", "TAIL", "parse_tok", "trunc", "context", "metric_block"])
        crits = json.loads((VA / "cc_criteria.json").read_text())             # the file main() reads
        bb = [S["metric_block"](c) for c in crits]
        assert bb == [E_.BLOCK_D(c) for c in crits], "criterion block differs from BLOCK_D"
        return dict(S=S, base=crits, bb=bb, max_model_len=int(_argdefault(SCORER, "--max-model-len")))
    return _once("judge", load)


def _spec():
    J = _judge(); SYS, context = J["S"]["SYS"], J["S"]["context"]
    return dict(base=J["base"], bb=J["bb"], mined=[], p_mined=None, parse_mined=None, parse_base=J["S"]["parse_tok"],
                max_model_len=J["max_model_len"], p_base=lambda it, b: f"{SYS}\n\n{context(it['language'], it['text'])}\n\n{b}")


# ------------------------------------------------------------------ V, frame
def _vf():
    return _once("vf", lambda: T2.E().names_from(VREAD, ["CPP_LIB", "PY_LIB", "v_features"])["v_features"])


def _vnames():
    return _once("vnames", lambda: list(_vf()("", "cpp").keys()))


def _v(items):
    """the 27 features of build_v_and_readout.v_features(code, language), in its (= ac_v_features.parquet) column order"""
    vf, vn = _vf(), _vnames()
    return np.array([[vf(it["text"], it["language"])[k] for k in vn] for it in items], float)


def _pop():
    """the 999 bank rows, cc_population.csv (the file the bank scorer read; ac_block_oof.npz pair_id order)"""
    def load():
        with open(VA / "cc_population.csv", newline="") as f:
            return list(csv.DictReader(f))
    return _once("pop", load)


def _frame():
    """all 999 bank rows: [V 27 (ac_v_features.parquet) | A 35 (cc_base_gemma_scores.npz X, NaN = NA)]; laptop only (parquet)"""
    import pandas as pd
    pop = _pop(); ids = [r["id"] for r in pop]
    z = np.load(VA / "cc_base_gemma_scores.npz", allow_pickle=True)
    assert [str(i) for i in z["row_id"]] == ids, "bank rows are not cc_population.csv's"
    names = [str(n) for n in z["names"]]; assert names == [c["name"] for c in _judge()["base"]], "bank criteria != cc_criteria.json"
    Vs = pd.read_parquet(CC / "ac_v_features.parquet"); assert list(Vs.columns) == _vnames(), "stored V columns differ from v_features"
    bank = np.column_stack([Vs.values.astype(float), np.asarray(z["X"], float)])
    return dict(ids=ids, y=np.array([int(r["judgement"]) for r in pop]), groups=np.array([r["group"] for r in pop], dtype=object), bank=bank,
                blocks=[("V", Vs.shape[1]), ("A_base", len(names))], family="clean_once", a_names=names)


# ------------------------------------------------------------------ held-out rows, dense
def _split(name):
    with open(REPO / DENSE / "split" / f"{name}.csv", newline="") as f:
        return list(csv.DictReader(f))


def _held():
    """dense eval + test rows (split order): the bank rows of the 279 held-out problems"""
    def load():
        return [dict(id=r["id"], y=int(r["judgement"]), text=r["text"], group=r["group"], language=r["language"], bank=r["bank"])
                for s in ("eval", "test") for r in _split(s)]
    return _once("held", load)


def _refs():
    return [{k: r[k] for k in ("id", "y", "text", "language")} for r in T2.pick(TASK, _held())]


def _registered_auc():
    P, Y = [], None
    for run in RUNS:
        fs = [REPO / run / f"preds_{s}.csv" for s in ("eval", "test")]
        if not all(f.exists() for f in fs):
            print(f"[{TASK}] no eval-pass preds under {run}: registered dense AUC = nan (run {DENSE}/run_compet_dense.sh)", file=sys.stderr)
            return float("nan")
        d = [r for f in fs for r in csv.DictReader(open(f))]; y = [int(r["judgement"]) for r in d]
        assert Y is None or y == Y, f"{run}: preds rows differ from the other seeds'"
        Y = y; P.append([float(r["prob"]) for r in d])
    assert Y == [r["y"] for r in _held()], "preds rows are not the held-out rows in split order"
    return round(_rank_auc(Y, np.mean(P, axis=0)), 4)


# ------------------------------------------------------------------ pools, candidates
def _statements():
    def load():
        with gzip.open(CU / "ac_statements.json.gz", "rt") as f:
            return json.load(f)["problems"]
    return _once("stmt", load)


def _pools():
    """150 held-out problems in sha256("poolsext2-compet_editorial|<canonical_pid>") order, each with its English statement"""
    held, st = _held(), _statements(); rank = {r["id"]: k for k, r in enumerate(T2.pick(TASK, held, n=len(held)))}
    by = {}
    for r in held:
        by.setdefault(r["group"], []).append(r)
    rows = []
    for g, rs in by.items():
        n = {l: sum(r["language"] == l for r in rs) for l in LANG_NAME}
        top = [l for l in LANG_NAME if n[l] == max(n.values())]
        lang = top[0] if len(top) == 1 else min(rs, key=lambda r: rank[r["id"]])["language"]
        rows.append(dict(pool_id=g, language=lang, n_heldout_rows=len(rs)))
    out = []
    for p in T2.pick_pools(POOLSET, rows, n=len(rows)):
        s = st.get(p["pool_id"])
        if s and s["statement"].strip():
            out.append(dict(p, title=s["title"], url=s["url"], statement=s["statement"]))
        if len(out) == N_POOLS:
            break
    return dict(prompt_is="the AtCoder problem's English statement (HardTests) and title, and the language to write in; the program is generated",
                n_heldout_problems=len(rows), pools=out)


_FENCE = re.compile(r"^[ \t]*```")
_CPP = re.compile(r"#\s*include\b|\b(?:int|signed)\s+main\s*\(")
_NOT_PY = re.compile(r"#\s*include\s*[<\"]|\b(?:int|signed|void)\s+main\s*\(|public\s+static\s+void\s+main|^\s*using\s+namespace\b", re.M)
_PY = re.compile(r"\b(?:print|input|def|import|for|while|if)\b")


def _lang_ok(code, lang):
    return bool(_CPP.search(code)) if lang == "cpp" else (not _NOT_PY.search(code) and bool(_PY.search(code)))


def _tidy(code):
    return re.sub(r"\A(?:[ \t]*\r?\n)+", "", code).rstrip()


def _body(p, raw):
    """generation -> the program as a human submission is stored ("" drops it): the first fenced block (or the whole reply
    when there is no fence), leading blank lines and trailing white space removed; dropped when a fence opens and never closes,
    when nothing is left, or when the code is not in the pool's language"""
    lines = (raw or "").split("\n")                  # not splitlines(): carriage returns stay in the code
    f = [i for i, l in enumerate(lines) if _FENCE.match(l)]
    if f and len(f) < 2:
        return ""
    code = _tidy("\n".join(lines[f[0] + 1:f[1]]) if f else (raw or ""))
    return code if code and _lang_ok(code, p["language"]) else ""


def _crlf_pools():
    """pool_id -> True when most held-out human submissions of the problem are stored with CRLF line endings (78% of the bank rows
    are; the share is the same for both labels, .779 and .776, so the convention carries no label information)"""
    def load():
        by = {}
        for r in _held():
            by.setdefault(r["group"], []).append("\r\n" in r["text"])
        return {g: 2 * sum(v) > len(v) for g, v in by.items()}
    return _once("crlf", load)


def _item(p, body):
    """the candidate takes the line-ending convention of its problem's held-out human submissions (added 2026-11-15): the character
    features of V, the judge prompt and the dense text then see a generated program as they see the human ones"""
    if _crlf_pools().get(p["pool_id"], False):
        body = body.replace("\r\n", "\n").replace("\n", "\r\n")
    return dict(text=body, language=p["language"])


def _task():
    return dict(domain="Coding", flip=False, pools=T2.std_pools(POOLSET), cands=T2.std_cands(POOLSET), body=_body, item=_item,
                refs=_refs, spec=_spec, v=_v, frame=_frame, dense=([f"{r}/best_model" for r in RUNS], MAXLEN, _registered_auc()))


REG[TASK] = _task
POOLS[POOLSET] = _pools


def _user(p):
    return f"LANGUAGE: {LANG_NAME[p['language']]}\n\nPROBLEM: {p['title']}\n\n{p['statement']}"


GEN[POOLSET] = dict(
    base=("Write ONE complete solution to the competitive programming problem below, in the programming language named, as a contestant "
          "would submit it to AtCoder: a full program that reads the input from standard input and prints the answer to standard output. "
          "Output only the source code in one code block - no explanation, no restatement of the problem, no text before or after the code."),
    persona={"human": "You are a real human competitive programmer entering this AtCoder contest - write like a human, not like an AI. ",
             "veryhuman": "You are a very human competitive programmer with your own coding habits, template and small imperfections, writing the solution the way one specific contestant would. Do not write like an AI. ",
             "casual": "You are a contestant racing the clock, typing a quick solution during the contest. ",
             "literary": "You are an experienced competitive programmer writing a careful, clean, well-structured solution. "},
    maxtok=2048, user=_user, brief=None)


# ------------------------------------------------------------------ CPU checks
class _FakeLLM:
    """stands in for vllm.LLM in the original main(): records the conversations, answers "1.0" """
    convs = []

    def __init__(self, **kw):
        pass

    def chat(self, convs, sp, use_tqdm=True):
        _FakeLLM.convs += convs
        return [types.SimpleNamespace(outputs=[types.SimpleNamespace(text="1.0")]) for _ in convs]


def _run_original(rows):
    """execute score_cc_base_gemma.main() from source on `rows` (cc_population.csv columns) in a temporary directory, with a recording
    LLM; -> the user messages it builds, in its order (rows x criteria, then the anchors)"""
    src = SCORER.read_text(); _FakeLLM.convs = []
    fake = types.ModuleType("vllm"); fake.LLM = _FakeLLM; fake.SamplingParams = lambda **kw: kw
    old_vllm, old_argv = sys.modules.get("vllm"), sys.argv
    with tempfile.TemporaryDirectory() as td:
        (Path(td) / "cc_criteria.json").write_text((VA / "cc_criteria.json").read_text())
        with open(Path(td) / "cc_population.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["i", "id", "text", "judgement", "group", "language"]); w.writeheader()
            for k, r in enumerate(rows):
                w.writerow(dict(i=k, id=r["id"], text=r["text"], judgement=r["judgement"], group=r["group"], language=r["language"]))
        sys.modules["vllm"] = fake; sys.argv = ["score_cc_base_gemma.py"]
        try:
            ns = {"__name__": "cc_parity", "__file__": str(Path(td) / "score_cc_base_gemma.py")}
            exec(compile(src, str(SCORER), "exec"), ns); ns["main"]()
        finally:
            sys.argv = old_argv
            if old_vllm is None:
                sys.modules.pop("vllm", None)
            else:
                sys.modules["vllm"] = old_vllm
    return [c[0]["content"] for c in _FakeLLM.convs]


def check(va=False):
    import pandas as pd
    T = T2.get(TASK); sp = T["spec"](); J = _judge(); S = J["S"]; bb = sp["bb"]
    print(f"[spec] {len(sp['base'])} criteria, max_model_len {sp['max_model_len']}, head/tail {S['HEAD']}/{S['TAIL']} chars, mined rounds none")
    # 1. prompt parity: the original main() on 3 reference rows (one cut by trunc(), both languages, both labels)
    pop = {r["id"]: r for r in _pop()}; refs = T["refs"]()
    cut = [r for r in refs if len(r["text"]) > S["HEAD"] + S["TAIL"]]
    pick = [cut[0]] + [next(r for r in refs if r["language"] != cut[0]["language"] and r["y"] == 0 and r not in cut),
                       next(r for r in refs if r["language"] != cut[0]["language"] and r["y"] == 1 and r not in cut)]
    orig = _run_original([pop[r["id"]] for r in pick])[:len(pick) * len(bb)]
    mine = [sp["p_base"](r, b) for r in pick for b in bb]
    print(f"[parity] {sum(a == b for a, b in zip(orig, mine))}/{len(orig)} prompts identical to score_cc_base_gemma.main() "
          f"(rows {[r['id'] for r in pick]}, languages {[r['language'] for r in pick]}, labels {[r['y'] for r in pick]}, cut {[len(r['text']) > S['HEAD'] + S['TAIL'] for r in pick]}); "
          f"reference rows cut by trunc(): {len(cut)} of {len(refs)}")
    assert orig == mine
    # 2. V on the 999 bank rows against the stored matrix
    Vs = pd.read_parquet(CC / "ac_v_features.parquet"); VV = _v([dict(text=r["text"], language=r["language"]) for r in _pop()])
    print(f"[V] recomputed == ac_v_features.parquet on {float(np.isclose(VV, Vs.values.astype(float), atol=1e-9).all(1).mean()):.4f} of {len(VV)} rows; "
          f"{VV.shape[1]} features, none from test execution or the platform verdict")
    # 3. frame
    fr = T["frame"](); z = np.load(CC / "ac_block_oof.npz", allow_pickle=True)
    print(f"[frame] bank {fr['bank'].shape}, positives {int(fr['y'].sum())}/{len(fr['y'])}, problems {len(set(fr['groups']))}, family {fr['family']}, "
          f"blocks {fr['blocks']}, NaN {float(np.isnan(fr['bank']).mean()):.4f}; ids, labels, groups == ac_block_oof.npz: "
          f"{[str(i) for i in z['pair_id']] == fr['ids']}, {bool((np.asarray(z['y']).astype(int) == fr['y']).all())}, {[str(g) for g in z['groups']] == list(fr['groups'])}")
    # 4. split and reference rows
    tr = _split("train"); held = _held(); hp = {r["group"] for r in held}
    print(f"[split] train {len(tr)} rows / {len({r['group'] for r in tr})} problems; held-out {len(held)} rows / {len(hp)} problems, "
          f"negatives {sum(r['y'] == 0 for r in held)}; problems shared {len(hp & {r['group'] for r in tr})}; held-out rows all bank rows "
          f"{all(r['bank'] == '1' and r['id'] in pop for r in held)}; held-out text/label == cc_population "
          f"{all(pop[r['id']]['text'] == r['text'] and int(pop[r['id']]['judgement']) == r['y'] and pop[r['id']]['language'] == r['language'] for r in held)}")
    print(f"[refs] {len(refs)} reference rows, negatives {sum(r['y'] == 0 for r in refs)}, cpp {sum(r['language'] == 'cpp' for r in refs)}")
    # 5. pools
    pf = HERE / f"pools_{POOLSET}.json"; P = json.loads(pf.read_text())["pools"] if pf.exists() else T2.POOLS[POOLSET]()["pools"]
    keys = {k for p in P for k in p}; ln = [len(p["statement"]) for p in P]
    cjk = sum(bool(re.search(r"[぀-ヿ一-鿿]", p["statement"])) for p in P)
    print(f"[pools] {len(P)} pools, all held-out problems {all(p['pool_id'] in hp for p in P)}, distinct {len({p['pool_id'] for p in P})}, "
          f"languages {dict(pd.Series([p['language'] for p in P]).value_counts())}, statement chars median {int(np.median(ln))} max {max(ln)}, "
          f"with CJK characters {cjk}; fields {sorted(keys)}")
    # 6. body(): human submissions of each pool's problem, in a fenced reply, through body() + item()
    byp = {}
    for r in held:
        byp.setdefault(r["group"], []).append(r)
    n_t = n_p = n_el = 0
    for p in P:
        for r in byp[p["pool_id"]]:
            if r["language"] != p["language"] or r["text"] != _tidy(r["text"]):
                continue
            n_el += 1; it = T["item"](p, T["body"](p, f"```{p['language']}\n{r['text']}\n```"))
            n_t += it["text"] == r["text"]; n_p += all(sp["p_base"](it, b) == sp["p_base"](r, b) for b in (bb[0], bb[-1]))
    print(f"[round trip] human submissions in the pool language, fenced, through body() + item(): code identical {n_t}/{n_el}, judge prompts "
          f"(criteria 1 and {len(bb)}) identical {n_p}/{n_el}")
    allh = list(_pop()) + [dict(text=r["text"], language=r["language"]) for r in tr]
    for lang in LANG_NAME:
        h = [r for r in allh if r["language"] == lang]
        print(f"[language check] human {lang} submissions passing the {lang} test of body(): {sum(_lang_ok(r['text'], lang) for r in h)}/{len(h)}; "
              f"passing the other language's test: {sum(_lang_ok(r['text'], [l for l in LANG_NAME if l != lang][0]) for r in h)}")
    pc = next(p for p in P if p["language"] == "cpp"); pp = next(p for p in P if p["language"] == "python")
    demo = [("cpp fenced", pc, "```cpp\n#include <cstdio>\nint main(){int a;scanf(\"%d\",&a);printf(\"%d\\n\",a);}\n```"),
            ("cpp prose around", pc, "Here is my solution:\n```\n#include <iostream>\nint main(){}\n```\nIt runs in O(1)."),
            ("python no fence", pp, "\n\nn = int(input())\nprint(n * 2)\n"),
            ("cut at maxtok", pp, "```python\nn = int(input())\nfor i in range("),
            ("wrong language", pp, "```cpp\n#include <bits/stdc++.h>\nint main(){}\n```"), ("empty", pc, "```\n```")]
    print("[body] " + "; ".join(f"{k}: {T['body'](p, raw)!r}" for k, p, raw in demo))
    # 7. reference AUCs on the held-out rows (for the dense model's check): the paper's ModernBERT cross-fit and the union Llama cross-fit
    hid = {r["id"]: r["y"] for r in held}; mb = np.load(CC / "ac_dense_oof.npz", allow_pickle=True)
    mbp = {str(i): float(np.mean(v)) for i, v in zip(mb["pair_id"], np.asarray(mb["oof"], float).reshape(len(mb["pair_id"]), -1))}
    u = {}
    for k in range(5):
        d = CC / f"dense_crossfit_uniont/arm_t/fold{k}"
        if (d / "split/test.csv").exists():
            sp_ = pd.read_csv(d / "split/test.csv", dtype=str, keep_default_na=False); pr = pd.read_csv(d / "rm_out_seed42/preds_test.csv")
            u.update(dict(zip(sp_.row_id, pr.prob.astype(float))))
    ids = list(hid); yy = [hid[i] for i in ids]
    print(f"[dense context] on the {len(ids)} held-out rows: paper ModernBERT cross-fit (3-seed mean OOF) AUC {_rank_auc(yy, [mbp[i] for i in ids]):.4f}; "
          f"union Llama cross-fit (OOF, max_len 4096) AUC {_rank_auc(yy, [u[i] for i in ids]) if all(i in u for i in ids) else float('nan'):.4f}; "
          f"registered AUC of the new dense model: {T['dense'][2]}")
    if va:
        _va_preview(fr)


def _va_preview(fr):
    """the articulated model's out-of-fold AUC on the frame under select_ext's own fit (same code path, frame only)"""
    import select_ext as S_
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import roc_auc_score
    S_._mod(T2.TD / "fusion/rung1_selection_regret.py", "ext_r1"); L1 = sys.modules["l1_mirror"]; capagg = sys.modules["capagg_taste_decomp"]
    y, groups = fr["y"], np.asarray(fr["groups"]).astype(str); Xr, _keep = capagg.clean_cols(fr["bank"])
    folds = L1.outer_folds(len(y), groups, n_splits=5); oof = np.zeros((3, len(y)))
    for s in (0, 1, 2):
        for tr, te in folds:
            gtr = groups[tr]; inner = list(GroupKFold(n_splits=min(L1.N_INNER, len(np.unique(gtr)))).split(np.zeros(len(tr)), groups=gtr)); sc = []
            for params in L1.GRID:
                au = []
                for itr, ite in inner:
                    m = L1._fit_gbm(params, s); m.fit(Xr[tr][itr], y[tr][itr]); au.append(roc_auc_score(y[tr][ite], m.predict_proba(Xr[tr][ite])[:, 1]))
                sc.append(float(np.mean(au)))
            m = L1._fit_gbm(L1.GRID[int(np.argmax(sc))], s); m.fit(Xr[tr], y[tr]); oof[s, te] = m.predict_proba(Xr[te])[:, 1]
    print(f"[VA preview] select_ext protocol (GroupKFold(5) by problem, clean_once, seeds 0-2): per seed "
          f"{[round(roc_auc_score(y, oof[s]), 4) for s in range(3)]}, seed mean {roc_auc_score(y, oof.mean(0)):.4f} "
          f"(paper, StratifiedGroupKFold: .7344); columns kept {Xr.shape[1]} of {fr['bank'].shape[1]}")


if __name__ == "__main__":
    check(va="--va" in sys.argv)
