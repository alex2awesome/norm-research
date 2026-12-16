#!/usr/bin/env python3
"""Law Stack Exchange, accepted and well-voted answer (Law & policy, task law_se): judge the population on the general part of the
Math.SE base bank with Gemma-4-31B and write the stored bank in the shard layout that tasks2.load_shards / shard_frame read.

This file is the task's scorer of record: pools_ext/t2_lawse.py reads SYS_SUBST, DROP and law_sys from it by name, and its
--parity check executes Judge.convs below against the registry's prompts.

Nothing of the instrument is retyped. Every piece is read by name from a sibling scorer or executed from its source:
  criteria       MATHSE_BANK of score_scaleupC_banks.py (datasets/math/stackexchange/va/rubrics.jsonl, the 32 base criteria of
                 mathse_accepted_verdict) minus DROP (5 criteria whose test is defined on mathematical objects), bank order kept
  blocks         build_mathse_multiy's own `blocks = [...]` statement (score_scaleupC_banks.py), executed on the kept criteria
  system prompt  score_scaleupC_banks.SYS_MATHSE with the two domain phrases of SYS_SUBST replaced (law_sys; each phrase must occur
                 exactly once, so a changed SYS_MATHSE aborts instead of silently producing a different prompt)
  item context   build_so_votes's nested ctx (score_so_votes_bank.py, with that file's _trunc): title[:400], tags[:200], question body
                 _trunc(2400, 1600, 800), answer _trunc(5000, 3000, 2000). Not build_mathse_multiy's title-only ctx: a Law.SE title
                 rarely states the question (median 66 characters; the facts and the asked point are in the body) and the tags carry
                 the jurisdiction, and the kept bank has the relational criteria (pitched to the asker's level, targets the question,
                 delivers the requested kind of thing, defective question handled, engages the asker's position) that
                 score_so_votes_bank documents going NA under a title-only context
  prompt         score_va_gemma_banks.score_bank's own `for r in srows:` statement: one user turn f"{sys}\\n\\n{ctx}\\n\\n{block}"
  parser         score_va_gemma_banks.parse_tok (1.0 / 0.5 / 0.0 / NA)
  V              build_mathse_multiy's nested vvec: datasets/math/stackexchange/va/v_features.py vector(answer), 28 features (text-only)
Engine as score_bestpaper_bank.py / score_bank_ext.py: GEMMA4_PATH (latest snapshot under it), bfloat16, temperature 0, max 6 tokens,
one prompt per item and criterion, prefix caching, max_model_len 8192 (the Stack Exchange scorers' default). As score_bestpaper_bank.py,
no anchor rows are scored (the Math.SE and Stack Overflow scorers add 3 blinded anchor rows per shard and a 50-per-class battery through
score_va_gemma_banks.score_bank; anchors are never part of X, so the stored scores do not depend on them).

Population = va/lawse_population.csv.gz (build_lawse_inputs.py): every row, train + eval + test (3,606). Rows are taken in the file's
order and cut into shards of --chunk rows: <out>/<NAME>_shard<k>.npz with X (rows x 27), V (rows x 28), ids, groups, a_names, v_names,
na_rate, judge. A finished shard is never rescored (resumable); <out>/<NAME>_manifest.json pins the item list, chunking, criteria,
system prompt, contexts and sibling scorers, and a change aborts. <out>/<NAME>_meta.json (item_ids, item_groups, a_names, v_names,
ys={"accepted": label}) is written once every shard exists.

Run on the GPU box (see run_score_lawse_bank.sh):
  NR_REPO=<repo> GEMMA4_PATH=<model dir> CUDA_VISIBLE_DEVICES=<card> <gemma4 env>/bin/python score_lawse_bank.py --util .55
  --build-only        prompt counts and one sample prompt (CPU)
  --fake-judge        CPU test of the shard layout: deterministic pseudo tokens instead of the judge; needs an --out of its own
"""
from __future__ import annotations

import argparse, ast, csv, gzip, hashlib, importlib.util, json, os, sys, time
from pathlib import Path

import numpy as np

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
import multiprocessing as _mp  # noqa: E402
try:
    _mp.set_start_method("spawn", force=True)
except RuntimeError:
    pass

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("NR_REPO", HERE.parents[2]))
sys.path.insert(0, str(REPO / "methods/taste_decomposition/rung2/pools_ext"))
from score_bank_ext import names_from  # noqa: E402

SCALEUPC = REPO / "datasets/va_gemma_banks/score_scaleupC_banks.py"      # SYS_MATHSE, MATHSE_BANK, build_mathse_multiy (blocks, vvec)
BANKS = REPO / "datasets/va_gemma_banks/score_va_gemma_banks.py"         # parse_tok, score_bank (the prompt statement)
SO_SCORER = REPO / "datasets/stackoverflow-votes/score_so_votes_bank.py"  # build_so_votes (ctx) and its _trunc
MATHSE_V = REPO / "datasets/math/stackexchange/va/v_features.py"
POP = HERE / "lawse_population.csv.gz"
OUT = "datasets/law_se/va/bank_gemma4"                                   # relative to the repo
NAME, YKEY = "law_se", "accepted"
GEMMA4 = os.environ.get("GEMMA4_PATH", "/lfs/skampere2/0/shared_hf_cache/models--google--gemma-4-31b-it")
csv.field_size_limit(10 ** 9)
md5 = lambda p: hashlib.md5(Path(p).read_bytes()).hexdigest()
sha = lambda s: hashlib.sha256(s.encode()).hexdigest()

# The two domain phrases of SYS_MATHSE; everything else of that system prompt (the token scale, the instructions, the truncation
# note) is kept byte for byte. Set SYS_SUBST = () to judge with SYS_MATHSE unchanged (and score into a new --out).
SYS_SUBST = (("an expert mathematician", "an expert in law"),
             ("a mathematics question-and-answer site", "a legal question-and-answer site"))

# Math.SE base criteria NOT used for Law.SE (rubric_id -> (name as in the bank, reason)). Rule: drop a criterion whose test is defined
# on mathematical objects (symbols and notation, the value range of an identity, mathematical truth, a computed result checked by
# substitution); keep one whose test is about the argument, the explanation or the engagement with the question even where its
# examples are mathematical (a02, a04, a06, a07, a08, a24 and a31 are kept on that ground).
DROP = {
    "a11": ("Symbols defined and stable", "tests the letters and symbols an answer introduces; legal prose introduces none"),
    "a12": ("Quantifiers and domains explicit", "tests the value range over which an identity, inequality or limit is asserted"),
    "a20": ("Notation anchored to the question", "tests reuse of the question's symbols"),
    "a22": ("Result is checked", "tests checking a produced result by substituting back or a boundary value; no computed result"),
    "a30": ("Final assertion correct as stated", "tests that the concluding claim is mathematically true"),
}


def law_sys(sys_mathse, subst=SYS_SUBST):
    """SYS_MATHSE with the domain phrases replaced; each phrase must occur exactly once"""
    s = sys_mathse
    for a, b in subst:
        assert s.count(a) == 1, f"SYS_MATHSE: {a!r} occurs {s.count(a)} times"
        s = s.replace(a, b)
    return s


def fn_stmts(path, fn_name, starts):
    """statements of the top-level function `fn_name` of `path` whose source text starts with one of `starts` -> compiled code"""
    src = Path(path).read_text(); tree = ast.parse(src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fn_name)
    out = {}
    for node in ast.walk(fn):
        if isinstance(node, ast.stmt):
            s = ast.get_source_segment(src, node) or ""
            for p in starts:
                if s.startswith(p) and p not in out:
                    out[p] = compile(ast.Module([node], []), str(path), "exec")
    missing = [p for p in starts if p not in out]
    assert not missing, f"{path}: {fn_name}() has no statement starting with {missing}"
    return out


def nested(path, outer, inner, ns):
    """the function `inner` defined inside the top-level function `outer` of `path`, executed from source with globals `ns`"""
    tree = ast.parse(Path(path).read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == outer)
    node = next(n for n in fn.body if isinstance(n, ast.FunctionDef) and n.name == inner)
    ns = dict(ns); exec(compile(ast.Module([node], []), str(path), "exec"), ns)
    return ns[inner]


def load_module(path, alias):
    spec = importlib.util.spec_from_file_location(alias, str(path)); m = importlib.util.module_from_spec(spec)
    sys.modules[alias] = m; spec.loader.exec_module(m); return m


class Judge:
    """the siblings' system prompt, criteria blocks, item context, prompt statement, parser and V features, applied to our rows"""

    def __init__(self):
        C = names_from(SCALEUPC, ["SYS_MATHSE", "MATHSE_BANK"], extra={"REPO": REPO})
        self.parse = names_from(BANKS, ["parse_tok"])["parse_tok"]
        T = names_from(SO_SCORER, ["TRUNC_SRC", "TRUNC_HEAD", "TRUNC_TAIL", "TRUNC_MARK", "_trunc"])
        self.sys_mathse = C["SYS_MATHSE"]; self.sys = law_sys(C["SYS_MATHSE"]); self.bank_path = Path(C["MATHSE_BANK"])
        self.ctx = nested(SO_SCORER, "build_so_votes", "ctx", {"_trunc": T["_trunc"]})
        bank = [json.loads(l) for l in open(self.bank_path) if l.strip()]
        by_id = {m["rubric_id"]: m["name"] for m in bank}
        bad = {k: (v[0], by_id.get(k)) for k, v in DROP.items() if by_id.get(k) != v[0]}
        assert not bad, f"DROP does not match the bank: {bad}"
        self.criteria = [m for m in bank if m["rubric_id"] not in DROP]
        ns = dict(rubrics=self.criteria); exec(fn_stmts(SCALEUPC, "build_mathse_multiy", ["blocks = ["])["blocks = ["], ns); self.blocks = ns["blocks"]
        self.loop = fn_stmts(BANKS, "score_bank", ["for r in srows:"])["for r in srows:"]
        vf = load_module(MATHSE_V, "vf_lawse_mathse")
        self.vvec = nested(SCALEUPC, "build_mathse_multiy", "vvec", {"vf": vf}); self.v_names = list(vf.V_NAMES)
        self.a_names = [m["name"] for m in self.criteria]

    @staticmethod
    def item(r):
        """population row -> the fields build_so_votes's ctx and build_mathse_multiy's vvec read"""
        return dict(question=r["title"], tags=r["tags"], q_body=r["q_body"], answer=r["answer"])

    def convs(self, rows):
        ns = dict(srows=[self.item(r) for r in rows], bank=dict(sys=self.sys, ctx=self.ctx), blocks=self.blocks, convs=[])
        exec(self.loop, ns)
        return ns["convs"]

    def V(self, rows):
        return np.array([self.vvec(self.item(r)) for r in rows], dtype=float)


def load_population(path):
    with gzip.open(path, "rt", newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows and {"id", "question_id", "split", "label", "title", "tags", "q_body", "answer"} <= set(rows[0]), f"{path}: columns {list(rows[0]) if rows else None}"
    assert len({r["id"] for r in rows}) == len(rows), "duplicate ids"
    return rows


def fake_chat(convs, sp=None, use_tqdm=False):
    """--fake-judge: a deterministic token per prompt (layout test only)"""
    class O:
        def __init__(self, t):
            self.outputs = [type("C", (), {"text": t})()]
    toks = ("1.0", "0.5", "0.0", "NA")
    return [O(toks[int(hashlib.md5(c[0]["content"].encode()).hexdigest(), 16) % 4]) for c in convs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--population", default=str(POP)); ap.add_argument("--out", default=OUT, help="output directory, relative to the repo or absolute")
    ap.add_argument("--util", type=float, default=0.55, help="this engine's OWN share of the card"); ap.add_argument("--max-num-seqs", type=int, default=128)
    ap.add_argument("--max-model-len", type=int, default=8192); ap.add_argument("--chunk", type=int, default=400, help="rows per shard")
    ap.add_argument("--build-only", action="store_true"); ap.add_argument("--fake-judge", action="store_true")
    a = ap.parse_args()
    J = Judge(); rows = load_population(a.population); k = len(J.blocks)
    out = REPO / a.out; shards = [rows[s:s + a.chunk] for s in range(0, len(rows), a.chunk)]
    from collections import Counter
    print(f"[law_se] {len(rows)} rows {dict(Counter(r['split'] for r in rows))}, positives {sum(r['label'] == '1' for r in rows)}, "
          f"questions {len({r['question_id'] for r in rows})}; criteria {k} (Math.SE base bank {len(J.criteria) + len(DROP)} minus {sorted(DROP)}); "
          f"prompts {len(rows) * k} in {len(shards)} shards of <= {a.chunk} rows; answers over 5,000 characters (middle omitted by _trunc) "
          f"{sum(len(r['answer'].strip()) > 5000 for r in rows)}, question bodies over 2,400 {sum(len(r['q_body'].strip()) > 2400 for r in rows)}", flush=True)
    ctx_sha = hashlib.sha256()
    for r in rows:
        ctx_sha.update(J.ctx(J.item(r)).encode()); ctx_sha.update(b"\x00")
    if a.build_only:
        c = J.convs(rows[:1])
        assert len(c) == k and c[0][0]["content"] == f"{J.sys}\n\n{J.ctx(J.item(rows[0]))}\n\n{J.blocks[0]}"
        print(f"V block {J.V(rows[:3]).shape} {J.v_names[:4]} ...; bank {J.bank_path.name} md5 {md5(J.bank_path)}; system prompt sha256 {sha(J.sys)[:16]}")
        print("----- sample prompt (row 1, criterion 1) -----\n" + c[0][0]["content"])
        return
    if a.fake_judge:
        assert out.resolve() != (REPO / OUT).resolve(), "--fake-judge must not write into the real bank directory"
    out.mkdir(parents=True, exist_ok=True)
    ids = [r["id"] for r in rows]
    man = dict(population=str(Path(a.population).resolve()).split("norm-research/")[-1], n_items=len(rows), chunk=a.chunk, n_shards=len(shards),
               item_ids_sha256=sha("\n".join(ids)), criteria=J.a_names, dropped=sorted(DROP), bank=J.bank_path.name, bank_md5=md5(J.bank_path),
               sys_sha256=sha(J.sys), blocks_sha256=sha("\n\x00".join(J.blocks)), ctx_sha256=ctx_sha.hexdigest(),
               siblings={p.name: md5(p) for p in (SCALEUPC, BANKS, SO_SCORER, MATHSE_V)}, fake_judge=bool(a.fake_judge))
    mf = out / f"{NAME}_manifest.json"
    if mf.exists():
        old = json.loads(mf.read_text()); diff = {kk: (old.get(kk), v) for kk, v in man.items() if old.get(kk) != v}
        assert not diff, f"{mf}: the population, chunking, criteria, prompt or a sibling scorer changed since the shards were written {diff}; use a new --out"
    else:
        mf.write_text(json.dumps(man, indent=1))
    todo = [si for si in range(len(shards)) if not (out / f"{NAME}_shard{si}.npz").exists()]
    print(f"[law_se] {len(shards) - len(todo)} shards done, {len(todo)} to score -> {out}", flush=True)
    if a.fake_judge:
        model, chat = "fake-judge (layout test, not a judge)", fake_chat
    elif todo:
        p_ = Path(GEMMA4); model = str(sorted((p_ / "snapshots").iterdir())[-1]) if (p_ / "snapshots").exists() else str(p_)
        from vllm import LLM, SamplingParams
        llm = LLM(model=model, dtype="bfloat16", gpu_memory_utilization=a.util, max_model_len=a.max_model_len,
                  enable_prefix_caching=True, trust_remote_code=True, max_num_seqs=a.max_num_seqs, limit_mm_per_prompt={"image": 0, "video": 0})
        sp = SamplingParams(temperature=0.0, max_tokens=6); chat = lambda c: llm.chat(c, sp, use_tqdm=False)
    for si in todo:
        sr = shards[si]; t0 = time.time()
        outs = chat(J.convs(sr))
        X = np.array([J.parse(o.outputs[0].text) for o in outs], dtype=float).reshape(len(sr), k)
        V = J.V(sr); na = float(np.isnan(X).mean())
        f = out / f"{NAME}_shard{si}.npz"; tmp = out / f"{NAME}_shard{si}.tmp.npz"
        np.savez_compressed(tmp, X=X, V=V, ids=np.array([r["id"] for r in sr], dtype=object), groups=np.array([r["question_id"] for r in sr], dtype=object),
                            a_names=np.array(J.a_names, dtype=object), v_names=np.array(J.v_names, dtype=object), na_rate=na, judge=np.array(model, dtype=object))
        os.replace(tmp, f)
        print(f"[law_se] shard {si + 1}/{len(shards)} rows {len(sr)} prompts {len(outs)} na={na:.3f} {time.time() - t0:.0f}s", flush=True)
    assert all((out / f"{NAME}_shard{si}.npz").exists() for si in range(len(shards)))
    judges = sorted({str(np.load(out / f"{NAME}_shard{si}.npz", allow_pickle=True)["judge"]) for si in range(len(shards))})
    Xall = np.vstack([np.load(out / f"{NAME}_shard{si}.npz", allow_pickle=True)["X"] for si in range(len(shards))]).astype(float)
    na_col = {n: round(float(v), 4) for n, v in zip(J.a_names, np.isnan(Xall).mean(0))}
    (out / f"{NAME}_meta.json").write_text(json.dumps(dict(
        meta=dict(task="law_se", **man, judge=judges, label="accepted = accepted by the asker and score >= 3 (vs not accepted, score <= 1)",
                  group="question_id", conventions="criteria: Math.SE base bank minus DROP; blocks + vvec: build_mathse_multiy; system prompt: "
                  "law_sys(SYS_MATHSE); ctx: build_so_votes; prompt statement + parse_tok: score_va_gemma_banks; all executed by name"),
        n_items=len(rows), n_criteria=k, a_names=J.a_names, v_names=J.v_names, na_rate_per_criterion=na_col, ys={YKEY: [int(r["label"]) for r in rows]},
        item_ids=ids, item_groups=[r["question_id"] for r in rows], item_splits=[r["split"] for r in rows]), indent=1))
    print(f"[law_se] judge {judges}; NA by criterion (highest 5) {sorted(na_col.items(), key=lambda kv: -kv[1])[:5]}; meta -> {out / (NAME + '_meta.json')}\n"
          "LAWSE_BANK_DONE", flush=True)


if __name__ == "__main__":
    main()
