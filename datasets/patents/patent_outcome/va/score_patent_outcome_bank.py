#!/usr/bin/env python3
"""Patents, examiner outcome (Law & policy, task patent_outcome): judge the held-out population (claim 1 as published, before any
examiner action) on the patent-examiner criteria bank with Gemma-4-31B, and write the stored bank in the shard layout that
tasks2.load_shards / shard_frame read.

This file is the task's scorer of record: pools_ext/t2_patents.py reads JUDGE_SPLITS, NAME, YKEY and PERSONA_KEY from it by name, and its
--parity check executes Judge.convs below against the registry's prompts.

Nothing of the instrument is retyped. Every piece is read by name from the claim-only scorer of record,
methods/taste_decomposition/closure/patents_claimonly/score_gemma_maps.py (the scorer of patents_claimonly_r0_scores.npz, the
30-criterion bank judged on the 11,988 held-out claim rows of datasets/patents/v3_claimonly), or executed from its source:
  criteria       patents_claimonly_r0_species.json["selected"] (30 criteria, curated from datasets/patents/online-rubrics by
                 curate_bank_glm.py = bank_v1), through build_job's own `crits = [...]` statement, file order kept
  persona, noun  PERSONA["patents_claimonly"] = ("an experienced patent examiner performing a measurement task", "CLAIM ELEMENT")
  system prompt  main()'s `SYS = sys_prompt(...)` statement
  blocks         main()'s `blocks = [...]` statement ("CRITERION / INSTRUCTION / Answer with one token:")
  truncation     bank_trunc (5,000 characters: head 3,000 + tail 2,000 with the deterministic middle-omission mark)
  prompt         main()'s {"content": f"..."} expression: one user turn SYS + noun + ":" + bank_trunc(text) + block
  parser         parse_tok (an integer 0-10, or NA)
  sampling       main()'s `sp = SamplingParams(...)` statement (temperature 0, max 6 tokens); max_model_len = main()'s --max-model-len
                 default (4096)
  anchors        main()'s anchor statements (K_ANCHOR = 50 trios: a positive row, a negative row, a word-scrambled pair; SEED,
                 scramble) on the judged rows; scored in the same engine run, stored apart, never part of X
  V              datasets/patents/build_patents_v3_claimonly.py feats(element, claim_num): the 8 text-derived claim features of
                 the claim-only V block (claim_num is unused by feats; NaN is passed)
The judged text of a row is its normalized claim 1 (build_patent_outcome_inputs.norm), the same string the claim-only population
stores for an independent claim (the element text without its claim number). Departures from the claim-only scorer: (i) the
Gemma-4-31B snapshot is the latest under GEMMA4_PATH, as score_bank_ext.py (the scorer of the candidates and reference rows)
takes it, not the pinned snapshot 3548789868; (ii) shards of --chunk rows instead of 2,000-text chunks; (iii) the engine is
started with limit_mm_per_prompt image/video 0, as score_bank_ext.py; (iv) anchors are scored after the population rows instead
of appended to them (same engine run).

Population = va/patent_outcome_population.csv.gz (build_patent_outcome_inputs.py), the rows whose split is in JUDGE_SPLITS
(eval + test: 11,935 rows), in file order, cut into shards of --chunk rows: <out>/<NAME>_shard<k>.npz with X (rows x 30),
V (rows x 8), ids, groups, a_names, v_names, na_rate, judge; <out>/<NAME>_anchors.npz; <out>/<NAME>_manifest.json pins the item
list, chunking, criteria, system prompt and sources, and a change aborts; <out>/<NAME>_meta.json (item_ids, item_groups, a_names,
v_names, ys={"granted": label}, item_splits, per-criterion NA / collapse report, anchor battery) is written once every shard
exists. A finished shard is never rescored (resumable).

Run on the GPU box (see run_score_patent_outcome_bank.sh):
  NR_REPO=<repo> GEMMA4_PATH=<model dir> CUDA_VISIBLE_DEVICES=<card> <gemma4 env>/bin/python score_patent_outcome_bank.py --util .55
  --build-only        prompt counts and one sample prompt (CPU)
  --fake-judge        CPU test of the shard layout: deterministic pseudo tokens instead of the judge; needs an --out of its own
"""
from __future__ import annotations

import argparse, ast, csv, gzip, hashlib, importlib.util, json, os, random, sys, time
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
REPO = Path(os.environ.get("NR_REPO", HERE.parents[3]))
sys.path.insert(0, str(REPO / "methods/taste_decomposition/rung2/pools_ext"))
from score_bank_ext import names_from  # noqa: E402

MAPS = REPO / "methods/taste_decomposition/closure/patents_claimonly/score_gemma_maps.py"        # the claim-only scorer of record
SPECIES = REPO / "methods/taste_decomposition/closure/patents_claimonly/patents_claimonly_r0_species.json"
V3 = REPO / "datasets/patents/build_patents_v3_claimonly.py"                                    # feats (the claim-only V block)
POP = HERE / "patent_outcome_population.csv.gz"
OUT = "datasets/patents/patent_outcome/va/bank_gemma4"                                          # relative to the repo
NAME, YKEY = "patent_outcome", "granted"
PERSONA_KEY = "patents_claimonly"                                                                 # PERSONA key of the claim-only scorer
JUDGE_SPLITS = ("eval", "test")                                                                 # the dense model's held-out rows
GEMMA4 = os.environ.get("GEMMA4_PATH", "/lfs/skampere3/0/shared_hf_cache/models--google--gemma-4-31b-it")
csv.field_size_limit(10 ** 9)
md5 = lambda p: hashlib.md5(Path(p).read_bytes()).hexdigest()
sha = lambda s: hashlib.sha256(s.encode()).hexdigest()


def fn_node(path, fn_name):
    src = Path(path).read_text(); tree = ast.parse(src)
    return src, next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fn_name)


def fn_stmts(path, fn_name, starts):
    """statements of the top-level function `fn_name` of `path` whose source text starts with one of `starts` -> compiled code"""
    src, fn = fn_node(path, fn_name); out = {}
    for node in ast.walk(fn):
        if isinstance(node, ast.stmt):
            s = ast.get_source_segment(src, node) or ""
            for p in starts:
                if s.startswith(p) and p not in out:
                    out[p] = compile(ast.Module([node], []), str(path), "exec")
    missing = [p for p in starts if p not in out]
    assert not missing, f"{path}: {fn_name}() has no statement starting with {missing}"
    return out


def content_expr(path, fn_name):
    """the one f-string that builds the judge message ({"content": f"..."}) inside `fn_name`, compiled as an expression"""
    _, fn = fn_node(path, fn_name)
    ex = [v for n in ast.walk(fn) if isinstance(n, ast.Dict) for k, v in zip(n.keys, n.values)
          if isinstance(k, ast.Constant) and k.value == "content" and isinstance(v, ast.JoinedStr)]
    assert len(ex) == 1, f"{path}: {fn_name}() has {len(ex)} content f-strings"
    return compile(ast.Expression(ex[0]), str(path), "eval")


def arg_default(path, flag):
    """the default of an argparse option of the scorer's main()"""
    _, fn = fn_node(path, "main")
    for n in ast.walk(fn):
        if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument" and n.args and isinstance(n.args[0], ast.Constant) and n.args[0].value == flag:
            return next(ast.literal_eval(k.value) for k in n.keywords if k.arg == "default")
    raise KeyError(flag)


def rank_auc(y, s):
    y = np.asarray(y, int); s = np.asarray(s, float); ok = ~np.isnan(s); y, s = y[ok], s[ok]
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    r = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]; n1 = int(y.sum()); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


class Judge:
    """the claim-only scorer's criteria, persona, system prompt, blocks, truncation, prompt, parser, sampling and anchors"""

    def __init__(self):
        self.M = names_from(MAPS, ["PERSONA", "TRUNC_SRC", "TRUNC_HEAD", "TRUNC_TAIL", "TRUNC_MARK", "bank_trunc", "NUM", "K_ANCHOR", "SEED",
                                   "sys_prompt", "parse_tok", "scramble"])
        persona, noun = self.M["PERSONA"][PERSONA_KEY]
        self.job = dict(persona=persona, noun=noun)
        sel = json.loads(SPECIES.read_text())["selected"]
        ns = dict(sel=sel); exec(fn_stmts(MAPS, "build_job", ["crits = ["])["crits = ["], ns); self.crits = ns["crits"]
        st = fn_stmts(MAPS, "main", ["SYS = sys_prompt(", "blocks = [", "sp = SamplingParams(", "rng = random.Random(SEED)", "pos = [", "neg = [",
                                     "a_texts, a_tags = [], []", "for _ in range(K_ANCHOR):"])
        self.st = st
        ns = dict(sys_prompt=self.M["sys_prompt"], j=self.job); exec(st["SYS = sys_prompt("], ns); self.sys = ns["SYS"]
        ns = dict(crits=self.crits); exec(st["blocks = ["], ns); self.blocks = ns["blocks"]
        self.expr = content_expr(MAPS, "main")
        self.parse = self.M["parse_tok"]; self.trunc = self.M["bank_trunc"]
        self.max_model_len = int(arg_default(MAPS, "--max-model-len"))
        self.a_names = [c["name"] for c in self.crits]; self.a_ids = [c["id"] for c in self.crits]
        assert len(set(self.a_names)) == len(self.a_names), "criterion names are not unique"
        F = names_from(V3, ["DEP", "feats"]); self.feats = F["feats"]
        self.v_names = list(self.feats("x", float("nan")).keys())

    def prompt(self, text, block):
        return eval(self.expr, {"SYS": self.sys, "j": self.job, "f": self.trunc(text), "b": block})

    def convs(self, rows):
        return [[{"role": "user", "content": self.prompt(r["claim"], b)}] for r in rows for b in self.blocks]

    def V(self, rows):
        return np.array([[self.feats(r["claim"], float("nan"))[k] for k in self.v_names] for r in rows], dtype=float)

    def anchors(self, rows):
        """the scorer's anchor statements executed on the judged rows (text = claim, judgement = label)"""
        ns = dict(random=random, SEED=self.M["SEED"], K_ANCHOR=self.M["K_ANCHOR"], scramble=self.M["scramble"],
                  rows=[dict(text=r["claim"], judgement=r["label"]) for r in rows])
        for k in ("rng = random.Random(SEED)", "pos = [", "neg = [", "a_texts, a_tags = [], []", "for _ in range(K_ANCHOR):"):
            exec(self.st[k], ns)
        return ns["a_texts"], ns["a_tags"]

    def sampling(self, SamplingParams):
        ns = dict(SamplingParams=SamplingParams); exec(self.st["sp = SamplingParams("], ns); return ns["sp"]


def load_population(path=POP, splits=JUDGE_SPLITS):
    with gzip.open(path, "rt", newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows and {"id", "group", "split", "label", "claim"} <= set(rows[0]), f"{path}: columns {list(rows[0]) if rows else None}"
    assert len({r["id"] for r in rows}) == len(rows), "duplicate ids"
    return [r for r in rows if r["split"] in splits]


def fake_chat(convs, sp=None, use_tqdm=False):
    """--fake-judge: a deterministic token per prompt (layout test only)"""
    class O:
        def __init__(self, t):
            self.outputs = [type("C", (), {"text": t})()]
    toks = [str(i) for i in range(11)] + ["NA"]
    return [O(toks[int(hashlib.md5(c[0]["content"].encode()).hexdigest(), 16) % len(toks)]) for c in convs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--population", default=str(POP)); ap.add_argument("--out", default=OUT, help="output directory, relative to the repo or absolute")
    ap.add_argument("--util", type=float, default=0.55, help="this engine's OWN share of the card"); ap.add_argument("--max-num-seqs", type=int, default=256)
    ap.add_argument("--chunk", type=int, default=1000, help="rows per shard")
    ap.add_argument("--build-only", action="store_true"); ap.add_argument("--fake-judge", action="store_true")
    a = ap.parse_args()
    J = Judge(); rows = load_population(a.population); k = len(J.blocks)
    out = REPO / a.out; shards = [rows[s:s + a.chunk] for s in range(0, len(rows), a.chunk)]
    a_texts, a_tags = J.anchors(rows)
    from collections import Counter
    L = [len(r["claim"]) for r in rows]
    print(f"[{NAME}] {len(rows)} rows {dict(Counter(r['split'] for r in rows))}, positives {sum(r['label'] == '1' for r in rows)}, groups "
          f"{len({r['group'] for r in rows})}; criteria {k}; prompts {len(rows) * k} in {len(shards)} shards of <= {a.chunk} rows + anchors "
          f"{len(a_texts)} texts x {k} = {len(a_texts) * k}; claims over {J.M['TRUNC_SRC']} characters (middle omitted by bank_trunc) "
          f"{sum(x > J.M['TRUNC_SRC'] for x in L)}; max_model_len {J.max_model_len}", flush=True)
    if a.build_only:
        c = J.convs(rows[:1])
        assert len(c) == k
        print(f"V block {J.V(rows[:3]).shape} {J.v_names}; criteria file {SPECIES.name} md5 {md5(SPECIES)}; system prompt sha256 {sha(J.sys)[:16]}")
        print("----- sample prompt (row 1, criterion 1) -----\n" + c[0][0]["content"])
        return
    if a.fake_judge:
        assert out.resolve() != (REPO / OUT).resolve(), "--fake-judge must not write into the real bank directory"
    out.mkdir(parents=True, exist_ok=True)
    ids = [r["id"] for r in rows]
    man = dict(population=str(Path(a.population).resolve()).split("norm-research/")[-1], judge_splits=list(JUDGE_SPLITS), n_items=len(rows), chunk=a.chunk,
               n_shards=len(shards), item_ids_sha256=sha("\n".join(ids)), criteria=J.a_names, criteria_ids=J.a_ids, species=SPECIES.name,
               species_md5=md5(SPECIES), sys_sha256=sha(J.sys), blocks_sha256=sha("\n\x00".join(J.blocks)), noun=J.job["noun"],
               n_anchor_texts=len(a_texts), anchors_sha256=sha("\x00".join(a_texts)), sources={p.name: md5(p) for p in (MAPS, V3)},
               fake_judge=bool(a.fake_judge))
    mf = out / f"{NAME}_manifest.json"
    if mf.exists():
        old = json.loads(mf.read_text()); diff = {kk: (old.get(kk), v) for kk, v in man.items() if old.get(kk) != v}
        assert not diff, f"{mf}: the population, chunking, criteria, prompt or a source scorer changed since the shards were written {diff}; use a new --out"
    else:
        mf.write_text(json.dumps(man, indent=1))
    todo = [si for si in range(len(shards)) if not (out / f"{NAME}_shard{si}.npz").exists()]
    af = out / f"{NAME}_anchors.npz"
    print(f"[{NAME}] {len(shards) - len(todo)} shards done, {len(todo)} to score, anchors {'done' if af.exists() else 'to score'} -> {out}", flush=True)
    if a.fake_judge:
        model, chat = "fake-judge (layout test, not a judge)", fake_chat
    elif todo or not af.exists():
        p_ = Path(GEMMA4); model = str(sorted((p_ / "snapshots").iterdir())[-1]) if (p_ / "snapshots").exists() else str(p_)
        from vllm import LLM, SamplingParams
        llm = LLM(model=model, dtype="bfloat16", gpu_memory_utilization=a.util, max_model_len=J.max_model_len,
                  enable_prefix_caching=True, trust_remote_code=True, max_num_seqs=a.max_num_seqs, limit_mm_per_prompt={"image": 0, "video": 0})
        sp = J.sampling(SamplingParams); chat = lambda c: llm.chat(c, sp, use_tqdm=False)
    else:
        model = None
    for si in todo:
        sr = shards[si]; t0 = time.time()
        outs = chat(J.convs(sr))
        X = np.array([J.parse(o.outputs[0].text) for o in outs], dtype=float).reshape(len(sr), k)
        V = J.V(sr); na = float(np.isnan(X).mean())
        f = out / f"{NAME}_shard{si}.npz"; tmp = out / f"{NAME}_shard{si}.tmp.npz"
        np.savez_compressed(tmp, X=X, V=V, ids=np.array([r["id"] for r in sr], dtype=object), groups=np.array([r["group"] for r in sr], dtype=object),
                            a_names=np.array(J.a_names, dtype=object), v_names=np.array(J.v_names, dtype=object), na_rate=na, judge=np.array(model, dtype=object))
        os.replace(tmp, f)
        print(f"[{NAME}] shard {si + 1}/{len(shards)} rows {len(sr)} prompts {len(outs)} na={na:.3f} {time.time() - t0:.0f}s", flush=True)
    if not af.exists():
        outs = chat([[{"role": "user", "content": J.prompt(t, b)}] for t in a_texts for b in J.blocks])
        XA = np.array([J.parse(o.outputs[0].text) for o in outs], dtype=float).reshape(len(a_texts), k)
        tmp = out / f"{NAME}_anchors.tmp.npz"
        np.savez_compressed(tmp, Xanchor=XA, anchor_tags=np.array(a_tags, dtype=object), judge=np.array(model, dtype=object)); os.replace(tmp, af)
        print(f"[{NAME}] anchors {len(a_texts)} texts scored", flush=True)
    assert all((out / f"{NAME}_shard{si}.npz").exists() for si in range(len(shards)))
    zs = [np.load(out / f"{NAME}_shard{si}.npz", allow_pickle=True) for si in range(len(shards))]
    judges = sorted({str(z["judge"]) for z in zs}); Xall = np.vstack([z["X"] for z in zs]).astype(float)
    za = np.load(af, allow_pickle=True); XA = np.asarray(za["Xanchor"], float); tags = np.array([str(t) for t in za["anchor_tags"]])
    item = np.array([np.nanmean(r) if (~np.isnan(r)).any() else np.nan for r in XA])
    pv, nv, sv = item[tags == "anchor_pos"], item[tags == "anchor_neg"], item[tags == "anchor_scram"]
    anc = dict(k_per_class=int(J.M["K_ANCHOR"]), pos_mean=float(np.nanmean(pv)), neg_mean=float(np.nanmean(nv)), scram_mean=float(np.nanmean(sv)),
               pos_vs_neg_auc=rank_auc([1] * len(pv) + [0] * len(nv), np.concatenate([pv, nv])),
               coherent_vs_scrambled_auc=rank_auc([1] * (len(pv) + len(nv)) + [0] * len(sv), np.concatenate([pv, nv, sv])),
               anchor_rows_all_NA=int(np.isnan(XA).all(axis=1).sum()))
    anc["pass_scrambled"] = bool(anc["coherent_vs_scrambled_auc"] >= 0.70)
    per = {}
    for j, nm in enumerate(J.a_names):
        col = Xall[:, j]; ok = col[~np.isnan(col)]
        vals, cnts = (np.unique(ok, return_counts=True) if len(ok) else (np.array([]), np.array([])))
        per[nm] = dict(id=J.a_ids[j], na_rate=round(float(np.isnan(col).mean()), 4), modal_frac=round(float(cnts.max() / len(ok)), 4) if len(ok) else None,
                       collapsed=bool(len(ok) == 0 or len(vals) <= 1 or cnts.max() / len(ok) > 0.98))
    all_na = float(np.isnan(Xall).all(axis=1).mean())
    (out / f"{NAME}_meta.json").write_text(json.dumps(dict(
        meta=dict(task=NAME, **man, judge=judges, label="granted = the application was granted (vs abandoned); see build_patent_outcome_inputs.py",
                  group="group (applications sharing a normalized abstract)", conventions="criteria, persona, SYS, blocks, bank_trunc, prompt, parse_tok, "
                  "sampling, anchors: closure/patents_claimonly/score_gemma_maps.py by name; V: build_patents_v3_claimonly.feats"),
        n_items=len(rows), n_criteria=k, a_names=J.a_names, v_names=J.v_names, per_criterion=per, n_collapsed=int(sum(v["collapsed"] for v in per.values())),
        rows_all_NA_rate=all_na, INTERRUPTED_GENERATION_SUSPECTED=bool(all_na > 0.02 or anc["anchor_rows_all_NA"] > 0), anchors=anc,
        ys={YKEY: [int(r["label"]) for r in rows]}, item_ids=ids, item_groups=[r["group"] for r in rows], item_splits=[r["split"] for r in rows]), indent=1))
    print(f"[{NAME}] judge {judges}; collapsed {sum(v['collapsed'] for v in per.values())}; rows all NA {all_na:.4f}; anchors {json.dumps(anc)}\n"
          "PATENT_OUTCOME_BANK_DONE", flush=True)


if __name__ == "__main__":
    main()
