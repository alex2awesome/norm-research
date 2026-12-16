#!/usr/bin/env python3
"""Reedsy weekly short-story contest (Fiction, task reedsy_contest): judge the population on the 45-criterion creative-writing
bank with Gemma-4-31B and write the stored bank in the shard layout that tasks2.load_shards / shard_frame read.

Nothing of the judge prompt is retyped. It is the WritingPrompts story judge (cw_community: a writing prompt plus ONE complete
story), datasets/va_gemma_banks/score_va_gemma_banks.py, read by name:
  module level   SYS_CW, TRUNCATE_SOURCE_CHARS / _HEAD_ / _TAIL_, TRUNCATION_MARKER, CW_PROMPT_CHARS, _cw_trunc, parse_tok, load_module
  build_creative() statements, executed on our rows:
      vf = load_module(CW_DIR / "va_bank_v2/v_features.py", "vf_cw")
      rubrics = [json.loads(l) for l in open(CW_DIR / "va_bank_v2/rubrics_initial.jsonl") if l.strip()]
      blocks = [CRITERION / DESCRIPTION / GUIDANCE block for m in rubrics]
      def ctx(r): "WRITING PROMPT: {r['prompt'][:1200]}\\n\\nSTORY:\\n{_cw_trunc(r['story'])}"   (6,000 chars: 3,600 head + marker + 2,400 tail)
      def vvec(r): vf.feature_vector(r["story"])                                              (15 V features of the full story)
  score_bank() statements: the prompt loop  for r in srows: c = bank["ctx"](r); for b in blocks: convs.append(f"{bank['sys']}\\n\\n{c}\\n\\n{b}")
                           and the V block  V = np.array([bank["vvec"](r) for r in srows], dtype=float)
  main(): the --max-model-len default (6144).
The same statements are byte-identical to closure/cw_community/stage0_score_ext_gemma.py (the cw_community extension scorer);
t2_reedsy.py --parity asserts both. Engine as score_bank_ext.py (so the candidates are judged under the same engine): GEMMA4_PATH
(latest snapshot under it), bfloat16, temperature 0, max 6 tokens, one prompt per item and criterion, prefix caching, max_num_seqs 128.
Departure from the original scorer: no anchor battery (3 rescored anchor rows per shard; a check that is not part of the stored
matrix; as score_bestpaper_bank.py); in its place the run prints the AUC of the row-mean judge score against the label.

Rows are taken in the population file's order and cut into shards of --chunk rows: <out>/<name>_shard<k>.npz with
X (rows x 45), V (rows x 15), ids, groups, a_names, v_names, na_rate, judge. A finished shard is never rescored (resumable); the
manifest <out>/<name>_manifest.json pins the item list, chunk size, bank and scorer, and a change aborts. <out>/<name>_meta.json
(item_ids, item_groups, a_names, v_names, ys={"recognised": label, "winner": kind == winner}) is written once every shard exists.

Run on the GPU box (see run_score_reedsy_bank.sh): ONE offline batch vLLM engine, which writes the shards and exits.
  NR_REPO=<repo> GEMMA4_PATH=<model dir> CUDA_VISIBLE_DEVICES=<card> <gemma4 env>/bin/python score_reedsy_bank.py --util .55
  --build-only        prompt counts and one sample prompt (CPU)
  --fake-judge        CPU test of the shard layout: deterministic pseudo tokens instead of the judge; needs an --out of its own
"""
from __future__ import annotations

import argparse, ast, csv, gzip, hashlib, json, os, sys, time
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

SCORER = REPO / "datasets/va_gemma_banks/score_va_gemma_banks.py"
CW_DIR = REPO / "datasets/creative-writing"
BANK = CW_DIR / "va_bank_v2/rubrics_initial.jsonl"           # the file build_creative() reads (md5 pinned in the manifest)
POP = HERE / "reedsy_population.csv.gz"
OUT = "datasets/creative-writing/reedsy_prompts/va/bank_gemma4"        # relative to the repo
NAME, YKEY = "reedsy_contest", "recognised"
GEMMA4 = os.environ.get("GEMMA4_PATH", "/lfs/skampere2/0/shared_hf_cache/models--google--gemma-4-31b-it")
csv.field_size_limit(10 ** 9)
md5 = lambda p: hashlib.md5(Path(p).read_bytes()).hexdigest()
MODULE = ["SYS_CW", "TRUNCATE_SOURCE_CHARS", "TRUNCATE_HEAD_CHARS", "TRUNCATE_TAIL_CHARS", "TRUNCATION_MARKER", "CW_PROMPT_CHARS",
          "_cw_trunc", "parse_tok", "load_module"]
BUILD = ["vf = load_module(", "rubrics = [", "blocks = [", "def ctx(r):", "def vvec(r):"]
LOOP = ["for r in srows:", "V = np.array([bank["]


def fn_stmts(path, fn_name, starts):
    """statements of function `fn_name` of `path` whose source text starts with one of `starts` -> compiled code (first match)"""
    src = Path(path).read_text(); tree = ast.parse(src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fn_name)
    out = {}
    for node in ast.walk(fn):
        if isinstance(node, ast.stmt) and node is not fn:
            s = ast.get_source_segment(src, node) or ""
            for p in starts:
                if s.startswith(p) and p not in out:
                    out[p] = compile(ast.Module([node], []), str(path), "exec")
    missing = [p for p in starts if p not in out]
    assert not missing, f"{path}: {fn_name}() has no statement starting with {missing}"
    return out


def arg_default(path, flag, fn_name="main"):
    """default of `ap.add_argument(flag, ..., default=X)` in fn_name() of path"""
    fn = next(n for n in ast.parse(Path(path).read_text()).body if isinstance(n, ast.FunctionDef) and n.name == fn_name)
    for node in ast.walk(fn):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument" and node.args and getattr(node.args[0], "value", None) == flag:
            return next(k.value.value for k in node.keywords if k.arg == "default")
    raise AssertionError(f"{path}: no add_argument({flag!r}) in {fn_name}()")


class Judge:
    """the WritingPrompts story judge's prompt, blocks and V features (score_va_gemma_banks.py), applied to our rows"""

    def __init__(self):
        self.S = names_from(SCORER, MODULE, extra={"sys": sys, "Path": Path})
        b = fn_stmts(SCORER, "build_creative", BUILD); self.loop = fn_stmts(SCORER, "score_bank", LOOP)
        ns = dict(self.S, CW_DIR=CW_DIR)
        for k in BUILD:
            exec(b[k], ns)
        self.ns = ns; self.rubrics, self.blocks, self.ctx, self.vvec = ns["rubrics"], ns["blocks"], ns["ctx"], ns["vvec"]
        self.bank = dict(sys=self.S["SYS_CW"], ctx=self.ctx, vvec=self.vvec)
        self.a_names = [m.get("name", "") for m in self.rubrics]; self.v_names = list(ns["vf"].V_NAMES)
        self.max_model_len = int(arg_default(SCORER, "--max-model-len"))

    def convs(self, rows):
        ns = dict(self.ns, srows=[dict(prompt=r["prompt"], story=r["story"]) for r in rows], bank=self.bank, blocks=self.blocks, convs=[])
        exec(self.loop["for r in srows:"], ns)
        return ns["convs"]

    def V(self, rows):
        ns = dict(self.ns, srows=[dict(prompt=r["prompt"], story=r["story"]) for r in rows], bank=self.bank)
        exec(self.loop["V = np.array([bank["], ns)
        return np.asarray(ns["V"], float)


def load_population(path):
    with gzip.open(path, "rt", newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows and {"id", "prompt", "story", "text", "label", "kind", "group", "split"} <= set(rows[0]), f"{path}: columns {list(rows[0]) if rows else None}"
    assert len({r["id"] for r in rows}) == len(rows), "duplicate ids"
    return rows


def rank_auc(y, s):
    y = np.asarray(y, int); s = np.asarray(s, float); ok = ~np.isnan(s); y, s = y[ok], s[ok]
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    r = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]; n1 = int(y.sum()); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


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
    ap.add_argument("--max-model-len", type=int, default=None, help="default: the original scorer's (6144)")
    ap.add_argument("--chunk", type=int, default=400, help="rows per shard")
    ap.add_argument("--build-only", action="store_true"); ap.add_argument("--fake-judge", action="store_true")
    a = ap.parse_args()
    J = Judge(); rows = load_population(a.population); k = len(J.blocks); mml = a.max_model_len or J.max_model_len
    out = REPO / a.out; shards = [rows[s:s + a.chunk] for s in range(0, len(rows), a.chunk)]
    from collections import Counter
    n_tr = sum(len(r["story"].strip()) > J.S["TRUNCATE_SOURCE_CHARS"] for r in rows)
    print(f"[reedsy] {len(rows)} rows {dict(Counter(r.get('sample', r['split']) for r in rows))}, positives {sum(r['label'] == '1' for r in rows)} "
          f"{dict(Counter(r['kind'] for r in rows))}, groups {len({r['group'] for r in rows})}; criteria {k}; prompts {len(rows) * k} in {len(shards)} shards "
          f"of <= {a.chunk} rows ({a.chunk * k} prompts); stories longer than {J.S['TRUNCATE_SOURCE_CHARS']:,} characters (head + tail cut of the "
          f"original): {n_tr}; max_model_len {mml}", flush=True)
    if a.build_only:
        c = J.convs(rows[:1])
        assert len(c) == k and c[0][0]["content"] == f"{J.S['SYS_CW']}\n\n{J.ctx(rows[0])}\n\n{J.blocks[0]}"
        print(f"V block {J.V(rows[:3]).shape} {J.v_names[:4]} ...; bank {BANK.name} md5 {md5(BANK)}; scorer md5 {md5(SCORER)}")
        print("----- sample prompt (row 1, criterion 1) -----\n" + c[0][0]["content"])
        return
    if a.fake_judge:
        assert out.resolve() != (REPO / OUT).resolve(), "--fake-judge must not write into the real bank directory"
    out.mkdir(parents=True, exist_ok=True)
    ids = [r["id"] for r in rows]
    man = dict(population=str(Path(a.population).resolve()).split("norm-research/")[-1], n_items=len(rows), chunk=a.chunk, n_shards=len(shards),
               item_ids_sha256=hashlib.sha256("\n".join(ids).encode()).hexdigest(), bank=BANK.name, bank_md5=md5(BANK), scorer=SCORER.name,
               scorer_md5=md5(SCORER), max_model_len=mml, fake_judge=bool(a.fake_judge))
    mf = out / f"{NAME}_manifest.json"
    if mf.exists():
        old = json.loads(mf.read_text()); diff = {kk: (old.get(kk), v) for kk, v in man.items() if old.get(kk) != v}
        assert not diff, f"{mf}: the population, chunking, bank or scorer changed since the shards were written {diff}; use a new --out"
    else:
        mf.write_text(json.dumps(man, indent=1))
    todo = [si for si in range(len(shards)) if not (out / f"{NAME}_shard{si}.npz").exists()]
    print(f"[reedsy] {len(shards) - len(todo)} shards done, {len(todo)} to score -> {out}", flush=True)
    if a.fake_judge:
        model, chat = "fake-judge (layout test, not a judge)", fake_chat
    elif todo:
        p_ = Path(GEMMA4); model = str(sorted((p_ / "snapshots").iterdir())[-1]) if (p_ / "snapshots").exists() else str(p_)
        from vllm import LLM, SamplingParams
        llm = LLM(model=model, dtype="bfloat16", gpu_memory_utilization=a.util, max_model_len=mml,
                  enable_prefix_caching=True, trust_remote_code=True, max_num_seqs=a.max_num_seqs, limit_mm_per_prompt={"image": 0, "video": 0})
        sp = SamplingParams(temperature=0.0, max_tokens=6); chat = lambda c: llm.chat(c, sp, use_tqdm=False)
    else:
        model = None
    parse = J.S["parse_tok"]
    for si in todo:
        sr = shards[si]; t0 = time.time()
        outs = chat(J.convs(sr))
        X = np.array([parse(o.outputs[0].text) for o in outs], dtype=float).reshape(len(sr), k)
        V = J.V(sr); na = float(np.isnan(X).mean())
        f = out / f"{NAME}_shard{si}.npz"; tmp = out / f"{NAME}_shard{si}.tmp.npz"
        np.savez_compressed(tmp, X=X, V=V, ids=np.array([r["id"] for r in sr], dtype=object), groups=np.array([r["group"] for r in sr], dtype=object),
                            a_names=np.array(J.a_names, dtype=object), v_names=np.array(J.v_names, dtype=object), na_rate=na, judge=np.array(model, dtype=object))
        os.replace(tmp, f)
        print(f"[reedsy] shard {si + 1}/{len(shards)} rows {len(sr)} prompts {len(outs)} na={na:.3f} {time.time() - t0:.0f}s", flush=True)
    assert all((out / f"{NAME}_shard{si}.npz").exists() for si in range(len(shards)))
    Z = [np.load(out / f"{NAME}_shard{si}.npz", allow_pickle=True) for si in range(len(shards))]
    judges = sorted({str(z["judge"]) for z in Z}); X = np.vstack([z["X"] for z in Z])
    assert [str(i) for z in Z for i in z["ids"]] == ids, "shard ids are not the population rows in order"
    y = [int(r["label"]) for r in rows]
    with np.errstate(all="ignore"):
        auc = rank_auc(y, np.nanmean(X, axis=1))
    (out / f"{NAME}_meta.json").write_text(json.dumps(dict(
        meta=dict(task="reedsy_contest", **man, judge=judges, label="recognised = winner or shortlisted in the weekly contest; winner = winner only",
                  group="contest", conventions="SYS_CW / blocks / ctx (prompt[:1200], 6,000-char head + tail story cut) / parse_tok / V = "
                                               "score_va_gemma_banks.py build_creative + score_bank, executed by name",
                  row_mean_auc=auc),
        n_items=len(rows), n_criteria=k, a_names=J.a_names, v_names=J.v_names,
        ys={YKEY: y, "winner": [int(r["kind"] == "winner") for r in rows]},
        item_ids=ids, item_groups=[r["group"] for r in rows], item_splits=[r["split"] for r in rows], item_samples=[r.get("sample", "") for r in rows]), indent=1))
    print(f"[reedsy] judge {judges}; NA {float(np.isnan(X).mean()):.4f}; AUC of the row-mean judge score against the label {auc:.4f} "
          f"(all {len(rows)} rows); meta -> {out / (NAME + '_meta.json')}\nREEDSY_BANK_DONE", flush=True)


if __name__ == "__main__":
    main()
