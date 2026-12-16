#!/usr/bin/env python3
"""Best-paper awards (Academia, task peer_bestpaper): judge the population on the 154-criterion peer bank with Gemma-4-31B and
write the stored bank in the shard layout that tasks2.load_shards / shard_frame read.

Nothing of the judge prompt is retyped. From the original Academia scorer datasets/peer-review/vat_3y/score_va_gemma_3y.py:
  SYS, metric_block, parse_tok, the V features (NUMTOK, SENT_RE, KW, v_features, V_NAMES)  read by name (score_bank_ext.names_from)
  the criterion blocks, the prompt and the 5,000-character truncation  = that file's own main() statements, executed on our rows:
      blocks=[metric_block(m) for m in metrics]
      for r in rows: f=r["text"][:5000]; for b in blocks: convs.append([{"role":"user","content":f"{SYS}\\n\\nABSTRACT:\\n{f}\\n\\n{b}"}])
      Vf=np.array([[v_features(r["text"])[n] for n in V_NAMES] for r in rows],dtype=float)
The bank is rubrics_peer154.jsonl (byte-identical to the file the original scorer reads on sk3, data/peer_review/rubrics.jsonl), with
the original's load_rubrics filter (rows with a name). Engine as score_bank_ext.py: GEMMA4_PATH (latest snapshot under it), bfloat16,
temperature 0, max 6 tokens, one prompt per item and criterion, prefix caching, max_model_len 4096 (the original's default).

Rows are taken in the population file's order and cut into shards of --chunk rows: <out>/<name>_shard<k>.npz with
X (rows x 154), V (rows x 17), ids, groups, a_names, v_names, na_rate. A finished shard is never rescored (resumable); the manifest
<out>/<name>_manifest.json pins the item list, chunk size, bank and scorer, and a change aborts. <out>/<name>_meta.json (item_ids,
item_groups, a_names, v_names, ys={"award": label}) is written once every shard exists.

Run on the GPU box (see run_score_bestpaper_bank.sh):
  NR_REPO=<repo> GEMMA4_PATH=<model dir> CUDA_VISIBLE_DEVICES=<card> <gemma4 env>/bin/python score_bestpaper_bank.py --util .55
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

VAT = REPO / "datasets/peer-review/vat_3y"
SCORER = VAT / "score_va_gemma_3y.py"
BANK = VAT / "rubrics_peer154.jsonl"
POP = HERE / "bestpaper_population.csv.gz"
OUT = "datasets/peer-review/best_papers/va/bank_gemma4"         # relative to the repo
NAME, YKEY = "best_papers_v2", "award"
GEMMA4 = os.environ.get("GEMMA4_PATH", "/lfs/skampere2/0/shared_hf_cache/models--google--gemma-4-31b-it")
csv.field_size_limit(10 ** 9)
md5 = lambda p: hashlib.md5(Path(p).read_bytes()).hexdigest()


def main_stmts(path, starts):
    """statements of the original scorer's main() whose source text starts with one of `starts` -> compiled code"""
    src = Path(path).read_text(); tree = ast.parse(src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    out = {}
    for node in ast.walk(fn):
        if isinstance(node, ast.stmt):
            s = ast.get_source_segment(src, node) or ""
            for p in starts:
                if s.startswith(p) and p not in out:
                    out[p] = compile(ast.Module([node], []), str(path), "exec")
    missing = [p for p in starts if p not in out]
    assert not missing, f"{path}: main() has no statement starting with {missing}"
    return out


class Judge:
    """the original scorer's prompt, blocks and V features, applied to our rows"""

    def __init__(self):
        self.S = names_from(SCORER, ["SYS", "metric_block", "parse_tok", "NUMTOK", "SENT_RE", "KW", "v_features", "V_NAMES"])
        self.st = main_stmts(SCORER, ["blocks=[", "for r in rows:", "Vf=np.array("])
        self.metrics = [m for m in (json.loads(l) for l in open(BANK) if l.strip()) if m.get("name")]
        ns = dict(self.S, metrics=self.metrics); exec(self.st["blocks=["], ns); self.blocks = ns["blocks"]
        self.a_names = [m["name"] for m in self.metrics]; self.v_names = list(self.S["V_NAMES"])

    def convs(self, rows):
        ns = dict(self.S, rows=[dict(text=r["text"]) for r in rows], blocks=self.blocks, convs=[]); exec(self.st["for r in rows:"], ns)
        return ns["convs"]

    def V(self, rows):
        ns = dict(self.S, rows=[dict(text=r["text"]) for r in rows]); exec(self.st["Vf=np.array("], ns)
        return np.asarray(ns["Vf"], float)


def load_population(path):
    with gzip.open(path, "rt", newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows and {"id", "text", "label", "group", "split"} <= set(rows[0]), f"{path}: columns {list(rows[0]) if rows else None}"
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
    ap.add_argument("--max-model-len", type=int, default=4096); ap.add_argument("--chunk", type=int, default=400, help="rows per shard")
    ap.add_argument("--build-only", action="store_true"); ap.add_argument("--fake-judge", action="store_true")
    a = ap.parse_args()
    J = Judge(); rows = load_population(a.population); k = len(J.blocks)
    out = REPO / a.out; shards = [rows[s:s + a.chunk] for s in range(0, len(rows), a.chunk)]
    from collections import Counter
    print(f"[bestpaper] {len(rows)} rows {dict(Counter(r.get('sample', r['split']) for r in rows))}, positives {sum(r['label'] == '1' for r in rows)}, "
          f"groups {len({r['group'] for r in rows})}; criteria {k}; prompts {len(rows) * k} in {len(shards)} shards of <= {a.chunk} rows "
          f"({a.chunk * k} prompts); rows longer than 5,000 characters (truncated by the original's slice): {sum(len(r['text']) > 5000 for r in rows)}", flush=True)
    if a.build_only:
        c = J.convs(rows[:1])
        assert len(c) == k and c[0][0]["content"] == f"{J.S['SYS']}\n\nABSTRACT:\n{rows[0]['text'][:5000]}\n\n{J.blocks[0]}"
        print(f"V block {J.V(rows[:3]).shape} {J.v_names[:4]} ...; bank {BANK.name} md5 {md5(BANK)}; scorer md5 {md5(SCORER)}")
        print("----- sample prompt (row 1, criterion 1) -----\n" + c[0][0]["content"])
        return
    if a.fake_judge:
        assert out.resolve() != (REPO / OUT).resolve(), "--fake-judge must not write into the real bank directory"
    out.mkdir(parents=True, exist_ok=True)
    ids = [r["id"] for r in rows]
    man = dict(population=str(Path(a.population).resolve()).split("norm-research/")[-1], n_items=len(rows), chunk=a.chunk, n_shards=len(shards),
               item_ids_sha256=hashlib.sha256("\n".join(ids).encode()).hexdigest(), bank=BANK.name, bank_md5=md5(BANK), scorer=SCORER.name,
               scorer_md5=md5(SCORER), fake_judge=bool(a.fake_judge))
    mf = out / f"{NAME}_manifest.json"
    if mf.exists():
        old = json.loads(mf.read_text()); diff = {kk: (old.get(kk), v) for kk, v in man.items() if old.get(kk) != v}
        assert not diff, f"{mf}: the population, chunking, bank or scorer changed since the shards were written {diff}; use a new --out"
    else:
        mf.write_text(json.dumps(man, indent=1))
    todo = [si for si in range(len(shards)) if not (out / f"{NAME}_shard{si}.npz").exists()]
    print(f"[bestpaper] {len(shards) - len(todo)} shards done, {len(todo)} to score -> {out}", flush=True)
    if a.fake_judge:
        model, chat = "fake-judge (layout test, not a judge)", fake_chat
    elif todo:
        p_ = Path(GEMMA4); model = str(sorted((p_ / "snapshots").iterdir())[-1]) if (p_ / "snapshots").exists() else str(p_)
        from vllm import LLM, SamplingParams
        llm = LLM(model=model, dtype="bfloat16", gpu_memory_utilization=a.util, max_model_len=a.max_model_len,
                  enable_prefix_caching=True, trust_remote_code=True, max_num_seqs=a.max_num_seqs, limit_mm_per_prompt={"image": 0, "video": 0})
        sp = SamplingParams(temperature=0.0, max_tokens=6); chat = lambda c: llm.chat(c, sp, use_tqdm=False)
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
        print(f"[bestpaper] shard {si + 1}/{len(shards)} rows {len(sr)} prompts {len(outs)} na={na:.3f} {time.time() - t0:.0f}s", flush=True)
    assert all((out / f"{NAME}_shard{si}.npz").exists() for si in range(len(shards)))
    judges = sorted({str(np.load(out / f"{NAME}_shard{si}.npz", allow_pickle=True)["judge"]) for si in range(len(shards))})
    (out / f"{NAME}_meta.json").write_text(json.dumps(dict(
        meta=dict(task="peer_bestpaper", **man, judge=judges, label="award = best-paper / outstanding-paper award at the venue-year",
                  group="venue_year", conventions="SYS / blocks / prompt / 5,000-char truncation / parse_tok / V = score_va_gemma_3y.py, executed by name"),
        n_items=len(rows), n_criteria=k, a_names=J.a_names, v_names=J.v_names, ys={YKEY: [int(r["label"]) for r in rows]},
        item_ids=ids, item_groups=[r["group"] for r in rows], item_splits=[r["split"] for r in rows], item_samples=[r.get("sample", "") for r in rows]), indent=1))
    print(f"[bestpaper] judge {judges}; meta -> {out / (NAME + '_meta.json')}\nBESTPAPER_BANK_DONE", flush=True)


if __name__ == "__main__":
    main()
