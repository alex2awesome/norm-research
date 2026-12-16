#!/usr/bin/env python3
"""Reddit awards on r/WritingPrompts stories (Fiction, task wp_award): judge the frame rows (the eval + test rows of
va/wp_award_population.csv.gz) on the 45-criterion story bank of cw_community with Gemma-4-31B, ONE offline vLLM batch job that
writes shards and exits, in the shard layout that tasks2.load_shards / shard_frame read.

Nothing of the judge prompt is retyped. From the sibling's scorer methods/taste_decomposition/closure/cw_community/
stage0_score_ext_gemma.py (the scorer of the 6,600 extension rows of cw_community's population):
  SYS_CW, the truncation constants, _trunc, ctx, parse_tok      read by name (score_bank_ext.names_from)
  the bank, the criterion blocks, the prompt and the V block   = that file's own main() statements, executed on our rows:
      rubrics = [json.loads(l) for l in open(REPO / "datasets/creative-writing/va_bank_v2/rubrics_initial.jsonl") if l.strip()]
      blocks = [f"CRITERION: ...\\nDESCRIPTION: ...\\nGUIDANCE: ...\\n\\nAnswer with one token:" for m in rubrics]
      for r in df.itertuples(): c = ctx(r.prompt, r.story); for b in blocks: convs.append([{"role": "user", "content": f"{SYS_CW}\\n\\n{c}\\n\\n{b}"}])
      V = np.array([vf.feature_vector(str(s)) for s in df.story], dtype=float)        (vf = va_bank_v2/v_features.py)
The stories in the population file are already cleaned of non-content cues (build_wp_award_inputs.clean_story).
No mining campaign: base criteria only. Engine as score_bank_ext.py: GEMMA4_PATH (latest snapshot under it), bfloat16, temperature 0,
max 6 tokens, one prompt per item and criterion, prefix caching; max_model_len 6144 (the sibling scorer's default). The two Gemma-4
snapshots on sk3 share weights and tokenizer.json and render a single user turn to the same token ids (checked 2026-11-15).

Rows are taken in the population file's order and cut into shards of --chunk rows: <out>/<name>_shard<k>.npz with X (rows x 45),
V (rows x 15), ids, groups, a_names, v_names, na_rate. A finished shard is never rescored (resumable); the manifest
<out>/<name>_manifest.json pins the item list, chunk size, bank and scorer, and a change aborts. <out>/<name>_meta.json (item_ids,
item_groups, a_names, v_names, ys={"award": label}) is written once every shard exists.

Run on the GPU box (see run_score_wp_award_bank.sh):
  NR_REPO=<repo> GEMMA4_PATH=<model dir> CUDA_VISIBLE_DEVICES=<card> <gemma4 env>/bin/python score_wp_award_bank.py --util .55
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
REPO = Path(os.environ.get("NR_REPO", HERE.parents[3]))
sys.path.insert(0, str(REPO / "methods/taste_decomposition/rung2/pools_ext"))
from score_bank_ext import names_from  # noqa: E402

SCORER = REPO / "methods/taste_decomposition/closure/cw_community/stage0_score_ext_gemma.py"
BANK = REPO / "datasets/creative-writing/va_bank_v2/rubrics_initial.jsonl"
VF = REPO / "datasets/creative-writing/va_bank_v2/v_features.py"
POP = HERE / "wp_award_population.csv.gz"
OUT = "datasets/creative-writing/wp_award/va/bank_gemma4"          # relative to the repo
NAME, YKEY = "wp_award", "award"
FRAME_SPLITS = ("eval", "test")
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


class Frame:
    """the minimal DataFrame stand-in the original statements read: df.itertuples() -> rows with .prompt / .story; df.story"""
    def __init__(self, rows):
        self.rows = [type("Row", (), dict(prompt=r["prompt"], story=r["story"]))() for r in rows]
        self.story = [r["story"] for r in rows]

    def itertuples(self):
        return iter(self.rows)


class Judge:
    """the sibling scorer's bank, blocks, prompt and V features, applied to our rows"""

    def __init__(self):
        self.S = names_from(SCORER, ["SYS_CW", "TRUNCATE_SOURCE_CHARS", "TRUNCATE_HEAD_CHARS", "TRUNCATE_TAIL_CHARS", "TRUNCATION_MARKER",
                                     "CW_PROMPT_CHARS", "parse_tok", "_trunc", "ctx"])
        self.st = main_stmts(SCORER, ["rubrics = [", "blocks = [", "for r in df.itertuples():", "V = np.array("])
        ns = dict(self.S, REPO=REPO); exec(self.st["rubrics = ["], ns); exec(self.st["blocks = ["], ns)
        self.rubrics, self.blocks = ns["rubrics"], ns["blocks"]
        self.a_names = [m["name"] for m in self.rubrics]
        spec = importlib.util.spec_from_file_location("vf_wp_award", str(VF)); self.vf = importlib.util.module_from_spec(spec); spec.loader.exec_module(self.vf)
        self.v_names = list(self.vf.V_NAMES)

    def convs(self, rows):
        ns = dict(self.S, df=Frame(rows), blocks=self.blocks, convs=[]); exec(self.st["for r in df.itertuples():"], ns)
        return ns["convs"]

    def V(self, rows):
        ns = dict(self.S, df=Frame(rows), vf=self.vf); exec(self.st["V = np.array("], ns)
        return np.asarray(ns["V"], float)


def load_population(path):
    with gzip.open(path, "rt", newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows and {"id", "prompt_id", "prompt", "story", "text", "label", "split"} <= set(rows[0]), f"{path}: columns {list(rows[0]) if rows else None}"
    assert len({r["id"] for r in rows}) == len(rows), "duplicate ids"
    return [r for r in rows if r["split"] in FRAME_SPLITS]


def fake_chat(convs):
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
    ap.add_argument("--max-model-len", type=int, default=6144); ap.add_argument("--chunk", type=int, default=400, help="rows per shard")
    ap.add_argument("--build-only", action="store_true"); ap.add_argument("--fake-judge", action="store_true")
    a = ap.parse_args()
    J = Judge(); rows = load_population(a.population); k = len(J.blocks)
    out = REPO / a.out; shards = [rows[s:s + a.chunk] for s in range(0, len(rows), a.chunk)]
    from collections import Counter
    lim = J.S["TRUNCATE_SOURCE_CHARS"]
    print(f"[wp_award] frame rows {len(rows)} {dict(Counter(r['split'] for r in rows))}, positives {sum(r['label'] == '1' for r in rows)}, "
          f"groups {len({r['prompt_id'] for r in rows})}; criteria {k}; prompts {len(rows) * k} in {len(shards)} shards of <= {a.chunk} rows; "
          f"stories longer than {lim} characters (middle omitted by the original's _trunc): {sum(len(r['story'].strip()) > lim for r in rows)}", flush=True)
    if a.build_only:
        c = J.convs(rows[:1])
        assert len(c) == k and c[0][0]["content"] == f"{J.S['SYS_CW']}\n\n{J.S['ctx'](rows[0]['prompt'], rows[0]['story'])}\n\n{J.blocks[0]}"
        print(f"V block {J.V(rows[:3]).shape} {J.v_names[:4]} ...; bank {BANK.name} md5 {md5(BANK)}; scorer md5 {md5(SCORER)}")
        print("----- sample prompt (row 1, criterion 1) -----\n" + c[0][0]["content"][:2500])
        return
    if a.fake_judge:
        assert out.resolve() != (REPO / OUT).resolve(), "--fake-judge must not write into the real bank directory"
    out.mkdir(parents=True, exist_ok=True)
    ids = [r["id"] for r in rows]
    man = dict(population=str(Path(a.population).resolve()).split("norm-research/")[-1], frame_splits=list(FRAME_SPLITS), n_items=len(rows), chunk=a.chunk,
               n_shards=len(shards), item_ids_sha256=hashlib.sha256("\n".join(ids).encode()).hexdigest(), bank=BANK.name, bank_md5=md5(BANK),
               scorer=SCORER.name, scorer_md5=md5(SCORER), fake_judge=bool(a.fake_judge))
    mf = out / f"{NAME}_manifest.json"
    if mf.exists():
        old = json.loads(mf.read_text()); diff = {kk: (old.get(kk), v) for kk, v in man.items() if old.get(kk) != v}
        assert not diff, f"{mf}: the population, chunking, bank or scorer changed since the shards were written {diff}; use a new --out"
    else:
        mf.write_text(json.dumps(man, indent=1))
    todo = [si for si in range(len(shards)) if not (out / f"{NAME}_shard{si}.npz").exists()]
    print(f"[wp_award] {len(shards) - len(todo)} shards done, {len(todo)} to score -> {out}", flush=True)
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
        np.savez_compressed(tmp, X=X, V=V, ids=np.array([r["id"] for r in sr], dtype=object), groups=np.array([r["prompt_id"] for r in sr], dtype=object),
                            a_names=np.array(J.a_names, dtype=object), v_names=np.array(J.v_names, dtype=object), na_rate=na, judge=np.array(model, dtype=object))
        os.replace(tmp, f)
        print(f"[wp_award] shard {si + 1}/{len(shards)} rows {len(sr)} prompts {len(outs)} na={na:.3f} {time.time() - t0:.0f}s", flush=True)
    assert all((out / f"{NAME}_shard{si}.npz").exists() for si in range(len(shards)))
    judges = sorted({str(np.load(out / f"{NAME}_shard{si}.npz", allow_pickle=True)["judge"]) for si in range(len(shards))})
    (out / f"{NAME}_meta.json").write_text(json.dumps(dict(
        meta=dict(task="wp_award", **man, judge=judges, label="award = the story received a Reddit award (gilded or any award)",
                  group="prompt post (prompt_id)", conventions="SYS_CW / rubrics / blocks / ctx (6,000-char middle omission, 1,200-char prompt) / "
                  "parse_tok / V = stage0_score_ext_gemma.py, executed by name"),
        n_items=len(rows), n_criteria=k, a_names=J.a_names, v_names=J.v_names, ys={YKEY: [int(r["label"]) for r in rows]},
        item_ids=ids, item_groups=[r["prompt_id"] for r in rows], item_splits=[r["split"] for r in rows]), indent=1))
    print(f"[wp_award] judge {judges}; meta -> {out / (NAME + '_meta.json')}\nWP_AWARD_BANK_DONE", flush=True)


if __name__ == "__main__":
    main()
