#!/usr/bin/env python3
"""RUNG 2 E1 — score generated candidates AND the real pool items on the FROZEN articulated
bank of joke upvotes (jokes_community) or Math.SE answer votes (mathse_vote) with the judge of
record (Gemma-4-31B), byte-matching the record scorers:

  base bank   datasets/va_gemma_banks/score_scaleupC_banks.py  (SYS_JOKES / SYS_MATHSE, the
              cell's ctx, block "CRITERION/DESCRIPTION ... Answer with one token:",
              {1.0, 0.5, 0.0, NA} parse)                                   -> scale "bank"
  mined rounds closure/<cell>/score_gemma_maps.py (persona + noun system prompt, the same
              item view, block "CRITERION/INSTRUCTION ... Answer with one token:", 0-10 parse);
              criteria = the terminal-ledger columns: A-routed, non-collapsed (jokes
              gepa_targets COLLAPSED flags), GEPA winners swapped in (jokes), rounds in order.
Column order = the F2 adapter's bank order (V block is computed locally by the selector, not
here). Anchors: K real held-out pos / neg / scrambled per format, blinded in the same batch.

Run on sk2 (GPU 3):
  NR_REPO=/lfs/skampere2/0/alexspan/norm-research CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3 \
    $HOME/envs/gemma4/bin/python rung2_score_bank_e1.py --cell jokes --util .55
  --build-only prints the criteria counts and two sample prompts (CPU, laptop)."""
from __future__ import annotations

import argparse, csv, importlib.util, json, os, random, sys, time
from pathlib import Path

import numpy as np

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
import multiprocessing as _mp  # noqa: E402
try:
    _mp.set_start_method("spawn", force=True)
except RuntimeError:
    pass

REPO = Path(os.environ.get("NR_REPO", Path(__file__).resolve().parents[3]))
HERE = REPO / "methods/taste_decomposition/rung2"; CL = REPO / "methods/taste_decomposition/closure"
GEMMA4 = os.environ.get("GEMMA4_PATH", "/lfs/skampere2/0/shared_hf_cache/models--google--gemma-4-31b-it")
K_ANCHOR, SEED = 50, 20260911
CELL = {"jokes": dict(dir="jokes_community", pat="jokes_community_r%s", rounds=("1", "2", "3", "4", "5"), noun="JOKE",
                      persona="an expert comedy writer performing a measurement task", rubrics="datasets/humor/reddit_jokes/va/rubrics.jsonl",
                      gepa=True, max_model_len=4096),
        "mathse": dict(dir="mathse_vote", pat="mathse_vote_r%s", rounds=("1", "2", "3"), noun="ANSWER",
                       persona="an expert mathematician performing a measurement task", rubrics="datasets/math/stackexchange/va/rubrics.jsonl",
                       gepa=False, max_model_len=8192)}


def _mod(path, alias, extra=()):
    for p in extra:
        sys.path.insert(0, str(p))
    spec = importlib.util.spec_from_file_location(alias, str(path)); m = importlib.util.module_from_spec(spec)
    sys.modules[alias] = m; spec.loader.exec_module(m); return m


def snapshot(path):
    p = Path(path)
    if (p / "snapshots").exists():
        return str(sorted((p / "snapshots").iterdir())[-1])
    return str(p)


def load_items(cell):
    """candidates + real pool items -> list of dict(id, pool_id, kind, family, condition, text, title, body)"""
    spec = json.load(open(HERE / f"rung2_pools_{cell}.json")); items = []
    for p in spec["pools"]:
        for r in p["real"]:
            if cell == "jokes":
                items.append(dict(id=r["id"], pool_id=p["pool_id"], kind="real", family="real", condition="real", text=r["text"], title=p["prompt"], body=r["text"]))
            else:
                items.append(dict(id=r["id"], pool_id=p["pool_id"], kind="real", family="real", condition="real",
                                  text=f"QUESTION: {p['prompt']}\n\nANSWER:\n{r['text']}", title=p["prompt"], body=r["text"]))
    for f in sorted(HERE.glob(f"rung2_e1_candidates_{cell}_*.csv")):
        for r in csv.DictReader(open(f)):
            gen = (r["text"] or "").strip()
            if cell == "jokes":
                text = f"{r['prompt']} {gen}" if gen else r["prompt"]
            else:
                text = f"QUESTION: {r['prompt']}\n\nANSWER:\n{gen}"
            items.append(dict(id=r["cand_id"], pool_id=r["pool_id"], kind="gen", family=r["family"], condition=r["condition"], text=text, title=r["prompt"], body=gen))
    return spec, items


def load_criteria(cell):
    cfg = CELL[cell]; d_ = CL / cfg["dir"]
    base = [json.loads(l) for l in open(REPO / cfg["rubrics"]) if l.strip()]
    collapsed, winners, variants = set(), {}, {}
    if cfg["gepa"]:
        tgt = json.loads((d_ / f"{cfg['dir']}_gepa_targets.json").read_text())
        collapsed = {(c["round"], c["blind_id"]) for c in tgt["criteria"] if c["COLLAPSED"]}
        winners = json.loads((d_ / f"{cfg['dir']}_gepa_selection.json").read_text())["winners"]
        variants = {v["variant_id"]: v for v in json.loads((d_ / f"{cfg['dir']}_gepa_variants.json").read_text())["variants"]}
    mined = []
    for r in cfg["rounds"]:
        rt, sp = d_ / f"{cfg['pat'] % r}_routing_final.json", d_ / f"{cfg['pat'] % r}_species.json"
        sc = d_ / f"{cfg['pat'] % r}_scores.npz"
        if not (rt.exists() and sp.exists()):
            continue
        sel = {c["blind_id"]: c for c in json.loads(sp.read_text())["selected"]}
        cids = [str(s) for s in np.load(sc, allow_pickle=True)["crit_ids"]] if sc.exists() else list(sel)
        for x in json.loads(rt.read_text())["final"]:
            if x["final_route"] != "A" or x["blind_id"] not in cids or (r, x["blind_id"]) in collapsed:
                continue
            c = sel[x["blind_id"]]; name, instr, src = c["name"], c["instruction"], "incumbent"
            tid = f"r{r}_{x['blind_id']}"
            if tid in winners and winners[tid] in variants:
                v = variants[winners[tid]]; name, instr, src = v["name"], v["instruction"], f"gepa_winner:{winners[tid]}"
            mined.append(dict(col=f"A_round{r}:{x['blind_id']}", round=r, blind_id=x["blind_id"], name=name, instruction=instr, source=src))
    return base, mined


def build_prompts(cell, items, base, mined, S2, MP):
    cfg = CELL[cell]
    if cell == "jokes":
        def ctx_base(it): return f'JOKE:\n"{it["text"]}"'
    else:
        def ctx_base(it): return f"QUESTION TITLE: {it['title'][:400]}\n\nANSWER:\n{S2._trunc(it['body'])}"
    sys_base = S2.SYS_JOKES if cell == "jokes" else S2.SYS_MATHSE
    blocks_base = [f"CRITERION: {m['name']}\nDESCRIPTION: {m['description']}\n\nAnswer with one token:" for m in base]
    sys_mined = MP.sys_prompt(cfg["persona"], cfg["noun"])
    blocks_mined = [f"CRITERION: {c['name']}\nINSTRUCTION: {c['instruction']}\n\nAnswer with one token:" for c in mined]
    if cell == "jokes":
        def ctx_mined(it): return MP.item_block(cfg["noun"], it["text"])
    else:
        def ctx_mined(it): return f"{cfg['noun']}:\n{MP.bank_trunc(it['text'])}"
    P_base = [f"{sys_base}\n\n{ctx_base(it)}\n\n{b}" for it in items for b in blocks_base]
    P_mined = [f"{sys_mined}\n\n{ctx_mined(it)}\n\n{b}" for it in items for b in blocks_mined]
    return P_base, P_mined


def anchors(cell, items, rng):
    """K real held-out pos/neg (not in pools) + scrambled, from the closure population."""
    import pandas as pd
    pop = pd.read_csv(CL / CELL[cell]["dir"] / f"{CELL[cell]['dir']}_population.csv")
    pop = pop[pop.dense_split.isin(["eval", "test"])]; used = {it["id"] for it in items}
    pop = pop[~pop.id.astype(str).isin(used)]
    pos = [str(t) for t in pop[pop.judgement == 1].text]; neg = [str(t) for t in pop[pop.judgement == 0].text]
    out, tags = [], []
    for _ in range(K_ANCHOR):
        p, n = rng.choice(pos), rng.choice(neg)
        words = " ".join([p, n]).split(); rng.shuffle(words); s = " ".join(words[:220])
        for t, tag in ((p, "anchor_pos"), (n, "anchor_neg"), (s, "anchor_scram")):
            if cell == "jokes":
                out.append(dict(id=f"__{tag}", text=t, title="", body=t))
            else:
                q, a = (t.split("\n\nANSWER:\n", 1) + [""])[:2] if "\n\nANSWER:\n" in t else ("", t)
                out.append(dict(id=f"__{tag}", text=t, title=q.removeprefix("QUESTION: ").strip(), body=a))
            tags.append(tag)
    return out, tags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True, choices=list(CELL)); ap.add_argument("--util", type=float, default=0.55)
    ap.add_argument("--max-num-seqs", type=int, default=128); ap.add_argument("--chunk", type=int, default=20000)
    ap.add_argument("--build-only", action="store_true")
    a = ap.parse_args(); cfg = CELL[a.cell]
    S2 = _mod(REPO / "datasets/va_gemma_banks/score_scaleupC_banks.py", "e1_s2", [REPO / "datasets/va_gemma_banks"])
    MP = _mod(CL / cfg["dir"] / "score_gemma_maps.py", "e1_maps", [CL / cfg["dir"]])
    VA = sys.modules["score_va_gemma_banks"]
    spec, items = load_items(a.cell); base, mined = load_criteria(a.cell)
    rng = random.Random(SEED); anc, atags = anchors(a.cell, items, rng)
    allit = items + anc
    P_base, P_mined = build_prompts(a.cell, allit, base, mined, S2, MP)
    print(f"[{a.cell}] items {len(items)} (real {sum(i['kind']=='real' for i in items)}, gen {sum(i['kind']=='gen' for i in items)}) + anchors {len(anc)}; "
          f"base criteria {len(base)}, mined {len(mined)} ({sum(c['source']!='incumbent' for c in mined)} GEPA winners); prompts {len(P_base)} + {len(P_mined)}", flush=True)
    if a.build_only:
        print("----- base sample -----\n" + P_base[0][:1500] + "\n----- mined sample -----\n" + P_mined[0][:1500]); return
    out = HERE / f"rung2_e1_bank_scores_{a.cell}.npz"; parts = HERE / f"rung2_e1_bank_parts_{a.cell}"; parts.mkdir(exist_ok=True)
    from vllm import LLM, SamplingParams
    llm = LLM(model=snapshot(GEMMA4), dtype="bfloat16", gpu_memory_utilization=a.util, max_model_len=cfg["max_model_len"],
              enable_prefix_caching=True, trust_remote_code=True, max_num_seqs=a.max_num_seqs, limit_mm_per_prompt={"image": 0, "video": 0})
    sp = SamplingParams(temperature=0.0, max_tokens=6)

    def run(prompts, tag, parse):
        vals = []
        for s in range(0, len(prompts), a.chunk):
            f = parts / f"{tag}_{s}.npy"
            if f.exists():
                vals.append(np.load(f)); continue
            t0 = time.time(); outs = llm.chat([[{"role": "user", "content": c}] for c in prompts[s:s + a.chunk]], sp, use_tqdm=False)
            v = np.array([parse(o.outputs[0].text) for o in outs], dtype=float); np.save(f, v); vals.append(v)
            print(f"[{tag}] {min(s + a.chunk, len(prompts))}/{len(prompts)} {time.time() - t0:.0f}s na={np.isnan(v).mean():.3f}", flush=True)
        return np.concatenate(vals)
    Xb = run(P_base, "base", VA.parse_tok).reshape(len(allit), len(base))
    Xm = run(P_mined, "mined", MP.parse_tok).reshape(len(allit), len(mined)) if mined else np.zeros((len(allit), 0))
    n = len(items)
    np.savez_compressed(out, X_base=Xb[:n], X_mined=Xm[:n], anchor_X_base=Xb[n:], anchor_X_mined=Xm[n:], anchor_tags=np.array(atags, dtype=object),
                        ids=np.array([i["id"] for i in items], dtype=object), pool_ids=np.array([i["pool_id"] for i in items], dtype=object),
                        kind=np.array([i["kind"] for i in items], dtype=object), family=np.array([i["family"] for i in items], dtype=object),
                        condition=np.array([i["condition"] for i in items], dtype=object),
                        base_names=np.array([m["name"] for m in base], dtype=object), mined_cols=np.array([c["col"] for c in mined], dtype=object),
                        mined_names=np.array([c["name"] for c in mined], dtype=object), mined_source=np.array([c["source"] for c in mined], dtype=object))
    # anchor readout per format (descriptive)
    from sklearn.metrics import roc_auc_score
    t = np.array(atags); rep = {}
    for nm, A in (("base", Xb[n:]), ("mined", Xm[n:])):
        if A.shape[1] == 0:
            continue
        m = np.nanmean(A, axis=1); coh = t != "anchor_scram"; pn = t[coh] == "anchor_pos"
        rep[nm] = dict(coh_vs_scram=float(roc_auc_score(coh.astype(int), np.nan_to_num(m, nan=np.nanmedian(m)))),
                       pos_vs_neg=float(roc_auc_score(pn.astype(int), np.nan_to_num(m[coh], nan=np.nanmedian(m)))), na=float(np.isnan(A).mean()))
    json.dump(dict(cell=a.cell, n_items=n, n_real=int(sum(i["kind"] == "real" for i in items)), n_base=len(base), n_mined=len(mined), anchors=rep,
                   judge=snapshot(GEMMA4)), open(HERE / f"rung2_e1_bank_scores_{a.cell}.report.json", "w"), indent=1)
    print("E1_BANK_DONE", json.dumps(rep), flush=True)


if __name__ == "__main__":
    main()
