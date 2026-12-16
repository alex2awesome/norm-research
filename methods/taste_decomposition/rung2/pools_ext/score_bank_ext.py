#!/usr/bin/env python3
"""Pool extension: score generated candidates AND the real pool items on each task's FROZEN
criteria bank with the judge of record (Gemma-4-31B), with the prompt construction of the task's
original scorers (system prompt, item context, criterion block, truncation, parse). The constants
and functions are read out of the original scorer files by name (ast), so nothing is retyped.

  base bank    one 1.0/0.5/0.0/NA token per criterion      -> X_base
  mined rounds one 0-10/NA token per A-routed criterion    -> X_mined (rounds in order)

Run on a GPU box:
  NR_REPO=<repo> CUDA_VISIBLE_DEVICES=<card> <gemma env>/bin/python score_bank_ext.py --task press_verdict \
      --sources qwen14b,phi4,codex --util .55
  --build-only prints counts and sample prompts (CPU, laptop).
-> bank_scores_<task>.npz (+ .report.json), resumable through bank_parts_<task>/
"""
from __future__ import annotations

import argparse, ast, csv, json, os, random, re, sys, time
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
TD = REPO / "methods/taste_decomposition"; CL = TD / "closure"
sys.path.insert(0, str(HERE))
import gen_spec as G  # noqa: E402

GEMMA4 = os.environ.get("GEMMA4_PATH", "/lfs/skampere2/0/shared_hf_cache/models--google--gemma-4-31b-it")
K_ANCHOR, SEED = 50, 20261111


def names_from(path, wanted, extra=None):
    """Execute only the top-level assignments / function defs named in `wanted` (in file order)."""
    src = Path(path).read_text(); tree = ast.parse(src); ns = {"re": re, "np": np, "json": json, **(extra or {})}
    for node in tree.body:
        tgts = []
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            t0 = node.targets[0]                     # plain name, or a tuple of names ("A, B = 1, 2")
            tgts = [t0.id] if isinstance(t0, ast.Name) else [e.id for e in getattr(t0, "elts", []) if isinstance(e, ast.Name)]
        elif isinstance(node, ast.FunctionDef):
            tgts = [node.name]
        if any(t in wanted for t in tgts):
            exec(compile(ast.Module([node], []), str(path), "exec"), ns)
    missing = [w for w in wanted if w not in ns]
    assert not missing, f"{path}: missing {missing}"
    return ns


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def routed(d_, pat, rounds, species_key, id_key, collapse_report=None):
    """A-routed mined criteria in routing-file order, restricted to ids present in the scores npz."""
    out = []
    for r in rounds:
        rt = json.loads((d_ / f"{pat % r}_routing_final.json").read_text())["final"]
        sp = json.loads((d_ / (species_key[0] % r)).read_text())[species_key[1]]
        defs = {c[id_key]: c for c in sp}
        cids = [str(s) for s in np.load(d_ / f"{pat % r}_scores.npz", allow_pickle=True)["crit_ids"]]
        collapsed = set()
        if collapse_report and (d_ / (collapse_report % r)).exists():
            rep = json.loads((d_ / (collapse_report % r)).read_text())
            collapsed = {k for k, v in rep["per_criterion"].items() if v.get("collapsed")}
        for x in rt:
            b = x["blind_id"]
            if x["final_route"] == "A" and b in cids and b not in collapsed:
                out.append(dict(col=f"A_round{r}:{b}", round=r, blind_id=b, name=defs[b]["name"], instruction=defs[b]["instruction"]))
    return out


BLOCK_D = lambda m: f"CRITERION: {m['name']}\nDESCRIPTION: {m.get('description', '')}\n\nAnswer with one token:"
BLOCK_I = lambda c: f"CRITERION: {c['name']}\nINSTRUCTION: {c['instruction']}\n\nAnswer with one token:"


def spec(task):
    """-> dict(base, mined, p_base(item, block), p_mined(item, block), parse_base, parse_mined, max_model_len)"""
    import tasks2 as T2
    if task in T2.REG:                                # second-wave tasks: the registry holds the port
        return T2.get(task)["spec"]()
    S = names_from(REPO / "datasets/va_gemma_banks/score_va_gemma_banks.py", ["SYS_HW", "parse_tok"])
    if task == "hashtagwars_verdict":
        d_ = CL / "maps_hw_si"; M = names_from(d_ / "score_gemma_maps.py", ["PERSONA", "NUM", "MAXCHARS", "sys_prompt", "parse_tok"])
        sysm = M["sys_prompt"](*M["PERSONA"][task]); noun = M["PERSONA"][task][1]
        return dict(base=jl(REPO / "datasets/humor/hashtagwars/va/rubrics.jsonl"),
                    mined=routed(d_, "hashtagwars_verdict_r%s", ("1", "2", "3", "4"), ("hashtagwars_verdict_r%s_species.json", "selected"), "blind_id"),
                    p_base=lambda it, b: f"{S['SYS_HW']}\n\n{it['text']}\n\n{b}",
                    p_mined=lambda it, b: f"{sysm}\n\n{noun}:\n{it['text'][:M['MAXCHARS']]}\n\n{b}",
                    parse_base=S["parse_tok"], parse_mined=M["parse_tok"], max_model_len=6144)
    if task == "aops_curation":
        A = names_from(REPO / "datasets/va_gemma_banks/score_scaleupC_banks.py", ["TRUNC_SRC", "TRUNC_HEAD", "TRUNC_TAIL", "TRUNC_MARK", "_trunc", "SYS_AOPS"])
        return dict(base=jl(REPO / "datasets/math/aops/va/rubrics.jsonl"), mined=[],
                    p_base=lambda it, b: f"{A['SYS_AOPS']}\n\nPROBLEM: {it['statement'][:1500]}\n\nFORUM SOLUTION:\n{A['_trunc'](it['body'])}\n\n{b}",
                    p_mined=None, parse_base=S["parse_tok"], parse_mined=None, max_model_len=8192)
    if task == "press_verdict":
        d_ = CL / "press_verdict"
        B = names_from(d_ / "score_press_base_gemma.py", ["ROLE", "ART", "ITEM", "SYS", "MAXCHARS", "parse_tok"])
        M = names_from(d_ / "score_gemma_maps.py", ["PERSONA", "NUM", "MAXCHARS", "sys_prompt", "parse_tok"])
        sysm = M["sys_prompt"](*M["PERSONA"][task]); noun = M["PERSONA"][task][1]
        return dict(base=json.load(open(d_ / "press_base_criteria.json")),
                    mined=routed(d_, "press_verdict_r%s", ("1", "2"), ("press_verdict_r%s_species.json", "selected"), "blind_id"),
                    p_base=lambda it, b: f"{B['SYS']}\n\n{B['ITEM'].upper()}:\n{it['text'][:B['MAXCHARS']]}\n\n{b}",
                    p_mined=lambda it, b: f"{sysm}\n\n{noun}:\n{it['text'][:M['MAXCHARS']]}\n\n{b}",
                    parse_base=B["parse_tok"], parse_mined=M["parse_tok"], max_model_len=4096)
    if task == "peer_verdict":
        B = names_from(REPO / "datasets/peer-review/vat_3y/score_va_gemma_3y.py", ["SYS", "parse_tok"])
        R = [names_from(CL / f"score_round{r}_gemma.py", ["SYS", "NUM", "parse_tok"]) for r in (1, 2, 3, 4)]
        assert len({r["SYS"] for r in R}) == 1, "peer mined rounds use different system prompts"
        return dict(base=jl(REPO / "datasets/peer-review/vat_3y/rubrics_peer154.jsonl"),
                    mined=routed(CL, "round%s", ("1", "2", "3", "4"), ("round%s_proposals_blinded.json", "criteria"), "id", collapse_report="round%s_score_report.json"),
                    p_base=lambda it, b: f"{B['SYS']}\n\nABSTRACT:\n{it['text'][:5000]}\n\n{b}",
                    p_mined=lambda it, b: f"{R[0]['SYS']}\n\nABSTRACT:\n{it['text'][:5000]}\n\n{b}",
                    parse_base=B["parse_tok"], parse_mined=R[0]["parse_tok"], max_model_len=4096)
    if task == "nc_responded":
        d_ = CL / "nc_responded"
        B = names_from(REPO / "datasets/notice-and-comment/v4/score_va_gemma_nc.py", ["SYS", "parse_tok"])
        M = names_from(d_ / "score_round_gemma.py", ["SYS", "NUM", "parse_tok"])
        return dict(base=jl(REPO / "datasets/notice-and-comment/v4/nc_rubrics.jsonl"),
                    mined=routed(d_, "round%s", ("1", "2", "3", "4", "5"), ("round%s_proposals_blinded.json", "criteria"), "id"),
                    p_base=lambda it, b: f"{B['SYS']}\n\nPUBLIC COMMENT:\n{it['text'][:4000]}\n\n{b}",
                    p_mined=lambda it, b: f"{M['SYS']}\n\nPUBLIC COMMENT:\n{it['text'][:4000]}\n\n{b}",
                    parse_base=B["parse_tok"], parse_mined=M["parse_tok"], max_model_len=4096)
    raise KeyError(task)


def render(task, p, body):
    """-> the population `text` of an item whose human-written part is `body`."""
    if task == "hashtagwars_verdict":
        return f'CONTEST HASHTAG: #{p["contest"]}\n\nTWEET: "{body}"'
    if task == "aops_curation":
        return f"Problem: {p['prompt']}\n\nSolution: {body}"     # dense rendering; the judge context uses statement + body
    return body


def load_items(task, sources):
    """real pool items + generated candidates -> list of dict(id, pool_id, kind, family, condition, body, text, ...)"""
    import tasks2 as T2
    if task in T2.REG:                                # reference rows (held-out human rows) + candidates of the task's pool set
        T = T2.get(task); pools = {p["pool_id"]: p for p in T["pools"]()}
        items = [dict(id=r["id"], pool_id="__ref__", kind="real", family="real", condition="real", **{k: v for k, v in r.items() if k != "id"}) for r in T["refs"]()]
        for r in T["cands"](sources):
            p = pools.get(r["pool_id"]); body = T["body"](p, r["text"]) if p is not None else ""
            if body:
                items.append(dict(id=r["cand_id"], pool_id=r["pool_id"], kind="gen", family=r["family"], condition=r["condition"], **T["item"](p, body)))
        return items + _xitems(task, sources)
    spec_ = json.load(open(HERE / f"pools_{task}.json")); pools = {p["pool_id"]: p for p in spec_["pools"]}; items = []
    for p in spec_["pools"]:
        for r in p["real"]:
            if task == "hashtagwars_verdict":
                body = r["text"].split('TWEET: "', 1)[1][:-1]; text = r["text"]
            else:
                body = r["text"]; text = render(task, p, body)
            items.append(dict(id=r["id"], pool_id=p["pool_id"], kind="real", family="real", condition="real", body=body, text=text, statement=p.get("prompt") or ""))
    for s in sources:
        if s == "codex":
            f = HERE / f"codex_out_{task}.jsonl"
            rows = [dict(cand_id=j["id"], pool_id=j["id"].split("_codex_")[0], family="codex", condition=j["id"].split("_codex_")[1], text=j["output"]) for j in jl(f)] if f.exists() else []
        else:
            f = HERE / f"candidates_{task}_{s}.csv"
            rows = list(csv.DictReader(open(f))) if f.exists() else []
        for r in rows:
            p = pools.get(r["pool_id"])
            if p is None:
                continue
            body = G.clean(task, r["text"])
            if not body:
                continue
            items.append(dict(id=r["cand_id"], pool_id=r["pool_id"], kind="gen", family=r["family"], condition=r["condition"], body=body,
                              text=render(task, p, body), statement=p.get("prompt") or ""))
    return items + _xitems(task, sources)


def _xitems(task, sources):
    """Cross-outcome study (2026-11-15): human items that carry ANOTHER outcome, scored by this task's models. A source named
    "x:<name>" is read through xoutcome.items(task, name), which returns item dicts in this task's own item format (id plus the
    fields its prompts and V features read). They are scored like candidates (kind "x", pool "__x__")."""
    out = []
    for s in sources:
        if s.startswith("x:"):
            XO = __import__("xbench" if s[2:].startswith("bench_") else "xoutcome")     # external benchmarks (side study) / cross-outcome sets
            out += [dict(pool_id="__x__", kind="x", family=s, condition="human", **it) for it in XO.items(task, s[2:])]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True); ap.add_argument("--sources", default="qwen14b,phi4,codex")
    ap.add_argument("--util", type=float, default=0.55); ap.add_argument("--max-num-seqs", type=int, default=128)
    ap.add_argument("--chunk", type=int, default=20000); ap.add_argument("--tag", default="open"); ap.add_argument("--build-only", action="store_true")
    a = ap.parse_args(); sp_ = spec(a.task)
    items = load_items(a.task, a.sources.split(","))
    base, mined = sp_["base"], sp_["mined"]
    bb = sp_.get("bb") or [BLOCK_D(m) for m in base]; bm = sp_.get("bm") or [BLOCK_I(c) for c in mined]
    # rows already judged under the open tag (the reference rows of a second-wave task) are copied, not judged again
    reuse, z0 = {}, None; prev = HERE / f"bank_scores_{a.task}__open.npz"
    if a.tag != "open" and prev.exists():
        z0 = np.load(prev, allow_pickle=True)
        if [str(n) for n in z0["base_names"]] == [m["name"] for m in base] and [str(c) for c in z0["mined_cols"]] == [c["col"] for c in mined]:
            p0 = {str(i): k for k, i in enumerate(z0["ids"])}; reuse = {it["id"]: p0[it["id"]] for it in items if it["id"] in p0}
    todo = [i for i, it in enumerate(items) if it["id"] not in reuse]; jitems = [items[i] for i in todo]
    P_base = [] if sp_.get("base_from") else [sp_["p_base"](it, b) for it in jitems for b in bb]
    P_mined = [sp_["p_mined"](it, b) for it in jitems for b in bm] if mined else []
    from collections import Counter
    print(f"[{a.task}] items {len(items)} {dict(Counter(i['family'] for i in items))} (judged now {len(jitems)}, copied from the open tag {len(reuse)}); base criteria {len(base)}, mined {len(mined)} "
          f"{dict(Counter(c['round'] for c in mined))}; prompts {len(P_base)} + {len(P_mined)}", flush=True)
    if a.build_only:
        g = next((i for i, it in enumerate(jitems) if it["kind"] == "gen"), 0)
        if P_base:
            print("----- base sample (first generated item, criterion 1) -----\n" + P_base[g * len(bb)][:1800])
        if P_mined:
            print("----- mined sample -----\n" + P_mined[g * len(bm)][:1800])
        return
    tag_ = a.sources.replace(",", "+")
    out = HERE / f"bank_scores_{a.task}__{a.tag}.npz"; parts = HERE / f"bank_parts_{a.task}__{a.tag}"; parts.mkdir(exist_ok=True)
    idf = parts / "ids.json"; ids_now = [i["id"] for i in items]
    assert not idf.exists() or json.loads(idf.read_text()) == ids_now, "item list changed since the parts were written; use a new --tag"
    idf.write_text(json.dumps(ids_now))
    p_ = Path(GEMMA4); model = str(sorted((p_ / "snapshots").iterdir())[-1]) if (p_ / "snapshots").exists() else str(p_)
    if P_base or P_mined:                             # a task whose scores are all reused (base_from, no mined rounds) loads no judge
        from vllm import LLM, SamplingParams
        llm = LLM(model=model, dtype="bfloat16", gpu_memory_utilization=a.util, max_model_len=sp_["max_model_len"],
                  enable_prefix_caching=True, trust_remote_code=True, max_num_seqs=a.max_num_seqs, limit_mm_per_prompt={"image": 0, "video": 0})
        sp = SamplingParams(temperature=0.0, max_tokens=6)
    else:
        model = f"none (every score reused from {sp_.get('base_from')})"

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
    if sp_.get("base_from"):                          # base block already scored under a sibling task with the same bank, text and prompt
        zb = np.load(HERE / f"bank_scores_{sp_['base_from']}__{a.tag}.npz", allow_pickle=True); pb = {str(i): k for k, i in enumerate(zb["ids"])}
        assert [str(n) for n in zb["base_names"]] == [m["name"] for m in base], "base bank differs from the sibling's"
        miss = [it["id"] for it in items if it["id"] not in pb and it["kind"] != "real"]; assert not miss, f"{len(miss)} candidates have no base scores under {sp_['base_from']}: {miss[:3]}"
        # a reference row without sibling scores keeps NaN here: its articulated score is the out-of-fold score on the stored bank, so the
        # recomputed base block is only a check, made on the reference rows that do have sibling scores
        Zb = np.asarray(zb["X_base"], float); Xb = np.vstack([Zb[pb[i]] if i in pb else np.full(Zb.shape[1], np.nan) for i in ids_now])
        print(f"[base] reused from {sp_['base_from']} for {sum(i in pb for i in ids_now)} of {len(ids_now)} items", flush=True)
    else:
        Xb = np.full((len(items), len(base)), np.nan); Xb[todo] = run(P_base, "base", sp_["parse_base"]).reshape(len(jitems), len(base))
    Xm = np.full((len(items), len(mined)), np.nan)
    if mined:
        Xm[todo] = run(P_mined, "mined", sp_["parse_mined"]).reshape(len(jitems), len(mined))
    for i, it in enumerate(items):                    # copied rows
        if it["id"] in reuse:
            Xm[i] = np.asarray(z0["X_mined"][reuse[it["id"]]], float)
            if not sp_.get("base_from"):
                Xb[i] = np.asarray(z0["X_base"][reuse[it["id"]]], float)
    O = lambda k: np.array([i[k] for i in items], dtype=object)
    np.savez_compressed(out, X_base=Xb, X_mined=Xm, ids=O("id"), pool_ids=O("pool_id"), kind=O("kind"), family=O("family"), condition=O("condition"),
                        base_names=np.array([m["name"] for m in base], dtype=object), mined_cols=np.array([c["col"] for c in mined], dtype=object))
    json.dump(dict(task=a.task, n_items=len(items), families=dict(Counter(i["family"] for i in items)), n_base=len(base), n_mined=len(mined),
                   na_base=float(np.isnan(Xb).mean()), na_mined=float(np.isnan(Xm).mean()) if mined else None, judge=model),
              open(HERE / f"bank_scores_{a.task}__{a.tag}.report.json", "w"), indent=1)
    print("EXT_BANK_DONE", a.task, flush=True)


if __name__ == "__main__":
    main()
