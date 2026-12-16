#!/usr/bin/env python3
"""Item-level articulability gap: VALIDATION of the annotator's stated differences (2026-09-24).

Every "difference" the contrastive pass stated is a candidate criterion. This step scores each
one with the judge of record on every item of the two sets it was meant to separate (the same
protocol the paper uses for criteria: score_banks.SYS / ITEM, one token 1.0 / 0.5 / 0.0 / NA,
temperature 0), and asks whether the criterion actually separates the sets on items the
annotator did NOT see when it stated the difference (the other contrastive batches). The same
is done for statements produced on the placebo split, which is the base rate of "differences"
an annotator will find between two random sets.

Readout per statement: in-batch AUC (items it was derived from; optimistic) and held-out AUC
(other batches), signed by the stated direction so > .5 means "separates the sets the way the
annotator said". Summary: distribution of held-out AUC for real vs placebo statements, and the
share of real statements whose held-out AUC exceeds the placebo 95th percentile.

Usage (gemma4 env, one GPU, stackable): python item_gap_validate.py --cell cw_community --backend codex
Output: outputs/item_gaps/<cell>/annot/validate_<backend>.json (+ scores npz)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
TD = HERE.parent
REPO = TD.parents[1]
OUT = REPO / "outputs" / os.environ.get("ITEM_GAPS_OUT", "item_gaps")  # ITEM_GAPS_OUT=item_gaps_v2 for the 200-item design


def _mod(path, alias):
    spec = importlib.util.spec_from_file_location(alias, str(path)); m = importlib.util.module_from_spec(spec)
    sys.modules[alias] = m; spec.loader.exec_module(m); return m


SB = _mod(TD / "metric_discovery_comparison" / "score_banks.py", "score_banks_mod")


def load(p):
    return [json.loads(l) for l in open(p)] if Path(p).exists() else []


def topic_of(groups):
    """Same coarse topic rule as item_gap_select.topic_of (contest / era / agency); '' when none."""
    g = [str(x) for x in groups]
    if len(set(g)) <= 60:
        return g
    if np.mean(["-" in x for x in g]) > 0.9:
        return [x.split("-")[0] for x in g]
    return [""] * len(g)


def auc_within(inA, x, strata):
    """Mann-Whitney AUC pooled within strata (weighted by n_pos * n_neg); None if no stratum has both."""
    num = den = 0.0
    for t in set(strata):
        m = strata == t
        if m.sum() < 4 or len(set(inA[m])) < 2:
            continue
        w = float((inA[m] == 1).sum() * (inA[m] == 0).sum())
        num += w * roc_auc_score(inA[m], x[m]); den += w
    return float(num / den) if den > 0 else None


def statements_from(contrastive_rows, split):
    out = []
    for r in contrastive_rows:
        if r.get("split") != split or not r.get("parsed"):
            continue
        for k, d in enumerate(r["parsed"].get("differences", []) or []):
            st = (d.get("statement") or "").strip()
            if not st:
                continue
            out.append({"split": split, "batch": r["batch"], "k": k, "statement": st, "direction": (d.get("direction") or "A").strip().upper()[:1],
                        "confidence": d.get("confidence"), "ids_A": r["ids_A"], "ids_B": r["ids_B"]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", action="append", required=True)
    ap.add_argument("--backend", default="codex")
    ap.add_argument("--util", type=float, default=0.40)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--max-chars", type=int, default=5000)
    a = ap.parse_args()

    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SB.GEMMA4)
    # same engine call as the description generator (d_pilot_gen.py): Gemma-4 is multimodal and, in this
    # vLLM, profiling with the default image budget dies ('NoneType' has no attribute 'size'); cap it at 0
    kw = dict(model=SB.GEMMA4, dtype="bfloat16", gpu_memory_utilization=a.util, max_model_len=a.max_model_len,
              enable_prefix_caching=True, trust_remote_code=True, max_num_seqs=48, max_num_batched_tokens=4096)
    try:
        llm = LLM(limit_mm_per_prompt={"image": 0, "audio": 0}, **kw)
    except Exception as e:  # noqa: BLE001
        print(f"[engine] limit_mm_per_prompt rejected ({type(e).__name__}); retrying without", flush=True)
        llm = LLM(**kw)
    sp = SamplingParams(temperature=0.0, max_tokens=6)

    for cell in a.cell:
        t0 = time.time()
        od = OUT / cell; ad = od / "annot"
        rows = load(ad / f"contrastive_{a.backend}.jsonl")
        sets = {"real": (load(od / "high.jsonl"), load(od / "articulable.jsonl")), "placebo": (load(od / "placebo_A.jsonl"), load(od / "placebo_B.jsonl"))}
        role, item, article = SB.ITEM[cell]
        sys_prompt = SB.SYS.format(role=role, item=item, article=article)
        result = {"cell": cell, "backend": a.backend, "splits": {}}
        for split, (A, B) in sets.items():
            stmts = statements_from(rows, split)
            if not stmts or not A or not B:
                result["splits"][split] = {"n_statements": len(stmts), "note": "nothing to validate"}; continue
            items = [(r["id"], r["text"], 1, r.get("group", "")) for r in A] + [(r["id"], r["text"], 0, r.get("group", "")) for r in B]
            ids = [i for i, _, _, _ in items]; texts = [t for _, t, _, _ in items]; inA = np.array([g for _, _, g, _ in items])
            topics = np.array(topic_of([t for _, _, _, t in items])); has_topic = bool(topics[0] != "")
            ycls = np.array([int(r["y"]) for r in A] + [int(r["y"]) for r in B])  # class strata: a property can mark tacit
            # items in opposite directions for preferred and not-preferred items (author, 2026-09-24), so pooled AUC can cancel
            yt = np.array([f"{c}|{t}" for c, t in zip(ycls, topics)])
            crit = [{"name": s["statement"][:120], "description": s["statement"]} for s in stmts]
            blocks = [SB.metric_block(m) for m in crit]
            overhead = max(len(tok(f"{sys_prompt}\n\n{item.upper()}:\n\n\n" + b).input_ids) for b in blocks)
            budget = a.max_model_len - overhead - 32
            convs = []
            for tx in texts:
                body = tx[:a.max_chars]; tids = tok(body, add_special_tokens=False).input_ids
                if len(tids) > budget:
                    body = tok.decode(tids[:budget], skip_special_tokens=True)
                head = f"{sys_prompt}\n\n{item.upper()}:\n{body}\n\n"
                convs += [[{"role": "user", "content": head + b}] for b in blocks]
            print(f"[validate/{cell}/{split}] {len(ids)} items x {len(crit)} statements = {len(convs):,} prompts", flush=True)
            outs = llm.chat(convs, sp)
            X = np.array([SB.parse_tok(o.outputs[0].text) for o in outs], dtype=float).reshape(len(ids), len(crit))
            np.savez_compressed(ad / f"validate_{a.backend}_{split}_scores.npz", X=X, ids=np.array(ids, dtype=object), inA=inA,
                                statements=np.array([s["statement"] for s in stmts], dtype=object))
            per = []
            for j, s in enumerate(stmts):
                x = X[:, j]; sign = 1 if s["direction"] == "A" else -1
                seen = set(s["ids_A"]) | set(s["ids_B"])
                held = np.array([i not in seen for i in ids]); m = np.isfinite(x)

                def auc(mask):
                    mm = mask & m
                    if mm.sum() < 20 or len(set(inA[mm])) < 2:
                        return None
                    return float(roc_auc_score(inA[mm], sign * x[mm]))
                mm = held & m
                per.append({**{k: s[k] for k in ("batch", "k", "statement", "direction", "confidence")},
                            "auc_in_batch": auc(~held), "auc_held_out": auc(held), "na_rate": float(np.isnan(x).mean()), "n_held_out": int(mm.sum()),
                            "auc_held_out_within_topic": auc_within(inA[mm], sign * x[mm], topics[mm]) if has_topic and mm.sum() >= 20 else None,
                            "auc_held_out_within_class": auc_within(inA[mm], sign * x[mm], ycls[mm]) if mm.sum() >= 20 else None,
                            "auc_held_out_within_class_topic": auc_within(inA[mm], sign * x[mm], yt[mm]) if has_topic and mm.sum() >= 20 else None,
                            "auc_held_out_negatives": (float(roc_auc_score(inA[mm & (ycls == 0)], sign * x[mm & (ycls == 0)])) if (mm & (ycls == 0)).sum() >= 20 and len(set(inA[mm & (ycls == 0)])) == 2 else None),
                            "auc_held_out_positives": (float(roc_auc_score(inA[mm & (ycls == 1)], sign * x[mm & (ycls == 1)])) if (mm & (ycls == 1)).sum() >= 20 and len(set(inA[mm & (ycls == 1)])) == 2 else None)})
            summ = lambda v: {"mean": float(v.mean()), "median": float(np.median(v)), "p95": float(np.percentile(v, 95)), "max": float(v.max()), "n": int(len(v))} if len(v) else None  # noqa: E731
            col = lambda k: np.array([p[k] for p in per if p.get(k) is not None])  # noqa: E731
            result["splits"][split] = {"n_statements": len(stmts), "n_items": len(ids), "per_statement": per, "has_topic": has_topic,
                                       "held_out_auc": summ(col("auc_held_out")), "held_out_auc_within_topic": summ(col("auc_held_out_within_topic")),
                                       "held_out_auc_within_class": summ(col("auc_held_out_within_class")), "held_out_auc_within_class_topic": summ(col("auc_held_out_within_class_topic")),
                                       "held_out_auc_negatives": summ(col("auc_held_out_negatives")), "held_out_auc_positives": summ(col("auc_held_out_positives"))}
        r, p = result["splits"].get("real", {}), result["splits"].get("placebo", {})
        if r.get("held_out_auc") and p.get("held_out_auc") and p["held_out_auc"]["p95"] is not None:
            thr = p["held_out_auc"]["p95"]
            result["share_real_statements_above_placebo_p95"] = float(np.mean([x["auc_held_out"] > thr for x in r["per_statement"] if x["auc_held_out"] is not None]))
            result["placebo_p95"] = thr
        for key in ("within_topic", "within_class", "within_class_topic", "negatives", "positives"):
            if r.get(f"held_out_auc_{key}") and p.get(f"held_out_auc_{key}"):
                thr = p[f"held_out_auc_{key}"]["p95"]
                result[f"share_real_statements_above_placebo_p95_{key}"] = float(np.mean([x[f"auc_held_out_{key}"] > thr for x in r["per_statement"] if x.get(f"auc_held_out_{key}") is not None]))
                result[f"placebo_p95_{key}"] = thr
        result["runtime_sec"] = round(time.time() - t0, 1)
        (ad / f"validate_{a.backend}.json").write_text(json.dumps(result, indent=1))
        print(json.dumps({k: v for k, v in result.items() if k != "splits"}), flush=True)
        for split, v in result["splits"].items():
            print(f"  {split}: n_statements {v.get('n_statements')} held-out AUC {v.get('held_out_auc')}", flush=True)


if __name__ == "__main__":
    main()
