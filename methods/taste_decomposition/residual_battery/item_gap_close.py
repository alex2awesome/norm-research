#!/usr/bin/env python3
"""Item-level articulability gap: the CLOSE-THE-GAP test (2026-09-24 evening).

Do criteria proposed from the GAP contrast (high-tacit vs articulable items, per-item notes ->
synthesis) close more of the articulability gap than criteria proposed without that contrast?

Arms, each added to the task's certified bank and refit with the paper's aggregator (fit_arm:
grouped 5-fold OOF, linear + gradient-boosted heads):
  bank                    the record
  bank + gap-steered      the synthesis' candidate criteria (high-tacit and negative-gap groups)
  bank + contrastive      the annotator's contrastive statements on the real split (count-matched)
  bank + placebo          the annotator's contrastive statements on a RANDOM split (count-matched):
                          the base rate of "criteria" an annotator produces from any two sets
Every criterion is scored by the judge of record on EVERY E item (score_banks frame, one token
1.0 / 0.5 / 0.0 / NA, temperature 0), exactly as bank criteria are scored.

Leakage guard: every item the annotator saw (high, articulable, negative-gap, placebo A/B) is
dropped from the fit and the readout, so statements are tested on items they were not derived from.

Readouts (on the unseen items): AUC of VA per arm against the full model that defines the gap
(T or VAT, per summary.json), group-paired bootstrap of AUC(arm) - AUC(bank), closure share =
delta / gap, and LOCALIZATION: mean bits recovered (loss_VA_bank - loss_VA_arm) within terciles of
the ORIGINAL per-item gap (items.csv), i.e. does the new signal land on the tacit items?

Two phases so the judge runs in the gemma4 env and the fits in ai_usage:
  --phase score   (gemma4 env, one GPU, stackable)  -> annot/close_<backend>_scores.npz
  --phase readout (ai_usage env, CPU)               -> annot/close_<backend>.json (+ .md)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TD = HERE.parent
REPO = Path(os.environ.get("NR_REPO", TD.parents[1]))
OUT = REPO / "outputs" / os.environ.get("ITEM_GAPS_OUT", "item_gaps")  # ITEM_GAPS_OUT=item_gaps_v2 for the 200-item design
sys.path.insert(0, str(HERE))


def _mod(path, alias):
    spec = importlib.util.spec_from_file_location(alias, str(path)); m = importlib.util.module_from_spec(spec)
    sys.modules[alias] = m; spec.loader.exec_module(m); return m


def load(p):
    return [json.loads(l) for l in open(p) if l.strip()] if Path(p).exists() else []


def statements_from(rows, split):
    out = []
    for r in rows:
        if r.get("split") != split or not r.get("parsed"):
            continue
        for d in r["parsed"].get("differences", []) or []:
            st = (d.get("statement") or "").strip()
            if st:
                out.append(st)
    return out


def dedupe(xs):
    seen, out = set(), []
    for x in xs:
        k = " ".join(str(x).lower().split())
        if k and k not in seen:
            seen.add(k); out.append(str(x).strip())
    return out


def arms_for(cell, backend, seed=0):
    ad = OUT / cell / "annot"
    synth = json.loads((ad / f"synthesis_{backend}.json").read_text()) if (ad / f"synthesis_{backend}.json").exists() else {}
    gap = []
    for kind in ("high", "neggap"):
        s = (synth.get("groups", {}).get(kind) or {}).get("synthesis") or {}
        gap += [c for c in (s.get("candidate_criteria") or []) if isinstance(c, str)]
    gap = dedupe(gap)
    rows = load(ad / f"contrastive_{backend}.jsonl")
    real, plac = dedupe(statements_from(rows, "real")), dedupe(statements_from(rows, "placebo"))
    rng = np.random.default_rng(seed)
    k = len(gap)
    pick = lambda pool: list(np.array(pool, dtype=object)[rng.permutation(len(pool))[:k]]) if len(pool) > k else pool  # noqa: E731
    return {"gap": gap, "contrastive": pick(real), "placebo": pick(plac)}


def arms_from_features(cell, path):
    d = json.loads(Path(path).read_text()).get(cell) or {}
    return {k: dedupe(v) for k, v in d.items() if isinstance(v, list) and v}


def seen_ids(cell):
    od = OUT / cell; s = set()
    for f in ("high", "articulable", "neggap", "placebo_A", "placebo_B"):
        s |= {str(r["id"]) for r in load(od / f"{f}.jsonl")}
    return s


# ----------------------------------------------------------------------------------------------- score
def phase_score(a):
    SB = _mod(TD / "metric_discovery_comparison" / "score_banks.py", "score_banks_mod")
    import gzip
    ROWS = TD / "fusion" / "t0_rows"

    def load_ids_texts(cell):  # the E ledger order and texts, without importing the fusion stack into the judge env
        z = np.load(ROWS / f"{cell}.npz", allow_pickle=True); ids = [str(i) for i in z["ids"]]
        d = {}
        with gzip.open(ROWS / f"{cell}.texts.jsonl.gz", "rt", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                if "id" in r:
                    d[str(r["id"])] = r["text"]
                if "uid" in r:
                    d[str(r["uid"])] = r["text"]; d[str(r["uid"]).split("|", 1)[-1]] = r["text"]
        return ids, [d.get(i, "") for i in ids]
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SB.GEMMA4)
    kw = dict(model=SB.GEMMA4, dtype="bfloat16", gpu_memory_utilization=a.util, max_model_len=a.max_model_len,
              enable_prefix_caching=True, trust_remote_code=True, max_num_seqs=48, max_num_batched_tokens=4096)
    try:
        llm = LLM(limit_mm_per_prompt={"image": 0, "audio": 0}, **kw)
    except Exception as e:  # noqa: BLE001
        print(f"[engine] limit_mm_per_prompt rejected ({type(e).__name__}); retrying without", flush=True)
        llm = LLM(**kw)
    sp = SamplingParams(temperature=0.0, max_tokens=6)
    for cell in a.cell:
        t0 = time.time(); ad = OUT / cell / "annot"
        outf = ad / f"close_{a.tag}_scores.npz"
        if outf.exists() and not a.force:
            print(f"[close/{cell}] scores exist, skipping", flush=True); continue
        arms = arms_from_features(cell, a.features_json) if a.features_json else arms_for(cell, a.backend)
        stmts, arm_of = [], []
        for arm, lst in arms.items():
            for s in lst:
                if s not in stmts:
                    stmts.append(s); arm_of.append(arm)
        if not any(arms.values()):
            print(f"[close/{cell}] no criteria for this task; skipping", flush=True); continue
        ids, texts = load_ids_texts(cell)
        role, item, article = SB.ITEM[cell]
        sys_prompt = SB.SYS.format(role=role, item=item, article=article)
        blocks = [SB.metric_block({"name": s[:120], "description": s}) for s in stmts]
        overhead = max(len(tok(f"{sys_prompt}\n\n{item.upper()}:\n\n\n" + b).input_ids) for b in blocks)
        budget = a.max_model_len - overhead - 32
        convs = []
        for tx in texts:
            body = tx[:a.max_chars]; tids = tok(body, add_special_tokens=False).input_ids
            if len(tids) > budget:
                body = tok.decode(tids[:budget], skip_special_tokens=True)
            head = f"{sys_prompt}\n\n{item.upper()}:\n{body}\n\n"
            convs += [[{"role": "user", "content": head + b}] for b in blocks]
        print(f"[close/{cell}] {len(ids)} items x {len(stmts)} statements ({ {k: len(v) for k, v in arms.items()} }) = {len(convs):,} prompts", flush=True)
        X = np.full((len(ids), len(stmts)), np.nan)
        step = a.chunk * len(stmts)
        for i in range(0, len(convs), step):
            outs = llm.chat(convs[i:i + step], sp)
            vals = np.array([SB.parse_tok(o.outputs[0].text) for o in outs], dtype=float)
            r0 = i // len(stmts); X[r0:r0 + len(vals) // len(stmts)] = vals.reshape(-1, len(stmts))
            print(f"[close/{cell}] {min(i + step, len(convs)):,}/{len(convs):,} prompts  {time.time() - t0:.0f}s", flush=True)
        np.savez_compressed(outf, X=X, ids=np.array(ids, dtype=object), statements=np.array(stmts, dtype=object), arm=np.array(arm_of, dtype=object))
        print(f"[close/{cell}] scored in {time.time() - t0:.0f}s -> {outf}", flush=True)


# --------------------------------------------------------------------------------------------- readout
def phase_readout(a):
    import pandas as pd
    from sklearn.metrics import roc_auc_score
    HG = _mod(HERE / "h_gap_localization.py", "h_gap_localization_mod")
    SEL = _mod(HERE / "item_gap_select.py", "item_gap_select_mod")
    F2 = HG.F2
    for cell in a.cell:
        t0 = time.time(); od = OUT / cell; ad = od / "annot"
        z = np.load(ad / f"close_{a.tag}_scores.npz", allow_pickle=True)
        X, sids, stmts, arm_of = z["X"].astype(float), [str(i) for i in z["ids"]], list(z["statements"]), list(z["arm"])
        meta, ids_E, y, groups, dense, _ = F2.load_E(cell)
        adp = F2.F2C.ADAPTERS[cell](); bank, nuis, _ = F2.align(cell, adp, ids_E, y, groups)
        ids = list(map(str, ids_E)); y = np.asarray(y).astype(int); groups = np.asarray(groups); dense = np.asarray(dense, float)
        assert ids == sids, f"{cell}: id order mismatch between scores and E"
        summ = json.loads((od / "summary.json").read_text()); full = summ.get("full_model_used", "T")
        items = pd.read_csv(od / "items.csv", dtype={"id": str}).set_index("id")
        gap0 = items.reindex(ids)["gap_bits"].to_numpy(float)
        seen = seen_ids(cell); unseen = np.array([i not in seen for i in ids])
        na_rate = {s: float(np.isnan(X[:, j]).mean()) for j, s in enumerate(stmts)}
        Xi = np.where(np.isnan(X), 0.5, X)  # NA -> midpoint for the added columns
        arms = {k: [j for j, kk in enumerate(arm_of) if kk == k] for k in dict.fromkeys(arm_of)}
        if len(arms) > 1:
            arms["all"] = list(range(len(stmts)))
        # the annotator's statements name a group, not a label direction, so we keep both in the pool
        # (contrastive/placebo pools were count-matched to the gap arm at scoring time)
        res = {"cell": cell, "backend": a.backend, "full_model": full, "n_E": int(len(y)), "n_unseen": int(unseen.sum()),
               "n_statements": {k: len(v) for k, v in arms.items()}, "na_rate_mean": {k: float(np.mean([na_rate[stmts[j]] for j in v])) if v else None for k, v in arms.items()},
               "statements": {k: [stmts[j] for j in v] for k, v in arms.items()}, "arms": {}}
        fits = {}
        for arm in ["bank"] + list(arms):
            if arm != "bank" and not arms[arm]:
                continue
            M = bank if arm == "bank" else np.column_stack([bank, Xi[:, arms[arm]]])
            r = HG.fit_arm(meta["family"], M, dense, y, groups)
            fits[arm] = r
        pF = dense if full == "T" else np.asarray(fits["bank"]["_oof_VAT_nl0"], float)
        pFc = SEL.calibrate_oof(pF, y, groups); lF = SEL.loss_bits(pFc, y)
        auc_F = float(roc_auc_score(y[unseen], pF[unseen]))
        oofb = np.asarray(fits["bank"]["_oof_VA_nl0"], float); lVAb = SEL.loss_bits(SEL.calibrate_oof(oofb, y, groups), y)
        auc_b = float(roc_auc_score(y[unseen], oofb[unseen])); gap_auc = auc_F - auc_b
        terc = pd.qcut(pd.Series(gap0[unseen]).rank(method="first"), 3, labels=False).to_numpy()
        for arm, r in fits.items():
            oof = np.asarray(r["_oof_VA_nl0"], float); lVA = SEL.loss_bits(SEL.calibrate_oof(oof, y, groups), y)
            auc = float(roc_auc_score(y[unseen], oof[unseen]))
            oofT = np.asarray(r["_oof_VAT_nl0"], float); aucT = float(roc_auc_score(y[unseen], oofT[unseen]))
            d = {"auc_VA_nl": auc, "auc_VAT_nl": aucT, "auc_VA_lin_allE": float(r["VA_lin"]), "auc_VA_nl_mean_allE": float(r["VA_nl_mean"]),
                 "gap_auc_vs_full": auc_F - auc, "mean_gap_bits_unseen": float(np.mean(lVA[unseen] - lF[unseen]))}
            if arm != "bank":
                try:
                    bt = F2.D1.group_paired_boot(y[unseen], oof[unseen], oofb[unseen], groups[unseen], n_boot=a.n_boot)
                except Exception as e:  # noqa: BLE001  (e.g. every group resample single-class on a rare-positive task)
                    bt = {"estimate": auc - auc_b, "ci95": [None, None], "note": f"group bootstrap failed: {type(e).__name__}: {e}"}
                d["delta_auc_vs_bank"] = bt
                d["closure_share"] = float(bt["estimate"] / gap_auc) if gap_auc > 0 else None
                rec = lVAb[unseen] - lVA[unseen]
                d["bits_recovered_by_original_gap_tercile"] = {f"t{t}": float(np.mean(rec[terc == t])) for t in range(3)}
                d["bits_recovered_mean"] = float(np.mean(rec))
                # per-criterion alone AUC on unseen items (direction-free)
                d["alone_auc"] = {stmts[j]: float(abs(roc_auc_score(y[unseen & np.isfinite(X[:, j])], X[unseen & np.isfinite(X[:, j]), j]) - .5) + .5)
                                  if (unseen & np.isfinite(X[:, j])).sum() > 50 and len(set(y[unseen & np.isfinite(X[:, j])])) == 2 else None for j in arms[arm]}
            res["arms"][arm] = d
        res["full_auc_unseen"] = auc_F; res["gap_auc_unseen"] = gap_auc; res["runtime_sec"] = round(time.time() - t0, 1)
        (ad / f"close_{a.tag}.json").write_text(json.dumps(res, indent=1))
        with open(ad / f"close_{a.tag}.md", "w") as fh:
            fh.write(f"# {cell}: close-the-gap test (full = {full}, unseen items n={unseen.sum()} of {len(y)})\n\n")
            fh.write(f"full AUC {auc_F:.3f}; bank VA {auc_b:.3f} (VAT {res['arms']['bank']['auc_VAT_nl']:.3f}); gap {gap_auc:+.3f}\n\n| arm | n crit | VA AUC | VAT AUC | delta VA vs bank [95% CI] | closure | bits recovered t0/t1/t2 (orig. gap terciles) |\n|---|---|---|---|---|---|---|\n")
            for arm, d in res["arms"].items():
                if arm == "bank":
                    continue
                bt = d["delta_auc_vs_bank"]; tr = d["bits_recovered_by_original_gap_tercile"]
                ci = f"[{bt['ci95'][0]:+.3f}, {bt['ci95'][1]:+.3f}]" if bt.get("ci95") and bt["ci95"][0] is not None else "[n/a]"
                fh.write(f"| {arm} | {len(arms[arm])} | {d['auc_VA_nl']:.3f} | {d['auc_VAT_nl']:.3f} | {bt['estimate']:+.3f} {ci} | {d['closure_share'] if d['closure_share'] is None else round(d['closure_share'], 2)} | {tr['t0']:+.3f} / {tr['t1']:+.3f} / {tr['t2']:+.3f} |\n")
        print(json.dumps({"cell": cell, "full": full, "full_auc": round(auc_F, 3), "bank": round(auc_b, 3), "gap": round(gap_auc, 3),
                          **{f"{k}_delta": round(v["delta_auc_vs_bank"]["estimate"], 4) for k, v in res["arms"].items() if k != "bank"}}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", action="append", required=True)
    ap.add_argument("--phase", choices=["score", "readout"], required=True)
    ap.add_argument("--backend", default="codex")
    ap.add_argument("--util", type=float, default=0.40)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--max-chars", type=int, default=5000)
    ap.add_argument("--chunk", type=int, default=400, help="items per llm.chat call")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--features-json", default=None, help="arms {cell: {arm_name: [statements]}} instead of the synthesis/contrastive arms")
    ap.add_argument("--tag", default=None, help="output-file tag (default = backend)")
    a = ap.parse_args()
    a.tag = a.tag or a.backend
    (phase_score if a.phase == "score" else phase_readout)(a)


if __name__ == "__main__":
    main()
