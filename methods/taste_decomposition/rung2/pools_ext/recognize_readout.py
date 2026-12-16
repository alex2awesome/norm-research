#!/usr/bin/env python3
"""Recognition by checkpoint, step 3 (laptop): accuracy of each checkpoint at telling the chosen human text from the one not chosen, next to the
full model, the criteria model and a length rule on the SAME pairs (2026-11-20).

Checkpoint score of a pair = mean over the two orders of P(letter of the chosen text) / (P(A) + P(B)); correct when above one half (one half
counts half). Full model and criteria model: correct when they score the chosen text higher. Length rule: the longer text.
Intervals: bootstrap over contexts (2,000 draws). Differences between checkpoints: paired over the same pairs.

  python3 recognize_readout.py [models, default: the Tulu 3 8B ladder]
  inputs  recognize/pairs_<task>.jsonl, recognize/<model>__<task>.jsonl (copied from sk3), the full model's preds_<split>.csv,
          ../../results/goodhart_v2/criteria_oof_heldout_<task>.csv (criteria_oof_heldout_20261120.py)
  output  ../../results/goodhart_v2/recognize_by_checkpoint.json
"""
import collections, csv, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[3]; RES = HERE.parents[1] / "results" / "goodhart_v2"; csv.field_size_limit(10 ** 9)
MODELS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["llama8b_base", "tulu8b_sft", "tulu8b_dpo", "tulu8b"]
STAGE = {"llama8b_base": "Llama 3.1 8B pretrained", "tulu8b_sft": "Tulu 3 8B, supervised tuning", "tulu8b_dpo": "Tulu 3 8B, preference tuning", "tulu8b": "Tulu 3 8B, final",
         "llama70b_base": "Llama 3.1 70B pretrained", "tulu70b_sft": "Tulu 3 70B, supervised tuning", "tulu70b_dpo": "Tulu 3 70B, preference tuning", "tulu70b": "Tulu 3 70B, final"}
#        task -> (split dir, full-model run dir, note)
SPEC = {"so_accepted": ("datasets/stackoverflow-votes/so_accepted/dense_standard_so_accepted_qtrunc/split", "datasets/stackoverflow-votes/so_accepted/dense_standard_so_accepted_qtrunc/rm_out_seed42", "registered full model"),
        "mathse_bounty": ("datasets/math-se/mathse_bounty/dense_standard_mathse_bounty/split", "datasets/math-se/mathse_bounty/dense_standard_mathse_bounty/rm_out_seed42",
                          "first training run (seed 42) on the same split; the registered model is the retrain of 2026-11-15, whose held-out predictions were not saved"),
        "reedsy_contest": ("datasets/creative-writing/reedsy_prompts/dense_standard/split", "datasets/creative-writing/reedsy_prompts/dense_standard/rm_out_seed42_retrain20261115", "registered full model")}
rng = np.random.default_rng(20261120)


def boot(v, g, B=2000):
    v = np.asarray(v, float); g = np.asarray(g); u, inv = np.unique(g, return_inverse=True); S = np.bincount(inv, v); N = np.bincount(inv)
    d = [S[k].sum() / N[k].sum() for k in (rng.integers(0, len(u), len(u)) for _ in range(B))]
    return [round(float(v.mean()), 4), round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4), int(len(v))]


out = dict(models=MODELS, tasks={})
for task, (sd, rd, note) in SPEC.items():
    P = [json.loads(l) for l in open(HERE / "recognize" / f"pairs_{task}.jsonl")]
    full = {}
    for split in ("eval", "test"):
        S = list(csv.DictReader(open(REPO / sd / f"{split}.csv"))); Q = list(csv.DictReader(open(REPO / rd / f"preds_{split}.csv")))
        assert len(S) == len(Q) and all(s["judgement"] == q["judgement"] for s, q in zip(S, Q)), f"{task} {split}: predictions not in split order"
        for k, q in enumerate(Q): full[(split, k)] = float(q["prob"])
    crit = {r["id"]: float(r["criteria_oof"]) for r in csv.DictReader(open(RES / f"criteria_oof_heldout_{task}.csv"))} if (RES / f"criteria_oof_heldout_{task}.csv").exists() else {}
    g = [p["group"] for p in P]; T = dict(n_pairs=len(P), n_contexts=len(set(g)), full_model_note=note)
    cmp = lambda x, y: 1.0 if x > y else (0.5 if x == y else 0.0)
    T["full_model"] = boot([cmp(full[(p["chosen"]["split"], p["chosen"]["row"])], full[(p["other"]["split"], p["other"]["row"])]) for p in P], g)
    ok = [k for k, p in enumerate(P) if p["chosen"]["id"] in crit and p["other"]["id"] in crit]
    T["criteria_model"] = boot([cmp(crit[P[k]["chosen"]["id"]], crit[P[k]["other"]["id"]]) for k in ok], [g[k] for k in ok]) if ok else None
    longer = np.array([cmp(len(p["chosen"]["text"]), len(p["other"]["text"])) for p in P]); T["longer_text"] = boot(longer, g)
    T["checkpoints"] = {}; per = {}
    for m in MODELS:
        f = HERE / "recognize" / f"{m}__{task}.jsonl"
        if not f.exists(): continue
        R = collections.defaultdict(dict)
        for j in map(json.loads, open(f)): R[j["pid"]][j["order"]] = j
        sc, keep, posA, mass = [], [], [], []
        for k, p in enumerate(P):
            r = R.get(p["pid"], {})
            if len(r) < 2: continue
            nz = lambda x: x["p_A"] / max(x["p_A"] + x["p_B"], 1e-12)
            s = (nz(r["chosen_first"]) + (1 - nz(r["other_first"]))) / 2; sc.append(s); keep.append(k)
            posA += [nz(r["chosen_first"]), nz(r["other_first"])]; mass += [r[o]["p_A"] + r[o]["p_B"] for o in r]
        if not keep: continue
        acc = np.array([1.0 if s > .5 else (0.5 if s == .5 else 0.0) for s in sc]); gk = [g[k] for k in keep]; L = longer[keep]
        per[m] = dict(zip(keep, acc))
        T["checkpoints"][m] = dict(stage=STAGE.get(m, m), accuracy=boot(acc, gk), mean_probability_on_chosen=boot(sc, gk), letter_A_share=round(float(np.mean(posA)), 3), mass_on_letters=round(float(np.mean(mass)), 3),
                                   accuracy_when_chosen_is_longer=boot(acc[L == 1], [x for x, l in zip(gk, L) if l == 1]) if (L == 1).any() else None,
                                   accuracy_when_chosen_is_shorter=boot(acc[L == 0], [x for x, l in zip(gk, L) if l == 0]) if (L == 0).any() else None)
    ms = [m for m in MODELS if m in per]; T["adjacent_differences"] = {}
    for m0, m1 in zip(ms[:-1], ms[1:]):
        k = sorted(set(per[m0]) & set(per[m1])); T["adjacent_differences"][f"{m1} minus {m0}"] = boot([per[m1][i] - per[m0][i] for i in k], [g[i] for i in k])
    out["tasks"][task] = T
    f2 = lambda e: "n/a" if not e else "%.3f [%.3f, %.3f] (%d)" % tuple(e)
    print(f"\n=== {task}: {len(P)} pairs over {len(set(g))} contexts")
    print("  %-36s %s" % ("full model (" + note[:40] + ")", f2(T["full_model"]))); print("  %-36s %s" % ("criteria model", f2(T["criteria_model"]))); print("  %-36s %s" % ("longer text", f2(T["longer_text"])))
    for m, e in T["checkpoints"].items():
        print("  %-36s %s   letter A %.2f, mass %.2f; chosen longer %s, chosen shorter %s" % (e["stage"], f2(e["accuracy"]), e["letter_A_share"], e["mass_on_letters"], f2(e["accuracy_when_chosen_is_longer"]), f2(e["accuracy_when_chosen_is_shorter"])))
    for k, e in T["adjacent_differences"].items(): print("  %-36s %s" % (k, f2(e)))
json.dump(out, open(RES / "recognize_by_checkpoint.json", "w"), indent=1); print("\nwrote", RES / "recognize_by_checkpoint.json")
