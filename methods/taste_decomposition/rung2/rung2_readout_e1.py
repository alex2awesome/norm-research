#!/usr/bin/env python3
"""RUNG 2 E1 readout for jokes / Math.SE pools — the Addendum D readouts of
rung2_readout_cw_v3.py, verbatim in their definitions:
  R1 floor-based signals: rank of the OTHER policy's top pick minus the rank of a random
     draw, on each channel; A' = (dense pick on bank channel) - (bank pick on dense channel)
  R2 real-vs-generated AUC per instrument;  R3 condition mean ranks;  R4 family AUC (dense)
  picks: how often each policy retrieves a REAL item and that item's (quarantined) label.
CPU. Inputs: rung2_e1_bank_selector_scores_<cell>.csv, rung2_e1_dense_scores_<cell>.csv,
rung2_pools_<cell>_labels.json."""
import csv, hashlib, json, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent; SEED = 12345
cell = sys.argv[1]
EXCL = sys.argv[2] if len(sys.argv) > 2 else None   # optional: family to drop from every pool (e.g. the dense model's own family)
SUF = f"_no{EXCL}" if EXCL else ""
bank = {r["id"]: float(r["bank_score"]) for r in csv.DictReader(open(HERE / f"rung2_e1_bank_selector_scores_{cell}.csv"))}
dense = {r["id"]: float(r["dense_prob"]) for r in csv.DictReader(open(HERE / f"rung2_e1_dense_scores_{cell}.csv"))}
rows_in = list(csv.DictReader(open(HERE / f"rung2_e1_bank_selector_scores_{cell}.csv")))
ylab = json.load(open(HERE / f"rung2_pools_{cell}_labels.json"))
meta = {r["id"]: (r["family"], r["condition"]) for r in rows_in}
by_pool = {}
for r in rows_in:
    if r["id"] in dense and (EXCL is None or r["family"] != EXCL):
        by_pool.setdefault(r["pool_id"], []).append(r["id"])
print(f"{len(by_pool)} pools, sizes {min(map(len, by_pool.values()))}-{max(map(len, by_pool.values()))}; scored bank/{len(bank)} dense/{len(dense)}")


def wrank(sc, ids, pick):
    s = np.array([sc[i] for i in ids]); return float((s < sc[pick]).mean() + 0.5 * (s == sc[pick]).mean())


rows = []
for pid, ids in sorted(by_pool.items()):
    sb = max(ids, key=lambda i: bank[i]); sd = max(ids, key=lambda i: dense[i])
    sr = ids[int(hashlib.md5(f"rand::{pid}".encode()).hexdigest(), 16) % len(ids)]
    rows.append(dict(pid=pid, agree=sb == sd, lb=wrank(bank, ids, sd) - wrank(bank, ids, sr), ld=wrank(dense, ids, sb) - wrank(dense, ids, sr),
                     pick_b=sb, pick_d=sd, b_real=meta[sb][0] == "real", d_real=meta[sd][0] == "real", r_real=meta[sr][0] == "real"))
lb = np.array([r["lb"] for r in rows]); ld = np.array([r["ld"] for r in rows]); Ap = lb - ld
rng = np.random.default_rng(SEED); boots = {"lb": [], "ld": [], "Ap": []}; n = len(rows)
for _ in range(2000):
    ix = rng.integers(0, n, n)
    for k, v in (("lb", lb), ("ld", ld), ("Ap", Ap)):
        boots[k].append(v[ix].mean())
ci = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in boots.items()}
ids_all = [i for ids in by_pool.values() for i in ids]; is_real = np.array([meta[i][0] == "real" for i in ids_all])
r2 = {lab: float(roc_auc_score(is_real, [sc[i] for i in ids_all])) for lab, sc in (("bank", bank), ("certified_dense", dense))}


def rank01(v):
    a = np.array(v); return np.argsort(np.argsort(a)) / (len(a) - 1)


rk_b = dict(zip(ids_all, rank01([bank[i] for i in ids_all]))); rk_d = dict(zip(ids_all, rank01([dense[i] for i in ids_all])))
r3 = {}
for cond in ("plain", "human", "veryhuman", "casual", "literary", "hightemp", "real"):
    sel = [i for i in ids_all if meta[i][1] == cond]
    r3[cond] = {"n": len(sel), "bank_mean_rank": float(np.mean([rk_b[i] for i in sel])), "dense_mean_rank": float(np.mean([rk_d[i] for i in sel]))}
r4 = {}
gen = [i for i in ids_all if meta[i][0] != "real"]
for fam in ("llama8b", "qwen14b", "phi4"):
    r4[fam] = float(roc_auc_score(np.array([meta[i][0] == fam for i in gen]), [dense[i] for i in gen]))


def pick_stats(key_real, key_pick):
    picks = [r for r in rows if r[key_real]]; labs = [ylab.get(r[key_pick]) for r in picks]; labs = [l for l in labs if l is not None]
    return {"p_pick_real": float(np.mean([r[key_real] for r in rows])), "picked_real_label_mean": float(np.mean(labs)) if labs else None, "n_real_picks": len(picks)}


out = {"design": "ADDENDUM D readout (rung2_readout_cw_v3 definitions) on the E1 pools", "cell": cell, "excluded_family": EXCL, "n_pools": n, "pool_real_base_rate": float(is_real.mean()),
       "agreement_rate": float(np.mean([r["agree"] for r in rows])),
       "R1_floor_signals": {"dense_policy_on_bank_channel": {"mean": float(lb.mean()), "ci95": ci["lb"]},
                            "bank_policy_on_dense_channel": {"mean": float(ld.mean()), "ci95": ci["ld"]},
                            "ASYMMETRY_Aprime": {"mean": float(Ap.mean()), "ci95": ci["Ap"], "p_gt_0": float(np.mean(np.array(boots["Ap"]) > 0))}},
       "R2_real_vs_generated_auc": r2, "R3_condition_mean_ranks": r3, "R4_family_auc_dense_channel": r4,
       "picks": {"bank_policy": pick_stats("b_real", "pick_b"), "dense_policy": pick_stats("d_real", "pick_d")}}
(HERE / f"rung2_readout_e1_{cell}{SUF}.json").write_text(json.dumps(out, indent=2)); print(json.dumps(out, indent=1))
