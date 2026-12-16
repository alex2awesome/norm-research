#!/usr/bin/env python3
"""One row per task for the v2 tacitness-prediction readout: per-statement held-out AUC (real mean / placebo
p95 share) pooled, within class, within topic; bank-level OOF AUC real vs placebo. Usage: python item_gap_v2_summ.py [root]"""
import glob
import json
import sys

root = sys.argv[1] if len(sys.argv) > 1 else "outputs/item_gaps_v2"


def fmt(v, nd=3):
    return "  -  " if v is None else f"{v:.{nd}f}"


print("task | n stmts real/plac | pooled: real mean / plac p95 / share | within-class: real / p95 / share | within-topic: real / p95 / share | negatives: real / share | positives: real / share | bank OOF real log/gb vs placebo log/gb")
for f in sorted(glob.glob(root + "/*/annot/validate_codex.json")):
    c = f.split("/")[-3]
    if "." in c:
        continue
    d = json.load(open(f)); r = d["splits"].get("real", {}); p = d["splits"].get("placebo", {})
    if not r.get("held_out_auc"):
        print(f"{c:24s} | nothing to validate"); continue

    def trip(key):
        rk = f"held_out_auc_{key}" if key else "held_out_auc"
        rr = r.get(rk); pp = p.get(rk)
        sh = d.get(f"share_real_statements_above_placebo_p95_{key}" if key else "share_real_statements_above_placebo_p95")
        return f"{fmt(rr['mean'] if rr else None)} / {fmt(pp['p95'] if pp else None)} / {fmt(sh, 2)}"

    bf = f.replace("validate_codex.json", "validate_bank_codex.json")
    try:
        b = json.load(open(bf)); br = b["splits"]["real"]; bp = b["splits"]["placebo"]
        bank = f"{br['oof_auc_logistic']['mean']:.2f}/{br['oof_auc_histgb']['mean']:.2f} vs {bp['oof_auc_logistic']['mean']:.2f}/{bp['oof_auc_histgb']['mean']:.2f}"
    except Exception:  # noqa: BLE001
        bank = "-"
    print(f"{c:24s} | {r['n_statements']}/{p.get('n_statements')} | {trip('')} | {trip('within_class')} | {trip('within_topic')} | {trip('negatives')} | {trip('positives')} | {bank}")
