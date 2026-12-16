#!/usr/bin/env python3
"""Print the ROB-1e judge-family tables (markdown) from results/rob1e_<cell>_judges.json.

Usage: python rob1e_table.py --cell jokes_community [--frame FULL]
"""
import argparse
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
ORDER = ["record_sk3", "gemma4_record", "qwen14b", "phi4", "llama31_8b", "mistral7b"]
LABEL = {"record_sk3": "Gemma-4-31B record (sk3 matrices)", "gemma4_record": "Gemma-4-31B rev 3548789 (sk2 rerun)",
         "qwen14b": "Qwen2.5-14B-Instruct", "phi4": "phi-4 (14B)", "llama31_8b": "Llama-3.1-8B-Instruct",
         "mistral7b": "Mistral-7B-Instruct-v0.3"}


def f(v):
    return "—" if v is None else f"{v:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True)
    ap.add_argument("--frame", default="FULL")
    a = ap.parse_args()
    r = json.loads((RESULTS / f"rob1e_{a.cell}_judges.json").read_text())
    J = r["judges"]
    tags = [t for t in ORDER if t in J] + [t for t in J if t not in ORDER]
    print(f"### {a.cell} — frame (i) FULL BANK, population frame {a.frame}\n")
    print("| judge | base NA | rho vs record (base / rounds) | V gbm | A_base lin/gbm | V+A_base lin/gbm | A_full lin/gbm | V+A_full lin/gbm | VA_full max |")
    print("|---|---|---|---|---|---|---|---|---|")
    for t in tags:
        fb = J[t].get("full_bank") or {}
        fr = (fb.get("frames") or {}).get(a.frame)
        if not fr:
            print(f"| {LABEL.get(t, t)} | {'(no full-bank scores yet)'} | | | | | | | |")
            continue
        rho_b = (fb.get("base_spearman_vs_record_per_criterion") or {}).get("mean")
        rho_r = fb.get("rounds_spearman_vs_record_mean")
        tagc = "" if fb.get("complete") else " (INCOMPLETE)"
        print(f"| {LABEL.get(t, t)}{tagc} | {f(fb.get('base_na'))} | {f(rho_b)} / {f(rho_r)} | {f(fr.get('V_gbm'))} | "
              f"{f(fr.get('A_base_lin'))}/{f(fr.get('A_base_gbm'))} | {f(fr.get('VA_base_lin'))}/{f(fr.get('VA_base_gbm'))} | "
              f"{f(fr.get('A_full_lin'))}/{f(fr.get('A_full_gbm'))} | {f(fr.get('VA_full_lin'))}/{f(fr.get('VA_full_gbm'))} | "
              f"{f(fr.get('VA_full_max'))} |")
    print(f"\n### {a.cell} — frame (ii) PARTIAL: final round r{r['final_round']} only, population frame {a.frame}\n")
    print("| judge | NA | rho vs record | anchors pos>neg / coh>scram AUC | A lin/gbm | V+A lin/gbm | V+A_base(record)+A gbm (gain) |")
    print("|---|---|---|---|---|---|---|")
    for t in tags:
        p = (J[t].get("partial_final_round") or {}).get("frames", {}).get(a.frame)
        fr_ = J[t].get("final_round") or {}
        if not p:
            print(f"| {LABEL.get(t, t)} | (no final-round scores yet) | | | | | |")
            continue
        anc = fr_.get("anchors") or {}
        rho = (fr_.get("spearman_vs_record_per_criterion") or {}).get("mean")
        print(f"| {LABEL.get(t, t)} | {f(fr_.get('na'))} | {f(rho)} | {f(anc.get('pos_vs_neg_auc'))} / {f(anc.get('coherent_vs_scrambled_auc'))} | "
              f"{f(p.get('A_lin'))}/{f(p.get('A_gbm'))} | {f(p.get('VA_lin'))}/{f(p.get('VA_gbm'))} | "
              f"{f(p.get('VAbase_record_plus_A_gbm'))} ({p.get('gain_over_VAbase_record_gbm', 0):+.3f}) |")
    print()
    print("Frames per judge (V+A_full gbm): " + "; ".join(
        f"{t}: " + ", ".join(f"{fr}={f(v.get('VA_full_gbm'))}" for fr, v in (J[t].get('full_bank') or {}).get('frames', {}).items())
        for t in tags if (J[t].get('full_bank') or {}).get('frames')))


if __name__ == "__main__":
    main()
