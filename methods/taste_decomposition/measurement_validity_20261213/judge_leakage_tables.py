#!/usr/bin/env python3
"""Print the judge-leakage tables (markdown) from judge_leakage_<task>.json, and cross-check the
per-criterion rho against the earlier outputs/rob1_judge_agreement_<task>_<tag>.json files.

Usage: python judge_leakage_tables.py [--dir <folder with the JSON>] [--frame VA] [--head primary]
"""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
TASKS = ["mathse_bounty", "so_bounty", "cw", "jokes_community", "nc_responded"]
NAME = {"mathse_bounty": "math.SE bounty", "so_bounty": "SO bounty", "cw": "story upvotes",
        "jokes_community": "joke upvotes", "nc_responded": "N&C responded"}
ORDER = ["mistral7b", "llama31_8b", "gemma2_9b", "phi4", "qwen14b", "llama31_70b", "gemma4_record",
         "mistral7btpl", "llama31_70btpl"]


def f(v, d=3, sign=False):
    if v is None:
        return "n/a"
    s = f"{v:+.{d}f}" if sign else f"{v:.{d}f}"
    return s.replace("0.", ".", 1) if abs(v) < 1 else s


def iv(c, d=3, sign=True):
    return f"[{f(c[0], d, sign)}, {f(c[1], d, sign)}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(HERE))
    ap.add_argument("--frame", default="VA", choices=["VA", "A"])
    ap.add_argument("--head", default="primary", choices=["primary", "lin", "gbm"])
    a = ap.parse_args()
    R = {t: json.loads((Path(a.dir) / f"judge_leakage_{t}.json").read_text())
         for t in TASKS if (Path(a.dir) / f"judge_leakage_{t}.json").exists()}

    print("### 0. Reproduction of the stored all-criteria numbers (recomputed minus stored)\n")
    print("| task | n | groups | criteria (gate) | stored readout, rob1e head | family-1 ladder (bounty tasks) | paper VA |")
    print("|---|---|---|---|---|---|---|")
    for t, r in R.items():
        rp = r["reproduction"]
        d1 = ", ".join(f"{k} {f(rp['recomputed'][k], 4)} ({f(v, 4, True)})"
                       for k, v in rp["diff_recomputed_minus_stored"].items()) or \
            ", ".join(f"{k} {f(rp['recomputed'][k], 4)}" for k in ("VA_lin", "VA_gbm")) + " (no stored rob1e number)"
        f1 = rp.get("family1_ladder")
        d2 = ", ".join(f"{k} {f(f1['recomputed'][k], 4)} ({f(v, 4, True)})"
                       for k, v in f1["diff_recomputed_minus_stored"].items()) if f1 else "n/a"
        pt = rp.get("paper_table") or {}
        print(f"| {NAME[t]} | {r['n']} | {r['n_groups']} | {r['n_criteria_after_gate']}/{r['n_criteria_bank']} | "
              f"{d1} | {d2} | {f(pt.get('VA'))} |")

    print("\n### 1. Per-criterion Spearman rho, record judge vs each judge (criteria that pass the gate)\n")
    print("| task | judge | role | n criteria | median | q25 | q75 | share < .3 | share < .5 | undefined (set to 0) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for t, r in R.items():
        J = r["task1_rho_vs_record_by_judge"]
        weak = r["task2_reproducibility"]["weak_judges"]
        for tag in [x for x in ORDER if x in J]:
            e = J[tag]
            role = "weak" if tag in weak else ("alternative" if e["role"] == "alternative" else "not used")
            print(f"| {NAME[t]} | {e['label']} | {role} | {e['n']} | {f(e['median'])} | {f(e['q25'])} | {f(e['q75'])} | "
                  f"{f(e['share_below_0.3'], 2)} | {f(e['share_below_0.5'], 2)} | {e['n_undefined_set_to_0']} |")

    print("\n### 2. Reproducibility per criterion\n")
    print("| task | n criteria | weak judges | weak: median [q25, q75] | weak: share < .3 / < .5 | any (k judges): median [q25, q75] | any: share < .3 / < .5 |")
    print("|---|---|---|---|---|---|---|")
    for t, r in R.items():
        e = r["task2_reproducibility"]
        w, y = e["weak"], e["any"]
        print(f"| {NAME[t]} | {w['n']} | {', '.join(e['weak_judges'])} | {f(w['median'])} [{f(w['q25'])}, {f(w['q75'])}] | "
              f"{f(w['share_below_0.3'], 2)} / {f(w['share_below_0.5'], 2)} | "
              f"({len(e['all_alternatives'])}) {f(y['median'])} [{f(y['q25'])}, {f(y['q75'])}] | "
              f"{f(y['share_below_0.3'], 2)} / {f(y['share_below_0.5'], 2)} |")

    for frame in ([a.frame] if a.frame else ["VA"]):
        print(f"\n### 3. {frame} refit on the record judge's scores (out-of-fold AUC, grouped bootstrap 95%)\n")
        print("| task | head | selection | k | AUC [95%] | random subsets: mean (sd, n) | selection minus random mean [95%, bootstrap + subset error] | random subsets at or above |")
        print("|---|---|---|---|---|---|---|---|")
        for t, r in R.items():
            h = r["primary_head"] if a.head == "primary" else a.head
            T = r["task3_variants"][f"{frame}_{h}"]
            print(f"| {NAME[t]} | {h} | V alone | 0 | {f(T['V_alone']['auc'])} {iv(T['V_alone']['ci95'], 3, False)} | | | |")
            e = T["a_all"]
            print(f"| {NAME[t]} | {h} | (a) all criteria | {e['k']} | {f(e['auc'])} {iv(e['ci95'], 3, False)} | | | |")
            for v, lab in (("b_top_half", "(b) weak rho at or above median"), ("c_top_quartile", "(c) top quartile"),
                           ("d_drop_bottom_quartile", "(d) bottom quartile dropped"),
                           ("f_rho_ge_0.3", "(f) weak rho >= .3"), ("g_bottom_half", "(g) bottom half only")):
                if v not in T:
                    continue
                e = T[v]
                if "random_subsets" in e:
                    rs = e["random_subsets"]
                    print(f"| {NAME[t]} | {h} | {lab} | {e['k']} | {f(e['auc'])} {iv(e['ci95'], 3, False)} | "
                          f"{f(rs['mean'])} ({f(rs['sd'])}, {rs['n']}) | {f(e['variant_minus_random_mean'], 4, True)} "
                          f"{iv(e['variant_minus_random_mean_ci95_boot_plus_mc'], 4)} | "
                          f"{f(e['share_of_random_subsets_at_or_above_variant'], 2)} |")
                else:
                    print(f"| {NAME[t]} | {h} | {lab} | {e['k']} | {f(e['auc'])} {iv(e['ci95'], 3, False)} | | | |")
            e = T["top_half_minus_bottom_half"]
            print(f"| {NAME[t]} | {h} | top half minus bottom half | | {f(e['diff'], 4, True)} {iv(e['ci95'], 4)} | | | |")

    print("\n### 4. Importance in VA against reproducibility (Spearman over criteria, bootstrap 95% over criteria)\n")
    print("| task | n criteria | univariate AUC vs weak | permutation (GBM head) vs weak | permutation (linear head) vs weak | univariate AUC vs any | permutation (GBM) vs any | partial, univariate vs weak given modal share | top decile by permutation (GBM): share in bottom half / bottom quartile | share of permutation importance (GBM) on bottom half / bottom quartile |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for t, r in R.items():
        q = r["task4_importance_vs_reproducibility"]

        def s(k):
            return f"{f(q[k]['rho'], 2, True)} {iv(q[k]['ci95'], 2)}"
        td = q["top_decile_by_perm_gbm"]
        print(f"| {NAME[t]} | {q['n_criteria']} | {s('spearman_univariate_auc_vs_weak')} | {s('spearman_perm_gbm_vs_weak')} | "
              f"{s('spearman_perm_lin_vs_weak')} | {s('spearman_univariate_auc_vs_any')} | {s('spearman_perm_gbm_vs_any')} | "
              f"{s('partial_spearman_univariate_auc_vs_weak_given_record_modal_share')} | "
              f"{f(td['share_in_bottom_half_of_reproducibility'], 2)} / {f(td['share_in_bottom_quartile_of_reproducibility'], 2)} (k={td['k']}) | "
              f"{f(q['share_of_positive_perm_gbm_on_bottom_half'], 2)} / {f(q['share_of_positive_perm_gbm_on_bottom_quartile'], 2)} |")

    print(f"\n### 5. Leakage bound ({a.frame}): AUC(all) minus AUC(reproducible only), raw and net of the random-subset reference\n")
    print("| task | head | gain of all criteria over V [95%] | reproducible set | k of m | raw: all minus set [95%] | all minus random mean [95%] | net leakage [95%, bootstrap + subset error] | net as share of gain over V |")
    print("|---|---|---|---|---|---|---|---|---|")
    for t, r in R.items():
        h = r["primary_head"] if a.head == "primary" else a.head
        T = r["task3_variants"][f"{a.frame}_{h}"]
        g = T["a_all"]
        for v, lab in (("b_top_half", "top half (b)"), ("c_top_quartile", "top quartile (c)"),
                       ("d_drop_bottom_quartile", "bottom quartile dropped (d)"), ("f_rho_ge_0.3", "weak rho >= .3 (f)")):
            if v not in T:
                continue
            e = T[v]
            sh = e.get("leakage_net_as_share_of_gain_over_V")
            print(f"| {NAME[t]} | {h} | {f(g['gain_over_V'], 3, True)} {iv(g['gain_over_V_ci95'])} | {lab} | {e['k']} of {g['k']} | "
                  f"{f(e['all_minus_variant'], 4, True)} {iv(e['all_minus_variant_ci95'], 4)} | "
                  f"{f(e['all_minus_random_mean'], 4, True)} {iv(e['all_minus_random_mean_ci95'], 4)} | "
                  f"{f(e['leakage_net'], 4, True)} {iv(e['leakage_net_ci95_boot_plus_mc'], 4)} | "
                  f"{'n/a' if sh is None else f(sh, 2, True)} |")

    # cross-check against the earlier per-criterion agreement files (bounty tasks)
    print("\n### Cross-check against earlier rob1_judge_agreement files\n")
    for t, r in R.items():
        pc = {c["criterion"]: c for c in r["per_criterion"]}
        for tag in r["task1_rho_vs_record_by_judge"]:
            cands = [REPO / f"outputs/rob1_judge_agreement_{t}_{tag}.json"]
            for p in cands:
                if not p.exists():
                    continue
                old = json.loads(p.read_text())
                d = [abs(o["rho"] - pc[o["criterion"]]["rho"][tag]) for o in old["per_criterion"]
                     if o["criterion"] in pc and pc[o["criterion"]]["rho"][tag] is not None and o["rho"] == o["rho"]]
                print(f"- {t} / {tag}: {len(d)} criteria in common, max |rho difference| = {max(d):.2e} "
                      f"(earlier median {old['median_criterion_rho']:.3f})")


if __name__ == "__main__":
    main()
