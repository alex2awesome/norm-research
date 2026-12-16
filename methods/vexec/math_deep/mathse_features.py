#!/usr/bin/env python3
"""Build Math.SE V-exec features (checks A1-A4) for one population.

Usage:
  python3 methods/vexec/math_deep/mathse_features.py --cell mathse_va      # 13,001 rows (accepted + votes share it)
  python3 methods/vexec/math_deep/mathse_features.py --cell mathse_bounty  # 23,972 rows

Reads only the answer text (input side). Outcome-side columns
(accepted / score / y_* / judgement / answer_position / n_answers*) are
carried through untouched for the readout and never enter any feature.

Stage 1 (parallel, checkpointed to <out>/chunks/part_*.parquet):
  per-row identity report (latex_identities.analyze_answer), balance report,
  final-answer extraction (methods/vexec/aops/answer_match.extract_final_answer).
Stage 2 (single process): sibling comparisons within question_id
  (answer_agrees_with_accepted -- votes/bounty cells only, accepted row
  excluded; answer_agrees_with_plurality -- label-free).
Outputs: <out>/features.parquet, manifest.json, funnel.json,
         audit_failing_identities.csv, audit_numeric_claims.csv
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from methods.vexec.aops.answer_match import extract_final_answer, compare_to_targets, normalize_answer_string  # noqa: E402
from methods.vexec.math_deep import latex_identities as LI  # noqa: E402

CELLS = {
    "mathse_va": dict(
        population=REPO / "datasets/math-stackexchange/v2_va/population.csv.gz",
        out=REPO / "outputs/vexec/math_deep/mathse_va",
        id_col="row_id", q_col="question_id", a_col="answer_id",
        carry=["row_id", "question_id", "answer_id", "group", "y_accepted", "y_vote", "accepted", "answer_year", "primary_tag"],
        accepted_col="accepted",
    ),
    "mathse_bounty": dict(
        population=REPO / "datasets/math-se/mathse_bounty/population.csv.gz",
        out=REPO / "outputs/vexec/math_deep/mathse_bounty",
        id_col="row_id", q_col="question_id", a_col="answer_id",
        carry=["row_id", "question_id", "answer_id", "group", "judgement", "split"],
        accepted_col=None,   # not in this population; filled from v2_va overlap (121 questions) in stage 2
    ),
}
CHUNK = 250
N_PROC = int(os.environ.get("VEXEC_NPROC", "6"))


# ------------------------------------------------------------- stage 1 ------
def _row_features(row_id: str, text: str, seed: int):
    body = LI.strip_question_prefix(text)
    rep = LI.analyze_answer(body, seed=seed, keep_steps=True)
    bal = LI.balance_report(body)
    ext = extract_final_answer(body, contest=None)
    n_chk = rep.n_checked
    parsed = rep.n_checked + rep.n_unresolved + rep.n_definitions + rep.n_ambiguous_equations
    f = {
        "row_id": row_id,
        # SURFACE
        "n_math_fragments": rep.n_fragments,
        "n_equalities": rep.n_equalities,
        "n_chain_equalities": rep.n_chain_equalities,
        "n_boxed": ext.n_boxed,
        "n_numeric_claims": rep.n_numeric_claims,
        # COVERAGE
        "n_equalities_parsed": parsed,
        "n_equalities_checked": n_chk,
        "n_chain_checked": rep.n_chain_checked,
        "n_const_checked": rep.n_const_checked,
        "n_definitions": rep.n_definitions,
        "n_ambiguous_equations": rep.n_ambiguous_equations,
        "n_unresolved": rep.n_unresolved,
        "n_unparsed": rep.n_unparsed,
        "n_skipped": rep.n_skipped,
        "parse_rate": (parsed / rep.n_equalities) if rep.n_equalities else np.nan,
        "identity_checkable": bool(n_chk > 0),
        "n_numeric_claims_checked": rep.n_numeric_claims_checked,
        # EXEC (A1)
        "share_equalities_hold": (rep.n_holds / n_chk) if n_chk else np.nan,
        "share_equalities_hold_loose": ((rep.n_holds + rep.n_holds_positive_only) / n_chk) if n_chk else np.nan,
        "any_equality_fails": (float(rep.n_fails > 0)) if n_chk else np.nan,
        "n_equality_fails": rep.n_fails,
        "share_chain_equalities_hold": (rep.n_chain_holds / rep.n_chain_checked) if rep.n_chain_checked else np.nan,
        "any_chain_equality_fails": (float(rep.n_chain_checked - rep.n_chain_holds > 0)) if rep.n_chain_checked else np.nan,
        "share_const_identities_hold": (rep.n_const_holds / rep.n_const_checked) if rep.n_const_checked else np.nan,
        # EXEC (A4)
        "share_numeric_claims_hold": (rep.n_numeric_claims_hold / rep.n_numeric_claims_checked) if rep.n_numeric_claims_checked else np.nan,
        "any_numeric_claim_fails": (float(rep.n_numeric_claims_hold < rep.n_numeric_claims_checked)) if rep.n_numeric_claims_checked else np.nan,
        # EXEC (A2)
        "latex_balanced": float(bal["latex_balanced"]),
        "braces_balanced": float(bal["braces_balanced"]),
        "envs_balanced": float(bal["envs_balanced"]),
        "left_right_balanced": float(bal["left_right_balanced"]),
        "display_delims_balanced": float(bal["display_delims_balanced"]),
        "inline_dollars_balanced": float(bal["inline_dollars_balanced"]),
        # A3 raw material (diagnostic)
        "has_extractable_answer": ext.raw is not None,
        "extraction_method": ext.method,
        "extracted_answer_raw": (ext.raw or "")[:300] if ext.raw is not None else None,
    }
    fails = [(row_id, st.lhs, st.rhs, st.in_chain, st.constant, st.is_display) for st in rep.steps if st.status == "checked_fails"]
    holds = [(row_id, st.lhs, st.rhs, st.in_chain, st.constant, st.is_display) for st in rep.steps if st.status == "checked_holds"]
    claims = [(row_id, a, b, c, d) for (a, b, c, d) in rep.numeric_claims]
    return f, fails, holds, claims


def _work(args):
    part_idx, rows, out_dir = args
    feats, fails, holds, claims = [], [], [], []
    for k, (rid, text) in enumerate(rows):
        try:
            f, fl, hl, cl = _row_features(rid, text, seed=part_idx * 10000 + k)
        except Exception as e:  # never lose a chunk to one pathological row
            f = {"row_id": rid, "error": type(e).__name__}
            fl, hl, cl = [], [], []
        feats.append(f); fails.extend(fl); holds.extend(hl); claims.extend(cl)
    pd.DataFrame(feats).to_parquet(out_dir / "chunks" / f"part_{part_idx:05d}.parquet", index=False)
    pd.DataFrame(fails, columns=["row_id", "lhs", "rhs", "in_chain", "constant", "is_display"]).to_parquet(out_dir / "chunks" / f"fails_{part_idx:05d}.parquet", index=False)
    pd.DataFrame(holds, columns=["row_id", "lhs", "rhs", "in_chain", "constant", "is_display"]).to_parquet(out_dir / "chunks" / f"holds_{part_idx:05d}.parquet", index=False)
    pd.DataFrame(claims, columns=["row_id", "symbol", "claimed_value", "status", "holds"]).to_parquet(out_dir / "chunks" / f"claims_{part_idx:05d}.parquet", index=False)
    return part_idx, len(feats)


def stage1(pop: pd.DataFrame, cfg: dict):
    out = cfg["out"]; (out / "chunks").mkdir(parents=True, exist_ok=True)
    n = len(pop)
    parts = list(range(0, n, CHUNK))
    todo = []
    for pi, start in enumerate(parts):
        if (out / "chunks" / f"part_{pi:05d}.parquet").exists():
            continue
        sub = pop.iloc[start:start + CHUNK]
        todo.append((pi, list(zip(sub[cfg["id_col"]].astype(str), sub["text"].astype(str))), out))
    print(f"[stage1] {n} rows, {len(parts)} chunks, {len(todo)} to do, {N_PROC} procs", flush=True)
    if todo:
        import multiprocessing as mp
        ctx = mp.get_context("fork")
        t0 = time.time()
        with ctx.Pool(N_PROC, maxtasksperchild=4) as pool:
            for i, (pi, m) in enumerate(pool.imap_unordered(_work, todo)):
                if i % 5 == 0:
                    print(f"  chunk {pi} done ({i + 1}/{len(todo)}) {time.time() - t0:.0f}s", flush=True)
    feats = pd.concat([pd.read_parquet(out / "chunks" / f"part_{pi:05d}.parquet") for pi in range(len(parts))], ignore_index=True)
    return feats


# ------------------------------------------------------------- stage 2 ------
def _answers_agree(a_raw: str, b_raw: str, seed: int) -> bool:
    """strict string / numeric / closed-form symbolic (AoPS tiers) OR
    free-symbol numeric equivalence (this module)."""
    m = compare_to_targets(a_raw, [b_raw])
    if m.loose:
        return True
    eq = LI.expressions_equivalent(a_raw, b_raw, seed=seed)
    return bool(eq)


def _group_work(args):
    """One question: returns {row_index: {col: value}} for the sibling checks."""
    gi, idx, raws, has, accf = args
    res = {int(i): {} for i in idx}
    comparable = [i for i in range(len(idx)) if has[i] and raws[i]]
    n_comp = len(comparable)
    for i in range(len(idx)):
        res[int(idx[i])]["n_comparable_answers"] = n_comp
    agree = {}
    if n_comp >= 2:
        for i in comparable:
            for j in comparable:
                if i < j:
                    agree[(i, j)] = _answers_agree(raws[i], raws[j], seed=gi)
        sizes = {i: 1 + sum(1 for j in comparable if j != i and agree[(min(i, j), max(i, j))]) for i in comparable}
        mx = max(sizes.values())
        n_at_max = len({i for i in comparable if sizes[i] == mx})
        for i in comparable:
            n_ag = sizes[i] - 1
            res[int(idx[i])]["n_siblings_agreeing"] = n_ag
            res[int(idx[i])]["agrees_with_any_sibling"] = float(n_ag > 0)
            res[int(idx[i])]["answer_agrees_with_plurality"] = float(sizes[i] == mx and mx >= 2 and n_at_max == mx)
    acc_pos = [i for i in range(len(idx)) if accf[i] == 1]
    if len(acc_pos) == 1:
        ai = acc_pos[0]
        acc_extractable = bool(has[ai] and raws[ai])
        for i in range(len(idx)):
            if i == ai:
                continue  # never scored: the accepted answer is the label of the sibling cell
            res[int(idx[i])]["accepted_answer_extractable"] = float(acc_extractable)
            if acc_extractable and has[i] and raws[i]:
                key = (min(i, ai), max(i, ai))
                v = agree[key] if key in agree else _answers_agree(raws[i], raws[ai], seed=gi)
                res[int(idx[i])]["answer_agrees_with_accepted"] = float(v)
    return res


def stage2(feats: pd.DataFrame, pop: pd.DataFrame, cfg: dict):
    q_col, a_col = cfg["q_col"], cfg["a_col"]
    df = pop[[c for c in cfg["carry"] if c in pop.columns]].merge(feats, on="row_id", how="left")
    # accepted flag for the sibling-agreement check (A3)
    if cfg["accepted_col"] and cfg["accepted_col"] in df.columns:
        acc = df[cfg["accepted_col"]].astype(float)
        df["_acc_source"] = "population"
    else:
        va = pd.read_csv(CELLS["mathse_va"]["population"], usecols=["question_id", "answer_id", "accepted"])
        acc_map = dict(zip(va["answer_id"].astype(int), va["accepted"].astype(int)))
        q_with = set(va["question_id"].astype(int))
        acc = df[a_col].astype(int).map(acc_map)
        acc[~df[q_col].astype(int).isin(q_with)] = np.nan
        df["_acc_source"] = "v2_va_overlap"
    df["_accepted_flag"] = acc.values
    df["answer_agrees_with_accepted"] = np.nan
    df["accepted_answer_extractable"] = np.nan
    df["answer_agrees_with_plurality"] = np.nan
    df["n_siblings_agreeing"] = np.nan
    df["n_comparable_answers"] = np.nan
    df["agrees_with_any_sibling"] = np.nan
    t0 = time.time()
    df = df.reset_index(drop=True)
    groups = df.groupby(q_col).indices
    raws_all = df["extracted_answer_raw"].values
    has_all = df["has_extractable_answer"].fillna(False).values.astype(bool)
    acc_all = df["_accepted_flag"].values
    jobs = []
    for gi, (q, idx) in enumerate(groups.items()):
        idx = np.asarray(idx)
        jobs.append((gi, idx, [raws_all[i] for i in idx], [bool(has_all[i]) for i in idx], [acc_all[i] for i in idx]))
    print(f"[stage2] {len(jobs)} question groups, {N_PROC} procs", flush=True)
    import multiprocessing as mp
    ctx = mp.get_context("fork")
    cols = ["n_comparable_answers", "n_siblings_agreeing", "agrees_with_any_sibling", "answer_agrees_with_plurality",
            "accepted_answer_extractable", "answer_agrees_with_accepted"]
    buf = {c: np.full(len(df), np.nan) for c in cols}
    with ctx.Pool(N_PROC, maxtasksperchild=50) as pool:
        for k, res in enumerate(pool.imap_unordered(_group_work, jobs, chunksize=8)):
            for ri, vals in res.items():
                for c, v in vals.items():
                    buf[c][ri] = v
            if k % 1000 == 0:
                print(f"  [stage2] {k}/{len(jobs)} groups {time.time() - t0:.0f}s", flush=True)
    for c in cols:
        df[c] = buf[c]
    return df


# ------------------------------------------------------------- manifest -----
def _cls(col):
    SURFACE = {"n_math_fragments", "n_equalities", "n_chain_equalities", "n_boxed", "n_numeric_claims"}
    COVER = {"n_equalities_parsed", "n_equalities_checked", "n_chain_checked", "n_const_checked", "n_definitions",
             "n_ambiguous_equations", "n_unresolved", "n_unparsed", "n_skipped", "parse_rate", "identity_checkable",
             "n_numeric_claims_checked", "has_extractable_answer", "n_comparable_answers", "accepted_answer_extractable"}
    EXEC = {"share_equalities_hold", "share_equalities_hold_loose", "any_equality_fails", "n_equality_fails",
            "share_chain_equalities_hold", "any_chain_equality_fails", "share_const_identities_hold",
            "share_numeric_claims_hold", "any_numeric_claim_fails", "latex_balanced", "braces_balanced",
            "envs_balanced", "left_right_balanced", "display_delims_balanced", "inline_dollars_balanced",
            "answer_agrees_with_plurality", "n_siblings_agreeing", "agrees_with_any_sibling"}
    EXEC_GATED = {"answer_agrees_with_accepted"}
    DIAG = {"extraction_method", "extracted_answer_raw", "error", "_accepted_flag", "_acc_source"}
    if col in SURFACE: return "SURFACE"
    if col in COVER: return "COVERAGE"
    if col in EXEC: return "EXEC"
    if col in EXEC_GATED: return "EXEC_ADMISSIBILITY_GATED"
    if col in DIAG: return "DIAGNOSTIC"
    return "CARRY"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True, choices=list(CELLS))
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    cfg = dict(CELLS[args.cell])
    if os.environ.get("VEXEC_OUT_ROOT"):
        cfg["out"] = Path(os.environ["VEXEC_OUT_ROOT"]) / args.cell
    out = cfg["out"]; out.mkdir(parents=True, exist_ok=True)
    pop = pd.read_csv(cfg["population"])
    if args.limit:
        pop = pop.head(args.limit)
    feats = stage1(pop, cfg)
    df = stage2(feats, pop, cfg)
    df.to_parquet(out / "features.parquet", index=False)
    # audits
    chunks = sorted((out / "chunks").glob("fails_*.parquet"))
    fails = pd.concat([pd.read_parquet(c) for c in chunks], ignore_index=True) if chunks else pd.DataFrame()
    if len(fails):
        fails = fails.merge(df[["row_id", cfg["q_col"]]], on="row_id", how="left")
        fails.to_csv(out / "audit_failing_identities.csv", index=False)
    chunks = sorted((out / "chunks").glob("claims_*.parquet"))
    claims = pd.concat([pd.read_parquet(c) for c in chunks], ignore_index=True) if chunks else pd.DataFrame()
    if len(claims):
        claims.to_csv(out / "audit_numeric_claims.csv", index=False)
    chunks = sorted((out / "chunks").glob("holds_*.parquet"))
    holds = pd.concat([pd.read_parquet(c) for c in chunks], ignore_index=True) if chunks else pd.DataFrame()
    if len(holds):
        holds.sample(min(500, len(holds)), random_state=0).to_csv(out / "audit_holding_identities_sample.csv", index=False)
    # funnel
    n = len(df)
    funnel = {
        "n_rows": n,
        "A1_identity": {
            "rows_with_math_fragment": int((df["n_math_fragments"] > 0).sum()),
            "rows_with_any_top_level_equality": int((df["n_equalities"] > 0).sum()),
            "equalities_total": int(df["n_equalities"].sum()),
            "equalities_parsed_both_sides": int(df["n_equalities_parsed"].sum()),
            "equalities_definition_shape_not_claims": int(df["n_definitions"].sum()),
            "equalities_ambiguous_equation_shape_failed": int(df["n_ambiguous_equations"].sum()),
            "equalities_unresolved_after_parse": int(df["n_unresolved"].sum()),
            "equalities_unparsed": int(df["n_unparsed"].sum()),
            "equalities_skipped_by_grammar": int(df["n_skipped"].sum()),
            "equalities_checked": int(df["n_equalities_checked"].sum()),
            "equalities_failed": int(df["n_equality_fails"].sum()),
            "rows_identity_checkable": int(df["identity_checkable"].fillna(False).astype(bool).sum()),
            "rows_with_any_failure": int((df["any_equality_fails"] == 1).sum()),
            "rows_chain_checkable": int((df["n_chain_checked"] > 0).sum()),
            "rows_const_checkable": int((df["n_const_checked"] > 0).sum()),
        },
        "A2_balance": {
            "rows_unbalanced": int((df["latex_balanced"] == 0).sum()),
            "by_check": {c: int((df[c] == 0).sum()) for c in ["braces_balanced", "envs_balanced", "left_right_balanced", "display_delims_balanced", "inline_dollars_balanced"]},
        },
        "A3_final_answer": {
            "rows_with_extractable_answer": int(df["has_extractable_answer"].fillna(False).astype(bool).sum()),
            "extraction_method_mix": {str(k): int(v) for k, v in df["extraction_method"].value_counts(dropna=False).items()},
            "rows_with_ge2_comparable_answers_in_question": int((df["n_comparable_answers"] >= 2).sum()),
            "rows_scored_agrees_with_plurality": int(df["answer_agrees_with_plurality"].notna().sum()),
            "rows_scored_agrees_with_accepted": int(df["answer_agrees_with_accepted"].notna().sum()),
            "accepted_flag_source": str(df["_acc_source"].iloc[0]),
            "rows_with_accepted_flag_known": int(df["_accepted_flag"].notna().sum()),
        },
        "A4_numeric_claims": {
            "claims_total": int(df["n_numeric_claims"].sum()),
            "claims_checked_against_prior_equation": int(df["n_numeric_claims_checked"].sum()),
            "rows_with_checked_claim": int((df["n_numeric_claims_checked"] > 0).sum()),
            "rows_with_failed_claim": int((df["any_numeric_claim_fails"] == 1).sum()),
        },
    }
    (out / "funnel.json").write_text(json.dumps(funnel, indent=2))
    manifest = {
        "cell": args.cell,
        "population": str(cfg["population"].relative_to(REPO)),
        "n_rows": n,
        "text_field": "text (QUESTION: title / ANSWER: body); only the ANSWER body is analysed",
        "forbidden_inputs_never_read_as_features": ["accepted", "y_accepted", "y_vote", "score", "judgement", "answer_position", "n_answers", "n_answers_on_q", "answer_score"],
        "columns": {c: {"class": _cls(c), "coverage": float(df[c].notna().mean()) if c in df.columns else None} for c in df.columns},
        "procedures": {
            "A1": "latex_identities.analyze_answer: top-level relation chains in display/inline math; sympy lark LaTeX parse (5 s SIGALRM); numeric equality at 5 random points (mixed-sign reals, then mixed-sign integers; positive-only holds bucketed separately), rel tol 1e-6; closed-form constants via evalf(30)",
            "A2": "latex_identities.balance_report: {} depth, \\begin/\\end stack, \\left/\\right counts, $$ and \\[ \\] parity, inline $ parity",
            "A3": "aops.answer_match.extract_final_answer + compare_to_targets tiers, then latex_identities.expressions_equivalent; answer_agrees_with_accepted excludes the accepted row and is NOT admissible for the accepted-answer cell",
            "A4": "single 'symbol = numeric constant' claims substituted into the nearest preceding equation in the same answer whose only free symbol is that symbol",
        },
        "parser": "sympy 1.14 parse_latex_lark (lark backend; no antlr, no network)",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(funnel, indent=2))


if __name__ == "__main__":
    main()
