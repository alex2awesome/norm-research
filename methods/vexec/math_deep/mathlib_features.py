#!/usr/bin/env python3
"""mathlib PR merged cell: V-exec features B1 (Lean syntax-level checks) and
B2 (name collisions vs a POST-HOC mathlib name index), joined to the
existing V' bank (22 diff-geometry columns + 33 tactic counts, per
methods/taste_decomposition/mathlib_verdict_layer1.py).

Population: methods/taste_decomposition/mathlib_verdict_data/accept_reject_clean.parquet
(7,956 rows; diff = the PR diff; group = area = top-level Mathlib/<Area>/).
Never read as features: labels, n_reviews, n_review_threads, merge_commit_oid,
head_oid, author_association, judgement.

Outputs: outputs/vexec/math_deep/mathlib/{features.parquet, manifest.json,
funnel.json, audit_sorry_prs.csv, audit_b2_collisions.csv, vprime.parquet}
"""
from __future__ import annotations

import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "methods/taste_decomposition"))
from methods.vexec.math_deep import lean_checks as LC  # noqa: E402

ML = REPO / "methods/taste_decomposition/mathlib_verdict_data"
OUT = REPO / "outputs/vexec/math_deep/mathlib"
INDEX = OUT / "name_index_posthoc.json.gz"

FORBIDDEN = ["judgement", "labels", "n_reviews", "n_review_threads", "merge_commit_oid", "head_oid", "author_association"]


def load_vprime(df: pd.DataFrame):
    """Same construction as mathlib_verdict_layer1.load_data (V' = diff
    features merged on `number` + tactic regex counts), without its A-bank."""
    import mathlib_verdict_layer1 as L1  # noqa: E402
    Vraw = pd.read_parquet(ML / "mathlib_diff_v_features.parquet")
    vf = [c for c in Vraw.columns if c != "number"]
    Vm = (df.merge(Vraw[["number"] + vf], on="number", how="left")[vf].apply(pd.to_numeric, errors="coerce").values.astype(float))
    n_missing = int(np.isnan(Vm).all(axis=1).sum())
    Vm = np.where(np.isnan(Vm), 0, Vm)
    tac = L1.tactic_counts(df["diff"])
    Vp = np.hstack([Vm, tac])
    names = vf + L1.TACTICS
    Vc, names_c = L1.clean_cols(Vp, names)
    return Vc, names_c, n_missing, L1.area_of


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(ML / "accept_reject_clean.parquet").reset_index(drop=True)
    print(f"population {df.shape}", flush=True)
    idx = json.load(gzip.open(INDEX, "rt"))
    names_idx = idx["names"]            # fq_name -> [file, kind]
    t0 = time.time()
    rows, sorry_rows, coll_rows = [], [], []
    for i, r in df.iterrows():
        rep = LC.analyze_pr(r["diff"])
        removed = set(rep.removed_names)
        # ---- B2 (post-hoc): fully-qualified names in NEW files only
        n_new_names = 0; n_same = 0; n_other = 0
        for path, kind, fq in rep.added_names_fq:
            if kind in ("instance", "example"):
                continue
            short = fq.split(".")[-1]
            if short in removed:
                continue  # moved within the PR
            n_new_names += 1
            hit = names_idx.get(fq)
            if hit is None:
                continue
            if hit[0] == path:
                n_same += 1
            else:
                n_other += 1
                if len(coll_rows) < 5000:
                    coll_rows.append({"number": r["number"], "new_file": path, "fq_name": fq, "posthoc_file": hit[0], "posthoc_kind": hit[1]})
        f = {
            "number": r["number"], "year": r["year"], "split": r["split"],
            # SURFACE
            "n_files": rep.n_files, "n_lean_files": rep.n_lean_files, "n_new_lean_files": rep.n_new_lean_files,
            "n_added_lines": rep.n_added_lines, "n_removed_lines": rep.n_removed_lines,
            "n_decls": rep.n_decls, "n_decls_touched": rep.n_decls_touched, "n_deprecated_attrs": rep.n_deprecated_attrs,
            "n_names_new_files": n_new_names,
            # COVERAGE
            "diff_truncated": float(rep.diff_truncated), "n_decls_judged": rep.n_decls_judged, "n_decls_incomplete": rep.n_decls_incomplete,
            "n_blocks_bracket_judged": rep.n_blocks_bracket_judged, "n_new_files_ns_judged": rep.n_new_files_ns_judged,
            "n_new_mathlib_files": rep.n_new_mathlib_files, "n_new_files_ns_unclosed_eof": rep.n_new_files_ns_unclosed_eof,
            # EXEC (B1)
            "has_sorry": (float(rep.has_sorry) if rep.has_sorry is not None else np.nan),
            "n_sorry_lines": rep.n_sorry_lines,
            "has_admit": (float(rep.has_admit) if rep.has_admit is not None else np.nan),
            "has_debug_cmds": (float(rep.has_debug_cmds) if rep.has_debug_cmds is not None else np.nan),
            "n_debug_cmd_lines": rep.n_debug_cmd_lines,
            "n_math_added_lines": rep.n_math_added_lines,
            "has_sorry_math": (float(rep.has_sorry_math) if rep.has_sorry_math is not None else np.nan),
            "n_sorry_lines_math": rep.n_sorry_lines_math,
            "has_debug_cmds_math": (float(rep.has_debug_cmds_math) if rep.has_debug_cmds_math is not None else np.nan),
            "n_debug_cmd_lines_math": rep.n_debug_cmd_lines_math,
            "decl_headers_wellformed_share": (rep.n_decls_wellformed / rep.n_decls_judged) if rep.n_decls_judged else np.nan,
            "any_decl_header_malformed": (float(rep.n_decls_wellformed < rep.n_decls_judged)) if rep.n_decls_judged else np.nan,
            "brackets_balanced": (float(rep.n_blocks_bracket_ok == rep.n_blocks_bracket_judged)) if rep.n_blocks_bracket_judged else np.nan,
            "brackets_balanced_share": (rep.n_blocks_bracket_ok / rep.n_blocks_bracket_judged) if rep.n_blocks_bracket_judged else np.nan,
            "ns_ends_match": (float(rep.n_new_files_ns_balanced == rep.n_new_files_ns_judged)) if rep.n_new_files_ns_judged else np.nan,
            "new_files_registered_share": (rep.n_new_mathlib_files_registered / rep.n_new_mathlib_files) if rep.n_new_mathlib_files else np.nan,
            "any_new_file_unregistered": (float(rep.n_new_mathlib_files_registered < rep.n_new_mathlib_files)) if rep.n_new_mathlib_files else np.nan,
            "deprecated_since_share": (rep.n_deprecated_with_since / rep.n_deprecated_attrs) if rep.n_deprecated_attrs else np.nan,
            "dup_decl_in_new_files": (float(rep.dup_decl_in_pr) if rep.dup_decl_in_pr is not None else np.nan),
            # EXEC (B2, POST-HOC index -> label-contaminated; diagnostics only)
            "posthoc_share_new_names_present_same_file": (n_same / n_new_names) if n_new_names else np.nan,
            "posthoc_share_new_names_present_other_file": (n_other / n_new_names) if n_new_names else np.nan,
            "posthoc_any_new_name_in_other_file": (float(n_other > 0)) if n_new_names else np.nan,
            "debug_cmds_found": ";".join(rep.debug_cmds_found),
            "example_snippets": json.dumps(rep.example_snippets)[:600],
        }
        rows.append(f)
        if rep.has_sorry:
            sorry_rows.append({"number": r["number"], "n_sorry_lines": rep.n_sorry_lines, "snippet": rep.example_snippets.get("sorry", "")})
        if i % 1000 == 0:
            print(f"  {i}/{len(df)} {time.time() - t0:.0f}s", flush=True)
    feat = pd.DataFrame(rows)
    Vc, vnames, n_missing_v, area_of = load_vprime(df)
    feat["area"] = df["diff"].astype(str).map(area_of).values
    feat["judgement"] = df["judgement"].values   # label carried for the readout only
    feat.to_parquet(OUT / "features.parquet", index=False)
    pd.DataFrame(Vc, columns=vnames).assign(number=df["number"].values).to_parquet(OUT / "vprime.parquet", index=False)
    pd.DataFrame(sorry_rows).to_csv(OUT / "audit_sorry_prs.csv", index=False)
    pd.DataFrame(coll_rows).to_csv(OUT / "audit_b2_collisions.csv", index=False)
    n = len(feat)
    funnel = {
        "n_rows": n,
        "B1": {
            "rows_with_added_lines": int((feat["n_added_lines"] > 0).sum()),
            "rows_diff_truncated_at_150k": int(feat["diff_truncated"].sum()),
            "decls_added": int(feat["n_decls"].sum()), "decls_touched": int(feat["n_decls_touched"].sum()),
            "decls_header_judged": int(feat["n_decls_judged"].sum()), "decls_incomplete_in_hunk": int(feat["n_decls_incomplete"].sum()),
            "rows_with_judged_headers": int((feat["n_decls_judged"] > 0).sum()),
            "rows_any_header_malformed": int((feat["any_decl_header_malformed"] == 1).sum()),
            "rows_with_bracket_judged_blocks": int((feat["n_blocks_bracket_judged"] > 0).sum()),
            "rows_brackets_unbalanced": int((feat["brackets_balanced"] == 0).sum()),
            "rows_has_sorry": int((feat["has_sorry"] == 1).sum()), "rows_has_admit": int((feat["has_admit"] == 1).sum()),
            "rows_has_debug_cmds": int((feat["has_debug_cmds"] == 1).sum()),
            "rows_with_math_added_lines": int((feat["n_math_added_lines"] > 0).sum()),
            "rows_has_sorry_math": int((feat["has_sorry_math"] == 1).sum()),
            "rows_has_debug_cmds_math": int((feat["has_debug_cmds_math"] == 1).sum()),
            "sorry_math_by_label": {str(k): int(v) for k, v in feat[feat["has_sorry_math"] == 1].groupby("judgement").size().items()},
            "debug_math_by_label": {str(k): int(v) for k, v in feat[feat["has_debug_cmds_math"] == 1].groupby("judgement").size().items()},
            "unregistered_by_label": {str(k): int(v) for k, v in feat[feat["any_new_file_unregistered"] == 1].groupby("judgement").size().items()},
            "rows_with_new_lean_files": int((feat["n_new_lean_files"] > 0).sum()),
            "rows_ns_judged": int((feat["n_new_files_ns_judged"] > 0).sum()), "rows_ns_end_mismatch": int((feat["ns_ends_match"] == 0).sum()),
            "rows_with_new_mathlib_files": int((feat["n_new_mathlib_files"] > 0).sum()),
            "rows_any_new_file_unregistered": int((feat["any_new_file_unregistered"] == 1).sum()),
            "rows_with_deprecated_attrs": int((feat["n_deprecated_attrs"] > 0).sum()),
            "rows_deprecated_missing_since": int((feat["deprecated_since_share"] < 1).sum()),
            "rows_dup_judged": int(feat["dup_decl_in_new_files"].notna().sum()), "rows_dup": int((feat["dup_decl_in_new_files"] == 1).sum()),
        },
        "B2_posthoc": {
            "index_head": idx["head"], "index_head_date": idx["head_date"], "index_n_names": idx["n_names"],
            "rows_with_new_file_names": int((feat["n_names_new_files"] > 0).sum()),
            "rows_any_name_in_other_file": int((feat["posthoc_any_new_name_in_other_file"] == 1).sum()),
            "mean_share_same_file_by_label": {str(k): float(v) for k, v in feat.groupby("judgement")["posthoc_share_new_names_present_same_file"].mean().items()},
            "mean_share_other_file_by_label": {str(k): float(v) for k, v in feat.groupby("judgement")["posthoc_share_new_names_present_other_file"].mean().items()},
        },
        "B3": {"status": "not attempted", "reason": "no lean/lake/elan on this machine (which lean; ~/.elan/bin absent); installing a toolchain is disallowed by the task; a mathlib olean cache is multi-GB. The parquet has no CI field (columns: number,title,diff,judgement,year,conv_prefix,author_association,size,addn,deletions,changed_files,n_reviews,n_review_threads,labels,head_oid,merge_commit_oid,split); `labels` carries CI-adjacent maintainer tags (ready-to-merge, merge-conflict) which are label-side and never used."},
        "Vprime": {"n_columns_after_clean": len(vnames), "rows_missing_in_diff_v_features": n_missing_v},
    }
    (OUT / "funnel.json").write_text(json.dumps(funnel, indent=2))
    manifest = {
        "cell": "mathlib_verdict", "population": str((ML / "accept_reject_clean.parquet").relative_to(REPO)), "n_rows": n,
        "group": "area (mathlib_verdict_layer1.area_of over the diff)", "label": "judgement (merged=1)",
        "forbidden_inputs_never_read_as_features": FORBIDDEN,
        "columns": {c: {"class": _cls(c), "coverage": float(pd.to_numeric(feat[c], errors="coerce").notna().mean())} for c in feat.columns},
        "vprime": {"path": "outputs/vexec/math_deep/mathlib/vprime.parquet", "n_columns": len(vnames), "names": vnames,
                   "source": "mathlib_verdict_data/mathlib_diff_v_features.parquet (22) + mathlib_verdict_layer1.tactic_counts (33), clean_cols drops degenerate"},
        "procedures": {
            "B1": "lean_checks.analyze_pr over the unified diff: added-header declaration blocks (block = header .. next column-0 command inside the hunk); header shape per kind after comment/string stripping and top-level ':=' split; bracket stack over complete blocks; sorry/admit and #debug commands in added code lines (non-test files for debug); namespace/section/mutual end-matching for NEW files (open-at-EOF is legal and reported separately); new Mathlib/*.lean registered via '+(public) import' in Mathlib.lean; @[deprecated] carries since; duplicate fq names within new files",
            "B2": "post-hoc index from a shallow mathlib4 clone (HEAD " + idx["head"] + ", " + idx["head_date"] + "); fq names of NEW-file declarations looked up; NOT time-matched",
            "B3": "not attempted (see funnel.json)",
        },
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(funnel, indent=2))


def _cls(c):
    SURFACE = {"n_files", "n_lean_files", "n_new_lean_files", "n_added_lines", "n_removed_lines", "n_decls", "n_decls_touched", "n_deprecated_attrs", "n_names_new_files", "n_math_added_lines"}
    COVER = {"diff_truncated", "n_decls_judged", "n_decls_incomplete", "n_blocks_bracket_judged", "n_new_files_ns_judged", "n_new_mathlib_files", "n_new_files_ns_unclosed_eof"}
    EXEC = {"has_sorry", "n_sorry_lines", "has_admit", "has_debug_cmds", "n_debug_cmd_lines", "has_sorry_math", "n_sorry_lines_math", "has_debug_cmds_math", "n_debug_cmd_lines_math",
            "decl_headers_wellformed_share", "any_decl_header_malformed",
            "brackets_balanced", "brackets_balanced_share", "ns_ends_match", "new_files_registered_share", "any_new_file_unregistered", "deprecated_since_share", "dup_decl_in_new_files"}
    POSTHOC = {"posthoc_share_new_names_present_same_file", "posthoc_share_new_names_present_other_file", "posthoc_any_new_name_in_other_file"}
    DIAG = {"debug_cmds_found", "example_snippets"}
    if c in SURFACE: return "SURFACE"
    if c in COVER: return "COVERAGE"
    if c in EXEC: return "EXEC"
    if c in POSTHOC: return "EXEC_POSTHOC_LABEL_CONTAMINATED"
    if c in DIAG: return "DIAGNOSTIC"
    return "CARRY"


if __name__ == "__main__":
    main()
