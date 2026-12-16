#!/usr/bin/env python3
"""Step 2+3: compute the new cheap static (V-exec/code) checks per PR from the
diff/patch text ONLY, and write outputs/vexec/code/features.parquet +
outputs/vexec/code/manifest.json.

Run with: /Users/spangher/miniconda3/bin/python3 methods/vexec/code/extract_features.py

Inputs used (ALL pre-review, submitter-visible, no outcome-side information):
  - the PR's own unified diff/patch text (datasets/code-review/pr_test_execution/
    batch_runs/<repo>/diffs/*.diff) -- this is exactly the patch the docker
    test-execution fleet applied, so features here are computed on precisely
    the same artifact the existing 17 v_exec columns were derived FROM (just
    without running it).
Inputs explicitly NOT used: merge_commit_sha, merged_at, closed_at, verdict,
rc, review comments, or any label. See build_population.py's LABEL_MAP for
the one place a label is read, and note it is read only to populate the
`judgement` column of the OUTPUT table, never as a feature input.
"""
from __future__ import annotations

import glob
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vexec_lib as vl  # noqa: E402
from build_population import build as build_pop, PR_TEST_EXEC  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = REPO_ROOT / "outputs/vexec/code"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RUFF_BIN = shutil.which("ruff")

# ---------------------------------------------------------------- ve_builds
# Coordinator request (2026-09-08): inspect the docker-fleet outputs for a
# recorded build-success flag and promote it into an explicit ve_builds EXEC
# column. Source: the SAME batch_runs/<repo>/verdicts.jsonl the existing
# ve_env_bad / ve_v_* columns are built from (readout_code_v3.py build_v()) --
# this is fleet EXECUTION metadata, not PR-submitted content, so it is NOT
# part of the "new, cheap static layer" and is reported as its own,
# separately-labeled diagnostic column rather than folded into the new-EXEC
# feature set (folding it in would just re-inject the existing bank's own
# ve_env_bad information under a new name).
BUILD_FAILED_OR_UNKNOWN_PREFIXES = (
    "env_broken", "baseline_build", "runner_no", "unknown_build",
    "wall_timeout", "no_gradle",
)
BUILD_FAILED_OR_UNKNOWN_EXACT = {
    "missing_diff", "patch_apply_failed", "checkout_parent_failed", "no_repo",
    "missing_base_sha", "no_maven", "conflicting_verdicts", "post_build_failed",
    "provenance_patched_tree_mismatch", "transplant",
}


def load_fleet_verdicts() -> pd.DataFrame:
    rows = []
    for f in glob.glob(str(PR_TEST_EXEC / "batch_runs/*/verdicts.jsonl")):
        repo = Path(f).parent.name
        for line in open(f, encoding="utf-8", errors="replace"):
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            rows.append({"row_id": f"{repo}/{d.get('pr_number')}", "verdict": d.get("verdict")})
    vdf = pd.DataFrame(rows).drop_duplicates("row_id", keep="first")
    return vdf


def verdict_to_ve_builds(verdict) -> float:
    if verdict is None or (isinstance(verdict, float) and np.isnan(verdict)):
        return np.nan
    v = str(verdict)
    if v in BUILD_FAILED_OR_UNKNOWN_EXACT or v.startswith(BUILD_FAILED_OR_UNKNOWN_PREFIXES):
        return 0.0
    return 1.0


def read_diff(path: str, cap: int) -> str | None:
    try:
        size = Path(path).stat().st_size
    except OSError:
        return None
    if size > cap:
        return None
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


MAX_LINT_UNIT_BYTES = 300_000  # don't bother linting a single huge blob addition;
# parses_share/compiles_share still score it (ast.parse is transient, freed
# right after use) -- this only bounds what we KEEP ON DISK for the batched
# ruff pass, so a run over a heavy-tailed diff-size corpus can't accumulate
# unbounded memory (see notes/2026-09-10__vexec_code.md, memory-bug caveat).


def check_module_roots(pop: pd.DataFrame) -> dict:
    """Per-repo check (coordinator follow-up): is there a resolvable go.mod
    (+full checkout) or Cargo.toml (+vendored deps) anywhere near the local
    diffs, i.e. could `go vet`/`cargo check` even be attempted? batch_runs/
    only ever synced diff files (no repo checkout) for this dataset --
    checked directly here rather than assumed, per repo."""
    out = {}
    for repo in sorted(pop["repo"].unique()):
        diff_dir = PR_TEST_EXEC / "batch_runs" / repo / "diffs"
        out[repo] = vl.local_go_or_rust_module_root(None, diff_dir)
    return out


def main():
    pop, disagree = build_pop()
    assert disagree == 0
    pop = pop.reset_index(drop=True)
    n = len(pop)
    print(f"population: n={n} repos={pop['repo'].nunique()}")

    module_roots = check_module_roots(pop)
    n_repos_with_go_mod = sum(1 for v in module_roots.values() if v["has_go_mod"])
    n_repos_with_cargo_toml = sum(1 for v in module_roots.values() if v["has_cargo_toml"])
    print(f"module-root check: {n_repos_with_go_mod}/{len(module_roots)} repos have a local "
          f"go.mod, {n_repos_with_cargo_toml}/{len(module_roots)} have a local Cargo.toml "
          f"(both expected 0 -- only diff files were synced locally, no checkouts) "
          f"=> go vet / cargo check NOT attempted for any repo", flush=True)

    rows = []
    lint_meta = []  # (row_idx, unit_kind, filename) -- content lives on disk, not RAM
    size_capped = 0
    compiles_by_ext_totals = {}  # ext -> [n_checkable, n_ok]
    compiles_blocked_total = 0
    n_lint_unit_too_big = 0

    lint_tmpdir = tempfile.mkdtemp(prefix="vexec_ruff_")
    lint_tmpdir_p = Path(lint_tmpdir)

    # go/rust units are only COLLECTED here (no subprocess); resolved in one
    # batched pass after the main loop (see vexec_lib.GoRustBatchResolver's
    # docstring for why -- one gofmt process per unit does not scale to this
    # corpus's ~86K Go units).
    go_rust_resolver = vl.GoRustBatchResolver()

    for i, r in pop.iterrows():
        if i % 500 == 0:
            print(f"... progress {i}/{n}", flush=True)
        text = read_diff(r["diff_abspath"], vl.MAX_DIFF_BYTES)
        if text is None:
            size_capped += 1
            rows.append({"row_id": r["row_id"], "size_capped": True})
            continue

        files = vl.split_files(text)

        hhc = vl.hunk_headers_consistent(files)
        pw = vl.patch_wellformed(text)
        cm = vl.conflict_markers_present(text)

        # -- python parse-share --------------------------------------------
        units = vl.added_python_units(files)
        n_checkable = n_ok = n_whole_checkable = n_whole_ok = 0
        for uid, src, whole in units:
            status, cand = vl.parse_python_block_with_candidate(src)
            if status is None:
                continue
            n_checkable += 1
            n_ok += int(status)
            if whole:
                n_whole_checkable += 1
                n_whole_ok += int(status)
            if status:  # only lint content we've certified actually parses
                if len(cand) > MAX_LINT_UNIT_BYTES:
                    n_lint_unit_too_big += 1
                else:
                    fname = f"u{len(lint_meta):07d}.py"
                    (lint_tmpdir_p / fname).write_text(cand, encoding="utf-8")
                    lint_meta.append((i, "whole" if whole else "fragment", fname))
            del cand
        py_share = (n_ok / n_checkable) if n_checkable else np.nan
        del units

        # -- config validity (whole newly-added files only) -----------------
        cfg_files = vl.added_config_files(files)
        n_cfg = len(cfg_files)
        n_cfg_ok = sum(vl.config_valid(fmt, src) for _, fmt, src in cfg_files)
        cfg_share = (n_cfg_ok / n_cfg) if n_cfg else np.nan

        # -- "this compiles" (language-general; coordinator request) --------
        # .py/.js/.mjs/.cjs resolved inline (cheap: compile() is in-process,
        # node subprocess volume is low). .go/.rs units are only COLLECTED
        # here -- resolved in one batched pass after the loop (see
        # go_rust_resolver above / vexec_lib.GoRustBatchResolver).
        comp = vl.compiles_for_pr(files)
        compiles_blocked_total += comp["blocked_by_tooling"]
        for ext, (ck, ok) in comp["by_ext"].items():
            d = compiles_by_ext_totals.setdefault(ext, [0, 0])
            d[0] += ck
            d[1] += ok
        vl.collect_go_rust_units(files, i, go_rust_resolver)

        # -- SURFACE ----------------------------------------------------------
        n_test_files = vl.n_test_files_touched(files)
        n_test_funcs = vl.n_added_test_functions(text)
        dbg = vl.debug_artifact_count(text)
        dbg_total = sum(dbg.values())

        rows.append({
            "row_id": r["row_id"],
            "size_capped": False,
            "n_files": len(files),
            "patch_wellformed": pw,
            "hunk_headers_consistent": hhc,
            "conflict_markers_present": cm,
            "added_python_n_checkable": n_checkable,
            "added_python_n_whole_new_file_checkable": n_whole_checkable,
            "added_python_parses_share": py_share,
            "added_config_n_checkable": n_cfg,
            "added_config_valid_share": cfg_share,
            # compiles_pyjs_* are py/js-only tallies from this loop; go/rust
            # tallies are added in a post-loop step (see go_rust_resolver)
            # and combined into the final compiles_n_checkable/compiles_share
            # columns further below -- NOT final values yet.
            "compiles_pyjs_n_checkable": comp["n_checkable"],
            "compiles_pyjs_n_ok": comp["n_ok"],
            "compiles_blocked_by_tooling": comp["blocked_by_tooling"],
            "n_test_files_touched": n_test_files,
            "n_added_test_functions": n_test_funcs,
            "debug_artifact_count": dbg_total,
            "has_debug_artifact": int(dbg_total > 0),
        })

    feat = pd.DataFrame(rows)

    # --------------------------------------------------- batched go/rust ---
    print(f"resolving {len(go_rust_resolver.units)} collected go/rust units "
          f"in a batched pass...", flush=True)
    t_resolve0 = time.time()
    go_rust_results = go_rust_resolver.resolve()
    print(f"go/rust batch resolve done in {time.time() - t_resolve0:.1f}s", flush=True)
    per_row_go = {}   # row_idx -> [n_checkable, n_ok]
    per_row_rust = {}
    for (row_idx, ext), checkable, ok in go_rust_results:
        d = (per_row_go if ext == ".go" else per_row_rust).setdefault(row_idx, [0, 0])
        if checkable:
            d[0] += 1
            d[1] += int(bool(ok))
        gd = compiles_by_ext_totals.setdefault(ext, [0, 0])
        if checkable:
            gd[0] += 1
            gd[1] += int(bool(ok))

    def _share_and_n(d):
        ck, ok = d
        return (ck, ok / ck if ck else np.nan)

    go_n = feat.index.map(lambda i: _share_and_n(per_row_go.get(i, [0, 0]))[0])
    go_s = feat.index.map(lambda i: _share_and_n(per_row_go.get(i, [0, 0]))[1])
    rs_n = feat.index.map(lambda i: _share_and_n(per_row_rust.get(i, [0, 0]))[0])
    rs_s = feat.index.map(lambda i: _share_and_n(per_row_rust.get(i, [0, 0]))[1])
    feat["go_parses_n_checkable"] = list(go_n)
    feat["go_parses_share"] = list(go_s)
    feat["rust_parses_n_checkable"] = list(rs_n)
    feat["rust_parses_share"] = list(rs_s)

    # final, all-languages compiles_n_checkable/compiles_share = py/js (from
    # the main loop) + go/rust (from the batch resolve above).
    feat["compiles_n_checkable"] = (feat["compiles_pyjs_n_checkable"]
                                    + feat["go_parses_n_checkable"]
                                    + feat["rust_parses_n_checkable"])
    compiles_n_ok = (feat["compiles_pyjs_n_ok"]
                     + feat["go_parses_n_checkable"] * feat["go_parses_share"].fillna(0)
                     + feat["rust_parses_n_checkable"] * feat["rust_parses_share"].fillna(0))
    feat["compiles_share"] = np.where(feat["compiles_n_checkable"] > 0,
                                      compiles_n_ok / feat["compiles_n_checkable"].replace(0, np.nan),
                                      np.nan)

    # carry the population's own id/group/label/split columns along so
    # features.parquet is self-contained (readout.py needs repo + judgement).
    feat = pop[["row_id", "repo", "pr_number", "judgement", "split",
               "in_aligned_pop"]].merge(feat, on="row_id", how="left")
    print(f"size-capped rows (diff > {vl.MAX_DIFF_BYTES} bytes, skipped): {size_capped}")
    n_compiles_applicable = int(feat["compiles_share"].notna().sum())
    n_go_applicable = int(feat["go_parses_share"].notna().sum())
    n_rust_applicable = int(feat["rust_parses_share"].notna().sum())
    print(f"compiles: applicable (>=1 checkable py/js/go/rust unit) on "
          f"{n_compiles_applicable}/{n} rows; by-ext (checkable, ok): "
          f"{compiles_by_ext_totals}; blocked-by-tooling units (java/ts/tsx/jsx, not "
          f"counted as applicable or failing): {compiles_blocked_total}")
    print(f"go_parses_share applicable on {n_go_applicable}/{n} rows; "
          f"rust_parses_share applicable on {n_rust_applicable}/{n} rows")

    # -------------------------------------------------------- ve_builds join
    # See module-level comment: derived from the EXISTING fleet verdict field,
    # reported separately from the new-EXEC bundle.
    fleet_verdicts = load_fleet_verdicts()
    feat = feat.merge(fleet_verdicts, on="row_id", how="left")
    feat["ve_builds"] = feat["verdict"].map(verdict_to_ve_builds)
    n_ve_builds_applicable = int(feat["ve_builds"].notna().sum())
    print(f"ve_builds (derived from existing fleet verdict field): applicable on "
          f"{n_ve_builds_applicable}/{n} rows ({feat['ve_builds'].mean():.4f} build-success "
          f"rate among applicable)")
    feat = feat.drop(columns=["verdict"])

    # ------------------------------------------------------------------ lint
    # lint_meta entries' source content already lives on disk (lint_tmpdir),
    # written incrementally during the main loop above -- NOT held in RAM as
    # one big list of strings (that was the cause of an OOM kill on the first
    # two run attempts; see notes/2026-09-10__vexec_code.md).
    lint_count = {}
    lint_whole_count = {}
    lint_fragment_count = {}
    n_lint_units_whole = sum(1 for _, k, _ in lint_meta if k == "whole")
    n_lint_units_fragment = sum(1 for _, k, _ in lint_meta if k == "fragment")
    print(f"lint units on disk: {len(lint_meta)} ({n_lint_units_whole} whole, "
          f"{n_lint_units_fragment} fragment); {n_lint_unit_too_big} unit(s) skipped "
          f"for exceeding {MAX_LINT_UNIT_BYTES} bytes")

    if RUFF_BIN and lint_meta:
        name_to_idx = {fname: (i, kind) for i, kind, fname in lint_meta}
        proc = subprocess.run(
            [RUFF_BIN, "check", "--select", "F,E9", "--no-cache", "--isolated",
             "--output-format", "json", str(lint_tmpdir_p)],
            capture_output=True, text=True,
        )
        try:
            diags = json.loads(proc.stdout) if proc.stdout.strip() else []
        except json.JSONDecodeError:
            diags = []
            print("WARNING: could not parse ruff JSON output", file=sys.stderr)
        per_file = {}
        for d in diags:
            fn = Path(d["filename"]).name
            per_file[fn] = per_file.get(fn, 0) + 1
        for fname, (i, kind) in name_to_idx.items():
            c = per_file.get(fname, 0)
            lint_count[i] = lint_count.get(i, 0) + c
            if kind == "whole":
                lint_whole_count[i] = lint_whole_count.get(i, 0) + c
            else:
                lint_fragment_count[i] = lint_fragment_count.get(i, 0) + c
    elif lint_meta:
        print("WARNING: ruff not found on PATH -- lint columns left as NaN "
              "(no other lint tool was available; see manifest 'lint tool' note)",
              file=sys.stderr)

    shutil.rmtree(lint_tmpdir_p, ignore_errors=True)

    feat["lint_error_count"] = feat["row_id"].map(
        lambda rid: np.nan) if not RUFF_BIN else feat.index.map(
        lambda i: lint_count.get(i, 0) if (i in feat.index and not feat.loc[i, "size_capped"]
                                            and feat.loc[i, "added_python_n_checkable"] > 0)
        else np.nan)
    # lint_error_count is only "applicable" (non-NaN) where there was >=1
    # parse-OK python unit to lint; PRs with zero checkable python content
    # get NaN (not zero) so they don't get scored as "clean" by construction.
    feat["has_lint_error"] = (feat["lint_error_count"] > 0).astype(float)
    feat.loc[feat["lint_error_count"].isna(), "has_lint_error"] = np.nan

    n_lint_applicable = int(feat["lint_error_count"].notna().sum())
    n_lint_any_error = int((feat["lint_error_count"] > 0).sum())
    print(f"lint applicable on {n_lint_applicable}/{n} rows "
          f"({n_lint_any_error} with >=1 F-code diagnostic); "
          f"lint units: {n_lint_units_whole} whole-file, {n_lint_units_fragment} fragment")

    feat.to_parquet(OUT_DIR / "features.parquet", index=False)
    print(f"wrote {OUT_DIR / 'features.parquet'} shape={feat.shape}")

    # -------------------------------------------------------------- manifest
    def cov(col, denom_col=None):
        s = feat[col]
        applicable = s.notna()
        return {
            "n_applicable": int(applicable.sum()),
            "coverage": float(applicable.mean()),
        }

    manifest = {
        "built_by": "methods/vexec/code/extract_features.py 2026-09-10",
        "population": {
            "n_pop_full": int(n),
            "n_repos_pop_full": int(pop["repo"].nunique()),
            "n_pop_aligned": int(pop["in_aligned_pop"].sum()),
            "n_repos_pop_aligned": int(pop.loc[pop["in_aligned_pop"], "repo"].nunique()),
            "id_column": "row_id (repo/pr_number, same convention as V_matrix_v3.parquet)",
            "group_column": "repo",
            "label_column": "judgement (1=merged/accepted, 0=closed-unmerged) -- read "
                             "ONLY from pr_test_execution manifest.jsonl's own "
                             "'judgement' field / joined V_matrix_v3.judgement for "
                             "the aligned subset (100% agreement verified on the "
                             "675-row overlap); NEVER used as a feature input",
            "size_capped_rows": int(size_capped),
            "size_cap_bytes": vl.MAX_DIFF_BYTES,
        },
        "no_outcome_leakage_statement": (
            "Every feature below is computed from the PR's own diff/patch text "
            "(datasets/code-review/pr_test_execution/batch_runs/<repo>/diffs/*.diff), "
            "which is the exact patch the docker fleet applied to score the "
            "existing v_exec columns -- i.e. content available to a reviewer at "
            "submission time. No feature reads merge status, verdict/rc, review "
            "comments, merge_commit_sha, merged_at/closed_at, or any label field."
        ),
        "columns": {
            "patch_wellformed": {
                "class": "EXEC",
                "procedure": "unidiff.PatchSet(text) parses without error AND yields "
                             ">=1 file (a permissive-parse guard: unidiff otherwise "
                             "silently returns an empty PatchSet for non-diff text); "
                             "falls back to a hand-rolled structural check if unidiff "
                             "is not installed.",
                "inputs": "raw diff text",
                **cov("patch_wellformed"),
            },
            "hunk_headers_consistent": {
                "class": "EXEC",
                "procedure": "identity check on the patch itself: every `@@ -a,b +c,d @@` "
                             "header's (b,d) line counts must equal the number of "
                             "context+removed / context+added lines actually present in "
                             "that hunk's body. 1.0 = all hunks consistent, 0.0 = >=1 "
                             "inconsistent hunk, NaN = no parseable hunks found.",
                "inputs": "raw diff text (hand-rolled parser, independent of unidiff)",
                **cov("hunk_headers_consistent"),
            },
            "conflict_markers_present": {
                "class": "EXEC",
                "procedure": "exact match of '<<<<<<<' / '=======' / '>>>>>>>' at the "
                             "start of an ADDED line's content (a PR opened without "
                             "resolving a merge/rebase conflict).",
                "inputs": "raw diff text",
                **cov("conflict_markers_present"),
            },
            "added_python_parses_share": {
                "class": "EXEC",
                "procedure": "for each modified/added .py file, reconstruct maximal "
                             "contiguous runs of pure added lines per hunk (the whole "
                             "file, when it is newly added) and ast.parse each block "
                             "(after a Python-tokenizer completeness gate that refuses "
                             "to score a block that isn't self-contained, e.g. mid "
                             "multi-line string/bracket -- those are excluded from the "
                             "denominator, not scored as failures). Share = parses_ok / "
                             "checkable. No post-image file exists locally for modified "
                             "files (only the diff was synced), so this is the fallback "
                             "block-reconstruction mode described in the task spec, not "
                             "the full-post-image mode.",
                "inputs": "raw diff text",
                "caveat": "KNOWN DOWNWARD BIAS: a block that is actually a continuation "
                          "of a multi-line docstring/comment opened in a context line we "
                          "don't have can look tokenizer-complete on its own and still "
                          "fail ast.parse -- inspected examples confirm this (e.g. "
                          "captum pr_1752, two docstring-continuation blocks). Whole "
                          "newly-added files (added_python_n_whole_new_file_checkable) "
                          "do not have this problem since the WHOLE file is present.",
                **cov("added_python_parses_share"),
            },
            "added_config_valid_share": {
                "class": "EXEC",
                "procedure": "whole NEWLY ADDED (not modified) .json/.yaml/.yml/.toml "
                             "files only -- a modified config file's diff is a partial "
                             "snippet interleaved with old lines and essentially never "
                             "parses standalone, so only full new files are checked. "
                             "json.loads / yaml.safe_load / tomllib.loads.",
                "inputs": "raw diff text",
                **cov("added_config_valid_share"),
            },
            "compiles_share": {
                "class": "EXEC",
                "procedure": "top-priority column requested by the user: a language-"
                             "general 'this compiles' check, pooled across every "
                             "checkable language. .py units -> compile(src, '<unit>', "
                             "'exec') (python_compiles, stricter than bare ast.parse); "
                             ".js/.mjs/.cjs units -> `node --check` on the reconstructed "
                             "unit saved as .mjs (avoids a verified false-positive where "
                             "node's CommonJS default rejects plain import/export syntax "
                             "under a literal .js extension); .go units -> `gofmt -e` "
                             "(coordinator follow-up); .rs units -> `rustfmt --check "
                             "--edition 2021` (coordinator follow-up, but 0 .rs files "
                             "are touched anywhere in this population -- see "
                             "rust_parses_share). All gated by a hand-rolled "
                             "brace/paren/bracket/string balance scanner (shared across "
                             "js/go/rust: Go and JS have the same comment/string lexical "
                             "shape; documented imprecision for Go raw strings and Rust "
                             "lifetimes/nested comments, costs coverage only) so "
                             "incomplete fragments are excluded rather than scored as "
                             "failures (same spirit as the Python tokenize gate). "
                             ".jsx/.tsx/.ts and .java are NOT checkable with tools "
                             "installed on this machine (no network install permitted) "
                             "-- see 'blocked_by_tooling' below and skipped_checks.compiles_java_ts_jsx.",
                "inputs": "raw diff text",
                "coverage_detail": {
                    "checkable_ok_by_ext": compiles_by_ext_totals,
                    "blocked_by_tooling_units_total": compiles_blocked_total,
                    "blocked_by_tooling_meaning": "reconstructed added-content units in "
                        ".java/.ts/.tsx/.jsx files, counted but excluded from both the "
                        "checkable and ok tallies (not scored either way)",
                },
                **cov("compiles_share"),
            },
            "go_parses_share": {
                "class": "EXEC",
                "procedure": "coordinator follow-up (2026-09-08): `gofmt -e` on each "
                             "reconstructed added .go unit. gofmt (the CLI) requires a "
                             "complete `package X` source file and rejects bare "
                             "fragments outright regardless of their own validity "
                             "(verified empirically: a bare function decl, a bare "
                             "if-statement, and a bare import line all fail with "
                             "\"expected 'package', found ...\") -- so, exactly like the "
                             "Python `if True:` trick, fragments are tried under 3 "
                             "synthetic wrappings (bare top-level decl, wrapped in a "
                             "function body for statement lists, wrapped in an import "
                             "block) and accepted if ANY parses; a whole newly-added "
                             ".go file (which already has its own package clause) is "
                             "tried raw first.",
                "inputs": "raw diff text",
                "toolchain": {"gofmt": vl.GOFMT_BIN, "go": vl.GO_BIN},
                "go_vet_status": "NOT ATTEMPTED. `go vet ./...` needs a resolvable "
                    "module (buildable imports), which needs the actual repository "
                    "checkout on disk. Checked directly for every repo in this "
                    "population's local batch_runs/<repo>/ tree: no go.mod, no checkout "
                    "directory exists anywhere locally (only diffs/, logs/, and "
                    "manifest/verdict jsonl files were synced from sk3) -- see "
                    "module_root_check below.",
                **cov("go_parses_share"),
            },
            "rust_parses_share": {
                "class": "EXEC",
                "procedure": "coordinator follow-up (2026-09-08): `rustfmt --check "
                             "--edition 2021` on each reconstructed added .rs unit. "
                             "Verified empirically that rustfmt distinguishes a pure "
                             "reformatting diff (written to stdout, exit 1) from a "
                             "genuine parse error (an `error: ...` diagnostic on "
                             "stderr, exit 1) -- plain exit-code checking cannot tell "
                             "these apart, so the check reads stderr. rustfmt accepts a "
                             "bare top-level item (fn/struct/enum/impl/...) directly "
                             "without wrapping (verified); a bare statement list needs "
                             "an enclosing `fn` wrapper (also verified: a bare `if` "
                             "block fails with 'expected item, found keyword `if`').",
                "inputs": "raw diff text",
                "toolchain": {"rustfmt": vl.RUSTFMT_BIN, "cargo": vl.CARGO_BIN,
                             "rustc": vl.RUSTC_BIN},
                "cargo_check_status": "NOT ATTEMPTED (no Cargo.toml + vendored deps "
                    "present locally for any repo -- see module_root_check below) AND "
                    "MOOT: 0 .rs files are touched anywhere in this 5,919-row "
                    "population (checked directly: 'helix', the one repo name that "
                    "suggested Rust, turns out to be a Java project in this corpus, "
                    "not the Rust editor -- confirmed via its diffs' file extensions: "
                    "414 .java, 0 .rs).",
                **cov("rust_parses_share"),
            },
            "module_root_check": {
                "note": "per-repo check of whether go.mod/Cargo.toml + a real checkout "
                        "exist locally (would enable go vet / cargo check); see "
                        "go_parses_share.go_vet_status / rust_parses_share.cargo_check_status",
                "n_repos_checked": len(module_roots),
                "n_repos_with_go_mod": n_repos_with_go_mod,
                "n_repos_with_cargo_toml": n_repos_with_cargo_toml,
                "detail": module_roots,
            },
            "lint_error_count": {
                "class": "EXEC",
                "procedure": f"{'ruff check --select F,E9' if RUFF_BIN else 'NOT RUN (ruff not on PATH)'} "
                             "on every reconstructed Python unit that already passed "
                             "added_python_parses_share's parse check (whole new files + "
                             "parse-OK fragments) -- F-codes only (undefined names F821, "
                             "unused imports F401, redefinitions F811, etc.) plus E9 "
                             "syntax errors; counted only on units we already certified "
                             "as syntactically valid on their own.",
                "inputs": "the exact candidate string that ast.parse accepted for each "
                          "reconstructed unit",
                "caveat": "Fragment-level linting (modified files) has an ELEVATED "
                          "false-positive rate for F821 (undefined name) because a "
                          "reconstructed hunk block lacks the surrounding imports/class "
                          "scope that would define names it uses; F401/F811 are more "
                          "trustworthy at fragment granularity. Whole-new-file units "
                          f"({n_lint_units_whole} of them) do not have this problem. "
                          f"{n_lint_units_fragment} fragment units were linted. "
                          f"{n_lint_unit_too_big} unit(s) exceeded {MAX_LINT_UNIT_BYTES} "
                          "bytes and were scored for added_python_parses_share/"
                          "compiles_share but skipped for lint (parses_share still "
                          "counts them; only the lint pass skips them).",
                **cov("lint_error_count"),
            },
            "has_lint_error": {
                "class": "EXEC",
                "procedure": "lint_error_count > 0",
                "inputs": "derived from lint_error_count",
                **cov("has_lint_error"),
            },
            "n_test_files_touched": {
                "class": "SURFACE",
                "procedure": "count of touched files whose path matches the SAME "
                             "TEST_PATH_RE used by the existing V bank's vt_n_test_files "
                             "(methods/taste_decomposition/closure/code_v3/abank_rescore/"
                             "readout_code_v3.py) -- reused, not redefined, so this is "
                             "NOT a duplicate metric family with different semantics; it "
                             "is presented here because the existing vt_n_test_files is "
                             "counted over the v3 ENRICHED text's file list while this one "
                             "is counted over the raw diff directly (population differs).",
                "inputs": "raw diff text (file headers)",
                **cov("n_test_files_touched"),
            },
            "n_added_test_functions": {
                "class": "SURFACE",
                "procedure": "count of added lines matching `def test_\\w*(`",
                "inputs": "raw diff text",
                **cov("n_added_test_functions"),
            },
            "debug_artifact_count": {
                "class": "SURFACE",
                "procedure": "count of added lines matching print(/console.log(/"
                             "pdb.set_trace()/import pdb/breakpoint()/debugger;/"
                             "TODO|FIXME|XXX",
                "inputs": "raw diff text",
                **cov("debug_artifact_count"),
            },
            "has_debug_artifact": {
                "class": "SURFACE",
                "procedure": "debug_artifact_count > 0",
                "inputs": "derived from debug_artifact_count",
                **cov("has_debug_artifact"),
            },
        },
        "skipped_checks": {
            "ci_passing": "SKIPPED. No pre-review CI/check-run status field exists in "
                          "the local metadata (pr_test_execution manifest.jsonl fields: "
                          "base_sha, head_sha, merge_commit_sha, author_login, "
                          "author_association, author_type, draft, created_at, "
                          "closed_at, updated_at, merged_at, era_id, corpus, "
                          "rejection_check, skip_reason, judgement, pr_number -- no "
                          "check-run/status field at all, pre- or post-decision). "
                          "Per the task's rule, we do not fabricate a proxy and do not "
                          "use merged_at/closed_at (outcome-side) as a substitute.",
            "references_resolve": "SKIPPED. This population's local artifact is the "
                                   "raw unified diff only -- the PR title/body text "
                                   "(where '#123'/'fixes #123' references would live) "
                                   "was never synced locally; only "
                                   "dense_standard_v3's enriched text (which embeds "
                                   "title+description) lives on sk3, out of reach under "
                                   "the no-ssh/no-network constraint. Raw git diffs "
                                   "carry no commit-message header in this corpus "
                                   "(verified: plain `diff --git` blocks, no `From:`/"
                                   "`Subject:` preamble), so there is no in-diff text "
                                   "to search either.",
            "compiles_java_ts_jsx": "NOT CHECKABLE (compiles_share excludes these; "
                                   "counted separately as blocked_by_tooling, not "
                                   "scored). Checked explicitly and confirmed absent: "
                                   "javalang (pip, no network) and a tree-sitter Java "
                                   "grammar (tree_sitter core library IS installed, "
                                   "but no compiled Java grammar .so is present anywhere "
                                   "on this machine -- searched ~/.tree-sitter and "
                                   "/usr/local/lib/tree-sitter). javac IS on PATH (via "
                                   "sdkman) but a real javac compile needs a resolvable "
                                   "classpath (the repo's own dependencies), which "
                                   "requires the actual repository checkout on disk; only "
                                   "the diff/patch text is available locally, so javac "
                                   "was not attempted rather than run against a "
                                   "guaranteed-to-fail classpath. For JS: .ts/.tsx/.jsx "
                                   "were tested empirically against `node --check` and "
                                   "confirmed to false-positive on ordinary, valid syntax "
                                   "(TS type annotations: `function add(a: number)` "
                                   "raises SyntaxError; JSX: `<div/>` raises SyntaxError) "
                                   "-- excluded rather than reported with a known-wrong "
                                   "failure mode.",
        },
        "derived_from_existing_bank_NOT_new_information": {
            "ve_builds": {
                "class": "EXEC (derived, not new)",
                "procedure": "promotes the fleet's own recorded build/run outcome "
                             "(the SAME 'verdict' field batch_runs/<repo>/verdicts.jsonl "
                             "that readout_code_v3.py's build_v() uses for the existing "
                             "ve_env_bad / ve_v_* columns) into a single directly-"
                             "interpretable build-success flag: 1 unless verdict is a "
                             "harness/build-failure category (env_broken*, "
                             "baseline_build*, runner_no*, unknown_build*, wall_timeout*, "
                             "no_gradle*, plus missing_diff, patch_apply_failed, "
                             "checkout_parent_failed, no_repo, missing_base_sha, "
                             "no_maven, conflicting_verdicts, post_build_failed, "
                             "provenance_patched_tree_mismatch, transplant), NaN if no "
                             "verdict was recorded at all for that PR.",
                "why_not_new": "this is a relabeling of information ALREADY present in "
                             "the existing 17-column V_exec bank (ve_env_bad and the "
                             "9 harness-status ve_v_* one-hots already encode nearly "
                             "the same partition) -- it is reported as its own column "
                             "(coordinator request) but deliberately EXCLUDED from the "
                             "'new EXEC columns alone' readout arm, since mixing it in "
                             "would just re-inject old-bank information under a new "
                             "name, not test whether the new diff-only checks add "
                             "anything. See notes/2026-09-10__vexec_code.md for the "
                             "cross-check against the existing ve_env_bad on the "
                             "aligned population.",
                "n_applicable": n_ve_builds_applicable,
                "coverage": n_ve_builds_applicable / n,
                "build_success_rate_among_applicable": float(feat["ve_builds"].mean()),
            },
        },
        "tools_used": {
            "ruff": bool(RUFF_BIN),
            "ruff_path": RUFF_BIN,
            "unidiff": vl.HAVE_UNIDIFF,
            "node": vl.NODE_BIN,
            "java_checker_available": vl.JAVA_CHECKER_AVAILABLE,
            "gofmt": vl.GOFMT_BIN,
            "go": vl.GO_BIN,
            "rustfmt": vl.RUSTFMT_BIN,
            "cargo": vl.CARGO_BIN,
            "rustc": vl.RUSTC_BIN,
            "pyflakes_or_flake8_checked": "neither on PATH; ruff (F,E9 rule "
                                          "selection) covers the same pyflakes rule "
                                          "family and was used instead, per the task's "
                                          "'use what exists' rule",
        },
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"wrote {OUT_DIR / 'manifest.json'}")


if __name__ == "__main__":
    main()
