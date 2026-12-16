#!/usr/bin/env python3
"""Step 2-3 (feature extraction), DEEP pass. Runs on sk3, staged so a
multi-hour job is resumable (checkpoints to disk per repo; re-running a stage
skips repos with an existing checkpoint). Stages, run in order via
`--stage`:

  collect   cheap, pure-Python per-PR pass: parses every diff, computes
            Check-1 fields (base_sha_present + a checkout-availability probe),
            extracts Check-2 dependency lines, and writes every reconstructed
            added-content UNIT (Python for bandit/mypy, multi-lang for
            semgrep, Java whole-new-files, Go/Rust) to per-repo JSONL
            checkpoints under outputs/vexec/code_deep/_units/. No network, no
            subprocess tool calls in this stage.
  deps      batch PyPI/npm registry lookups (rate-limited, disk-cached) over
            every UNIQUE (ecosystem, name) seen in `collect`, then folds
            existence/date results back onto each row's dependency list.
  security  batched bandit + semgrep runs over the `collect`-stage unit
            checkpoints.
  typecheck batched mypy run over the same Python units.
  build     Go/Rust via the shallow pass's GoRustBatchResolver (imported, not
            reimplemented) + javac over Java whole-new-file units.
  merge     joins every stage's per-repo outputs into features.parquet +
            manifest.json + funnel.json + the audit CSVs.

Usage: python extract_features_deep.py --stage collect
       python extract_features_deep.py --stage all      # runs every stage in order
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vexec_deep_lib as lib  # noqa: E402
from vexec_deep_lib import shallow  # noqa: E402

import pandas as pd  # noqa: E402

ROOT = Path("/lfs/skampere3/0/alexspan/norm-research")
POP_PATH = ROOT / "outputs/vexec/code_deep/population.parquet"
OUT_DIR = ROOT / "outputs/vexec/code_deep"
UNITS_DIR = OUT_DIR / "_units"
ROWS_DIR = OUT_DIR / "_rows"
SEMGREP_RULES = Path(__file__).resolve().parent / "semgrep_rules.yml"
DEP_CACHE = OUT_DIR / "_dep_registry_cache.json"

for d in (UNITS_DIR / "py_sec", UNITS_DIR / "semgrep", UNITS_DIR / "go_rust",
          UNITS_DIR / "java", ROWS_DIR):
    d.mkdir(parents=True, exist_ok=True)

# On-disk checkout search roots -- see vexec_deep_lib's Check-1 docstring for
# the exhaustive search that established these are empty for this population;
# probed live (not hardcoded-empty) so a future re-sync would be picked up
# automatically without code changes.
CHECKOUT_SEARCH_ROOTS = [
    "/tmp",
    "/lfs/skampere3/0/alexspan/tmp_t3_clones",
]


# ============================================================================ collect
def stage_collect():
    pop = pd.read_parquet(POP_PATH)
    for repo, grp in pop.groupby("repo", sort=True):
        done_marker = ROWS_DIR / f"{repo}.done"
        if done_marker.exists():
            continue
        t0 = time.time()
        rows_out = []
        py_sec_f = open(UNITS_DIR / "py_sec" / f"{repo}.jsonl", "w")
        sem_f = open(UNITS_DIR / "semgrep" / f"{repo}.jsonl", "w")
        gr_f = open(UNITS_DIR / "go_rust" / f"{repo}.jsonl", "w")
        java_f = open(UNITS_DIR / "java" / f"{repo}.jsonl", "w")
        for r in grp.itertuples():
            row_id = r.row_id
            rec = {
                "row_id": row_id, "repo": repo, "pr_number": r.pr_number,
                "judgement": r.judgement, "created_at": r.created_at,
                "size_capped": bool(r.size_capped),
                "base_sha_present": bool(r.base_sha) if r.base_sha else False,
            }
            if r.size_capped or not r.diff_abspath:
                rows_out.append(rec)
                continue
            try:
                text = Path(r.diff_abspath).read_text(encoding="utf-8", errors="replace")
            except Exception:
                rows_out.append(rec)
                continue
            files = shallow.split_files(text)

            # ---- Check 1: checkout-availability probe (see lib docstring)
            checkout_dir = lib.find_local_checkout(r.repo_full or "", CHECKOUT_SEARCH_ROOTS)
            if checkout_dir and r.base_sha:
                rec["patch_applies_clean"] = lib.git_apply_check(
                    checkout_dir, r.diff_abspath, r.base_sha, three_way=False)
                rec["patch_applies_3way"] = lib.git_apply_check(
                    checkout_dir, r.diff_abspath, r.base_sha, three_way=True)
            else:
                rec["patch_applies_clean"] = None
                rec["patch_applies_3way"] = None

            # ---- Check 2: dependency lines (raw; registry lookup in `deps` stage)
            deps = lib.extract_deps(files)
            rec["n_added_deps"] = len(deps)
            rec["deps"] = deps

            # ---- Check 3/4 units
            py_units = lib.collect_python_units_for_security(files)
            for uid, src, whole in py_units:
                py_sec_f.write(json.dumps({"row_id": row_id, "uid": uid, "src": src,
                                           "whole": whole}) + "\n")
            rec["n_py_security_units"] = len(py_units)

            sem_units = lib.collect_semgrep_units(files)
            for uid, ext, src in sem_units:
                sem_f.write(json.dumps({"row_id": row_id, "uid": uid, "ext": ext,
                                        "src": src}) + "\n")
            rec["n_semgrep_units"] = len(sem_units)

            for f in files:
                if f.is_deleted:
                    continue
                path = f.new_path
                ext = ("." + path.rsplit(".", 1)[-1].lower()
                      if "." in path.rsplit("/", 1)[-1] else "")
                if ext in (".go", ".rs"):
                    for src, whole in shallow._blocks_with_whole_flag(f):
                        gr_f.write(json.dumps({"row_id": row_id, "ext": ext, "src": src,
                                              "whole": whole}) + "\n")
            java_units = lib.collect_java_whole_new_units(files)
            for path, src in java_units:
                java_f.write(json.dumps({"row_id": row_id, "path": path, "src": src}) + "\n")
            rec["n_java_whole_new_units"] = len(java_units)

            rows_out.append(rec)
        py_sec_f.close(); sem_f.close(); gr_f.close(); java_f.close()
        with open(ROWS_DIR / f"{repo}.jsonl", "w") as f:
            for rec in rows_out:
                f.write(json.dumps(rec, default=str) + "\n")
        done_marker.write_text("ok")
        print(f"[collect] {repo}: {len(rows_out)} rows in {time.time()-t0:.1f}s", flush=True)


# ============================================================================ deps
def stage_deps():
    client = lib.RegistryClient(str(DEP_CACHE))
    unique_pkgs = set()
    for jf in sorted(ROWS_DIR.glob("*.jsonl")):
        for line in open(jf):
            rec = json.loads(line)
            for d in rec.get("deps", []):
                if d["ecosystem"] in lib.CHECKABLE_ECOSYSTEMS:
                    unique_pkgs.add((d["ecosystem"], d["name"]))
    print(f"[deps] {len(unique_pkgs)} unique checkable (ecosystem, name) pairs")
    n = 0
    for eco, name in sorted(unique_pkgs):
        client.lookup(eco, name)
        n += 1
        if n % 200 == 0:
            print(f"[deps] {n}/{len(unique_pkgs)} looked up", flush=True)
    client.save(force=True)
    print(f"[deps] done, cache -> {DEP_CACHE}")


# ============================================================================ security
def stage_security():
    for jf in sorted((UNITS_DIR / "py_sec").glob("*.jsonl")):
        repo = jf.stem
        out_path = UNITS_DIR / "py_sec" / f"{repo}.result.json"
        if out_path.exists():
            continue
        recs = [json.loads(l) for l in open(jf)]
        if not recs:
            out_path.write_text("{}")
            continue
        import tempfile
        with tempfile.TemporaryDirectory(prefix=f"vexec_bandit_{repo}_") as td:
            paths = []
            path_to_uid = {}
            for i, r in enumerate(recs):
                p = Path(td) / f"u{i}.py"
                p.write_text(r["src"], encoding="utf-8")
                paths.append(str(p))
                path_to_uid[str(p)] = (r["row_id"], r["uid"])
            bandit_res = lib.run_bandit_batch(paths)
        result = {}
        for p, (row_id, uid) in path_to_uid.items():
            b = bandit_res.get(p, {"n_findings": 0, "any_high": False})
            result[uid] = {"row_id": row_id, "bandit_n": b["n_findings"],
                           "bandit_high": b["any_high"]}
        out_path.write_text(json.dumps(result))
        print(f"[security-bandit] {repo}: {len(recs)} units", flush=True)

    for jf in sorted((UNITS_DIR / "semgrep").glob("*.jsonl")):
        repo = jf.stem
        out_path = UNITS_DIR / "semgrep" / f"{repo}.result.json"
        if out_path.exists():
            continue
        recs = [json.loads(l) for l in open(jf)]
        if not recs:
            out_path.write_text("{}")
            continue
        import tempfile
        with tempfile.TemporaryDirectory(prefix=f"vexec_semgrep_{repo}_") as td:
            paths = []
            path_to_uid = {}
            for i, r in enumerate(recs):
                p = Path(td) / f"u{i}{r['ext']}"
                p.write_text(r["src"], encoding="utf-8")
                paths.append(str(p))
                path_to_uid[str(p)] = (r["row_id"], r["uid"])
            sem_res = lib.run_semgrep_batch(str(SEMGREP_RULES), paths)
        result = {}
        for p, (row_id, uid) in path_to_uid.items():
            s = sem_res.get(p, {"n_findings": 0, "any_high": False, "parse_error": False})
            result[uid] = {"row_id": row_id, "semgrep_n": s["n_findings"],
                           "semgrep_high": s["any_high"], "semgrep_parse_error": s["parse_error"]}
        out_path.write_text(json.dumps(result))
        print(f"[security-semgrep] {repo}: {len(recs)} units", flush=True)


# ============================================================================ typecheck
def stage_typecheck():
    for jf in sorted((UNITS_DIR / "py_sec").glob("*.jsonl")):
        repo = jf.stem
        out_path = UNITS_DIR / "py_sec" / f"{repo}.mypy.json"
        if out_path.exists():
            continue
        recs = [json.loads(l) for l in open(jf)]
        applicable = [r for r in recs
                     if (lib.annotation_density(r["src"]) or 0) >= 0.10]
        if not applicable:
            out_path.write_text("{}")
            continue
        import tempfile
        with tempfile.TemporaryDirectory(prefix=f"vexec_mypy_{repo}_") as td:
            paths = []
            path_to_uid = {}
            for i, r in enumerate(applicable):
                p = Path(td) / f"u{i}.py"
                p.write_text(r["src"], encoding="utf-8")
                paths.append(str(p))
                path_to_uid[str(p)] = (r["row_id"], r["uid"])
            mypy_res = lib.run_mypy_batch(paths)
        result = {}
        for p, (row_id, uid) in path_to_uid.items():
            result[uid] = {"row_id": row_id, "mypy_errors": mypy_res.get(p, 0),
                           "typecheck_applicable": True}
        out_path.write_text(json.dumps(result))
        print(f"[typecheck] {repo}: {len(applicable)}/{len(recs)} applicable (>=10% annotated)",
              flush=True)


# ============================================================================ build
def stage_build():
    resolver = lib.GoRustBatchResolver()
    meta_map = {}
    n = 0
    for jf in sorted((UNITS_DIR / "go_rust").glob("*.jsonl")):
        repo = jf.stem
        for line in open(jf):
            r = json.loads(line)
            ext = "go" if r["ext"] == ".go" else "rs"
            resolver.add((repo, r["row_id"]), r["ext"], r["src"], r["whole"])
            n += 1
    print(f"[build-gorust] collected {n} units, resolving in batches...", flush=True)
    results = resolver.resolve()
    agg: dict = {}
    for meta, checkable, ok in results:
        repo, row_id = meta
        d = agg.setdefault(row_id, {"go_rust_n_checkable": 0, "go_rust_n_ok": 0})
        if checkable:
            d["go_rust_n_checkable"] += 1
            if ok:
                d["go_rust_n_ok"] += 1
    (OUT_DIR / "_gorust_build_result.json").write_text(json.dumps(agg))
    print(f"[build-gorust] done: {len(agg)} rows with >=1 checkable go/rust unit")

    java_out = {}
    for jf in sorted((UNITS_DIR / "java").glob("*.jsonl")):
        repo = jf.stem
        out_path = UNITS_DIR / "java" / f"{repo}.result.json"
        if out_path.exists():
            java_out.update(json.loads(out_path.read_text()))
            continue
        recs = [json.loads(l) for l in open(jf)]
        if not recs:
            out_path.write_text("{}")
            continue
        units = [(f"{r['row_id']}::{i}", r["path"], r["src"]) for i, r in enumerate(recs)]
        javac_res = lib.run_javac_batch(units)
        result = {}
        for i, r in enumerate(recs):
            key = f"{r['row_id']}::{i}"
            result[key] = {"row_id": r["row_id"], "javac_ok": javac_res.get(key)}
        out_path.write_text(json.dumps(result))
        java_out.update(result)
        print(f"[build-java] {repo}: {len(recs)} whole-new-file units", flush=True)
    (OUT_DIR / "_java_build_result.json").write_text(json.dumps(java_out))


# ============================================================================ merge
def stage_merge():
    import numpy as np

    dep_client = lib.RegistryClient(str(DEP_CACHE))

    def dep_share(deps, created_at):
        checkable = [d for d in deps if d["ecosystem"] in lib.CHECKABLE_ECOSYSTEMS]
        if not checkable:
            return len(deps), 0, None, None, []
        n_exist = 0
        n_dateable = 0
        n_date_ok = 0
        misses = []
        for d in checkable:
            info = dep_client.lookup(d["ecosystem"], d["name"])
            exists = info.get("exists")
            if exists is True:
                n_exist += 1
            elif exists is False:
                misses.append(d)
            if exists and d.get("version") and created_at:
                rd = info.get("release_dates", {}).get(d["version"])
                if rd:
                    n_dateable += 1
                    if rd <= created_at:
                        n_date_ok += 1
        share_exist = n_exist / len(checkable)
        share_date = (n_date_ok / n_dateable) if n_dateable else None
        return len(deps), len(checkable), share_exist, share_date, misses

    gorust = json.loads((OUT_DIR / "_gorust_build_result.json").read_text()) \
        if (OUT_DIR / "_gorust_build_result.json").exists() else {}
    java_res = json.loads((OUT_DIR / "_java_build_result.json").read_text()) \
        if (OUT_DIR / "_java_build_result.json").exists() else {}

    # per-row java aggregate
    java_agg: dict = {}
    for key, v in java_res.items():
        row_id = v["row_id"]
        d = java_agg.setdefault(row_id, {"n": 0, "ok": 0})
        d["n"] += 1
        if v.get("javac_ok"):
            d["ok"] += 1

    # per-row bandit/semgrep/mypy aggregates, streamed from result files
    def load_unit_results(subdir, suffix):
        agg: dict = {}
        for rf in sorted((UNITS_DIR / subdir).glob(f"*{suffix}")):
            data = json.loads(rf.read_text())
            for uid, v in data.items():
                agg.setdefault(v["row_id"], []).append(v)
        return agg

    bandit_agg = load_unit_results("py_sec", ".result.json")
    semgrep_agg = load_unit_results("semgrep", ".result.json")
    mypy_agg = load_unit_results("py_sec", ".mypy.json")

    all_rows = []
    high_sev_audit = []
    dep_miss_audit = []
    apply_fail_audit = []

    for jf in sorted(ROWS_DIR.glob("*.jsonl")):
        for line in open(jf):
            r = json.loads(line)
            row_id = r["row_id"]
            deps = r.get("deps", [])
            n_deps, n_checkable, share_exist, share_date, misses = dep_share(
                deps, r.get("created_at"))
            for m in misses:
                dep_miss_audit.append({"row_id": row_id, **m})

            bandit_n = sum(v["bandit_n"] for v in bandit_agg.get(row_id, []))
            bandit_high = any(v["bandit_high"] for v in bandit_agg.get(row_id, []))
            semgrep_n = sum(v["semgrep_n"] for v in semgrep_agg.get(row_id, []))
            semgrep_high = any(v["semgrep_high"] for v in semgrep_agg.get(row_id, []))
            n_sec_findings = bandit_n + semgrep_n
            any_high = bool(bandit_high or semgrep_high)
            n_sec_units = r.get("n_py_security_units", 0) + r.get("n_semgrep_units", 0)
            if any_high:
                high_sev_audit.append({"row_id": row_id, "bandit_n": bandit_n,
                                       "bandit_high": bandit_high, "semgrep_n": semgrep_n,
                                       "semgrep_high": semgrep_high})

            mypy_list = mypy_agg.get(row_id, [])
            n_type_errors = sum(v["mypy_errors"] for v in mypy_list) if mypy_list else None

            gr = gorust.get(row_id, {})
            gr_share = (gr["go_rust_n_ok"] / gr["go_rust_n_checkable"]
                       if gr.get("go_rust_n_checkable") else None)
            ja = java_agg.get(row_id)
            java_share = (ja["ok"] / ja["n"]) if ja and ja["n"] else None

            if r.get("patch_applies_clean") is False:
                apply_fail_audit.append({"row_id": row_id})

            all_rows.append({
                "row_id": row_id, "repo": r["repo"], "pr_number": r["pr_number"],
                "judgement": r["judgement"], "size_capped": r["size_capped"],
                "base_sha_present": r["base_sha_present"],
                "patch_applies_clean": r.get("patch_applies_clean"),
                "patch_applies_3way": r.get("patch_applies_3way"),
                "n_added_deps": n_deps,
                "n_added_deps_checkable": n_checkable,
                "share_deps_exist": share_exist,
                "share_dep_versions_existed_at_pr_date": share_date,
                "n_new_security_findings": n_sec_findings if n_sec_units else None,
                "any_new_high_severity": any_high if n_sec_units else None,
                "n_bandit_findings": bandit_n if n_sec_units else None,
                "n_semgrep_findings": semgrep_n if n_sec_units else None,
                "n_new_type_errors": n_type_errors,
                "typecheck_applicable": bool(mypy_list) if mypy_list else (
                    False if r.get("n_py_security_units", 0) else None),
                "build_lite_go_rust_share": gr_share,
                "build_lite_java_share": java_share,
                "build_lite_rust_share": None,  # rustfmt absent on sk3; see manifest
            })

    feat = pd.DataFrame(all_rows)
    feat.to_parquet(OUT_DIR / "features.parquet")
    pd.DataFrame(high_sev_audit).to_csv(OUT_DIR / "audit_high_severity_findings.csv", index=False)
    pd.DataFrame(dep_miss_audit).to_csv(OUT_DIR / "audit_dependency_misses.csv", index=False)
    pd.DataFrame(apply_fail_audit).to_csv(OUT_DIR / "audit_patch_apply_failures.csv", index=False)
    print(f"[merge] wrote features.parquet: n={len(feat)}")

    # -------------------------------------------------------------- funnel
    n = len(feat)
    funnel = {
        "n_population": n,
        "check1_patch_applies_to_base": {
            "base_sha_present": {"n": int(feat["base_sha_present"].sum()),
                                 "coverage": float(feat["base_sha_present"].mean())},
            "on_disk_checkout_available": {
                "n": int(feat["patch_applies_clean"].notna().sum()),
                "coverage": float(feat["patch_applies_clean"].notna().mean())},
        },
        "check2_dependency_exists": {
            "n_rows_with_added_deps": int((feat["n_added_deps"] > 0).sum()),
            "coverage_any_dep": float((feat["n_added_deps"] > 0).mean()),
            "n_rows_with_checkable_dep": int((feat["n_added_deps_checkable"] > 0).sum()),
            "coverage_checkable_dep": float((feat["n_added_deps_checkable"] > 0).mean()),
        },
        "check3_security_findings": {
            "n_applicable": int(feat["n_new_security_findings"].notna().sum()),
            "coverage": float(feat["n_new_security_findings"].notna().mean()),
        },
        "check4_type_check": {
            "n_applicable": int((feat["typecheck_applicable"] == True).sum()),  # noqa: E712
            "coverage": float((feat["typecheck_applicable"] == True).mean()),  # noqa: E712
        },
        "check5_build_lite": {
            "go_rust": {"n_applicable": int(feat["build_lite_go_rust_share"].notna().sum()),
                       "coverage": float(feat["build_lite_go_rust_share"].notna().mean())},
            "java": {"n_applicable": int(feat["build_lite_java_share"].notna().sum()),
                    "coverage": float(feat["build_lite_java_share"].notna().mean())},
            "rust": {"n_applicable": 0, "coverage": 0.0,
                    "reason": "rustfmt not installed on sk3; build_lite's own "
                              "instruction forbids installing toolchains"},
        },
    }
    (OUT_DIR / "funnel.json").write_text(json.dumps(funnel, indent=1))
    print(f"[merge] wrote funnel.json")
    print(json.dumps(funnel, indent=1))

    # -------------------------------------------------------------- manifest
    manifest = {
        "built_by": "methods/vexec/code_deep/extract_features_deep.py",
        "population": {
            "n": int(n), "n_repos": int(feat["repo"].nunique()),
            "source": "ALL sk3 pr_test_execution/batch_runs/<repo>/{manifest.jsonl,diffs/} "
                      "(1,182 repos with a resolvable judgement label; the shallow pass's "
                      "5,919-row/24-repo population was locally-diff-limited, not the true "
                      "corpus size)",
            "id_column": "row_id (repo/pr_number)", "group_column": "repo",
            "label_column": "judgement (1=merged/accepted, 0=closed-unmerged), read ONLY "
                            "from manifest.jsonl -- never used as a feature input",
        },
        "no_outcome_leakage_statement": (
            "Every feature is computed from the PR's own diff/patch text and manifest "
            "submission-time fields (base_sha, created_at). No feature reads merge status, "
            "verdict/rc, review comments, merge_commit_sha, merged_at/closed_at, or any "
            "label field."),
        "columns": {
            "base_sha_present": {
                "class": "SURFACE (coverage stat, per task spec)",
                "check": 1, "procedure": "manifest.jsonl's own base_sha field is non-null.",
                "coverage": float(feat["base_sha_present"].mean()),
            },
            "patch_applies_clean": {
                "class": "EXEC", "check": 1,
                "procedure": "git apply --check against the PR's base_sha in a real, "
                    "already-on-disk repository checkout (never freshly cloned -- see "
                    "INFRASTRUCTURE FINDING below).",
                "coverage": float(feat["patch_applies_clean"].notna().mean()),
                "infrastructure_finding": (
                    "0% coverage in this run. Exhaustively searched sk3 for a persistent "
                    "checkout matching ANY of this population's 1,182 repos: /tmp/*.git "
                    "(62 dirs, all a different unrelated campaign, 0 name overlap by exact "
                    "owner/repo match), /lfs/.../tmp_t3_clones (15 dirs, same), every OTHER "
                    "lfs user's own .git dirs (81 found, none ours to use, 0 name overlap "
                    "anyway), and `docker images` (1 unrelated image; the docker fleet's own "
                    "images -- verified to do a real full `git clone` at build time, e.g. "
                    "click's trial.Dockerfile -- are rebuilt-and-discarded per batch run, not "
                    "retained). The task's own network-scope rule ('no git clones from "
                    "GitHub beyond what already exists on disk') forbids closing this gap by "
                    "cloning. git_apply_check()/find_local_checkout() in vexec_deep_lib.py "
                    "are implemented and unit-tested against a synthetic scratch repo "
                    "(notes/2026-09-11__vexec_code_deep.md documents the smoke test: correct "
                    "pass on a real matching patch, correct fail with 'patch does not apply' "
                    "on a diverged base) -- ready to run the moment a real checkout exists, "
                    "not silently faked."),
            },
            "patch_applies_3way": {
                "class": "EXEC", "check": 1,
                "procedure": "same as patch_applies_clean with git apply --check --3way.",
                "coverage": float(feat["patch_applies_3way"].notna().mean()),
                "infrastructure_finding": "same as patch_applies_clean -- see above.",
            },
            "n_added_deps": {
                "class": "SURFACE", "check": 2,
                "procedure": "count of added lines in requirements*.txt / pyproject.toml / "
                    "setup.py / package.json / go.mod / pom.xml / build.gradle that name a "
                    "package(+version), across ALL 7 ecosystems (regex over added lines "
                    "only; validated against real examples pulled from this corpus -- see "
                    "notes).",
                "coverage": float((feat["n_added_deps"] >= 0).mean()),
            },
            "n_added_deps_checkable": {
                "class": "SURFACE", "check": 2,
                "procedure": "subset of n_added_deps in the pypi/npm ecosystems only (the "
                    "only two registries in the task's network-scope allowlist). go.mod/"
                    "pom.xml/build.gradle entries are counted in n_added_deps but their "
                    "registries -- proxy.golang.org, Maven Central -- are NOT reachable "
                    "under the allowlist, so they never contribute to share_deps_exist.",
                "coverage": float((feat["n_added_deps_checkable"] >= 0).mean()),
            },
            "share_deps_exist": {
                "class": "EXEC, external", "check": 2,
                "procedure": "for each added pypi/npm dependency line, does a package with "
                    "that (normalized) name exist on the registry (PyPI JSON API / npm "
                    "registry JSON API, disk-cached, rate-limited <=2 req/s). NaN when a PR "
                    "adds zero checkable (pypi/npm) dependency lines.",
                "coverage": float(feat["share_deps_exist"].notna().mean()),
            },
            "share_dep_versions_existed_at_pr_date": {
                "class": "EXEC, external", "check": 2,
                "procedure": "for each added dependency line with an EXACT pinned version "
                    "(==X for pip, a bare numeric version for npm -- range specifiers like "
                    ">=/^/~ are not scored here, kept as NaN-contributing rather than guessed) "
                    "AND an existing package, does that version's registry release date "
                    "(min upload_time across its files / npm `time[version]`) fall on or "
                    "before the PR's created_at. NaN when no exact-versioned pinned dep or "
                    "date unavailable, per the task's own NaN-allowance.",
                "coverage": float(feat["share_dep_versions_existed_at_pr_date"].notna().mean()),
            },
            "n_new_security_findings": {
                "class": "EXEC", "check": 3,
                "procedure": "bandit (Python) + a hand-authored local semgrep ruleset "
                    "(methods/vexec/code_deep/semgrep_rules.yml -- semgrep's own registry "
                    "rulesets require network beyond pypi.org/npm, so this substitutes a "
                    "small disclosed offline ruleset, NOT semgrep's full default coverage) "
                    "run on reconstructed ADDED-content units: whole newly-added files (true "
                    "full post-image) + maximal contiguous added-line blocks in modified "
                    "files, gated by the shallow pass's own Python-parse-checkability filter "
                    "for the bandit/Python path. Every finding in a scanned unit is "
                    "'introduced by added lines' by construction (the unit contains nothing "
                    "else), so no separate pre/post diff-of-findings is needed. Sum of "
                    "bandit_n + semgrep_n.",
                "coverage": float(feat["n_new_security_findings"].notna().mean()),
            },
            "any_new_high_severity": {
                "class": "EXEC", "check": 3,
                "procedure": "bandit HIGH severity OR semgrep ERROR severity, among the same "
                    "units as n_new_security_findings.",
                "coverage": float(feat["any_new_high_severity"].notna().mean()),
            },
            "n_new_type_errors": {
                "class": "EXEC", "check": 4,
                "procedure": "mypy --ignore-missing-imports over the same reconstructed "
                    "Python units, gated by a per-unit annotation-density applicability "
                    "filter (share of `def` lines with a `->` return annotation >= 10%) -- "
                    "our substitute for the task's repo-level 'has a mypy config' gate, "
                    "which needs a checkout we don't have (see Check 1's finding). "
                    "--ignore-missing-imports keeps unresolvable cross-module imports (every "
                    "reconstructed unit is a standalone module by construction) from "
                    "dominating the count the way the shallow pass's fragment-level ruff "
                    "F821 noise did; still expect noise from lost repo-wide context -- "
                    "read as an approximate signal, not a precise defect count.",
                "coverage": float(feat["n_new_type_errors"].notna().mean()),
            },
            "typecheck_applicable": {
                "class": "SURFACE (applicability gate)", "check": 4,
                "procedure": ">=10% of `def`s in the touched Python content carry a return "
                    "annotation (see n_new_type_errors).",
                "coverage": float((feat["typecheck_applicable"] == True).mean()),  # noqa: E712
            },
            "build_lite_go_rust_share": {
                "class": "EXEC", "check": 5,
                "procedure": "reuses the shallow pass's own GoRustBatchResolver "
                    "(methods/vexec/code/vexec_lib.py, imported not reimplemented) -- gofmt "
                    "-e on reconstructed added Go units (rustfmt not installed on sk3, see "
                    "build_lite_rust_share). Same infra ceiling as Check 1: 'with the "
                    "checkout present' in the task's own wording is never true here, so this "
                    "is the reconstructed-content fallback, not a real `go build`/`go vet` "
                    "(those need a resolvable module -- checked, none present, see the "
                    "shallow pass's module_root_check).",
                "coverage": float(feat["build_lite_go_rust_share"].notna().mean()),
            },
            "build_lite_java_share": {
                "class": "EXEC (heavily caveated)", "check": 5,
                "procedure": "javac -d <scratch> on WHOLE NEWLY-ADDED .java files only (best "
                    "self-containment chance), one isolated scratch dir per unit (prevents "
                    "cross-unit class-name collisions), no toolchain installed beyond javac "
                    "1.8.0 already on sk3's PATH (per the task's 'do not install toolchains' "
                    "rule for this check). CAVEAT, prominent: javac performs full semantic "
                    "resolution, not pure syntax parsing -- a self-contained new file that "
                    "references ANY sibling class in the same repo will fail with "
                    "'cannot find symbol' regardless of its own correctness, since no "
                    "classpath is resolvable without a real checkout. Failures here are "
                    "expected to be dominated by missing-classpath noise, not real defects; "
                    "reported for transparency, not as a clean defect signal.",
                "coverage": float(feat["build_lite_java_share"].notna().mean()),
            },
            "build_lite_rust_share": {
                "class": "EXEC", "check": 5,
                "procedure": "rustfmt --check --edition 2021 (same reconstructed-unit "
                    "approach as Go).",
                "coverage": 0.0,
                "infrastructure_finding": "rustfmt is NOT installed on sk3 (checked: `which "
                    "rustfmt` empty; go/gofmt/javac ARE present). build_lite's own "
                    "instruction says 'do not install toolchains', so this was not installed "
                    "-- reported as a clean 0% rather than silently worked around.",
            },
        },
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
    print(f"[merge] wrote manifest.json")


STAGES = {
    "collect": stage_collect, "deps": stage_deps, "security": stage_security,
    "typecheck": stage_typecheck, "build": stage_build, "merge": stage_merge,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=list(STAGES) + ["all"])
    args = ap.parse_args()
    order = ["collect", "deps", "security", "typecheck", "build", "merge"]
    stages = order if args.stage == "all" else [args.stage]
    for s in stages:
        print(f"===== stage: {s} =====", flush=True)
        STAGES[s]()


if __name__ == "__main__":
    main()
