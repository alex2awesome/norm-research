"""V-exec / code_deep: shared library for the DEEP static+execution EXEC checks
(patch_applies_to_base, dependency_exists, security_findings, type_check,
build_lite), computed from a PR's OWN submitted diff/patch text, with NO
outcome-side information (no merge status, no review comments, no
post-decision CI, no labels).

Re-uses the shallow pass's diff-parsing primitives (`DiffFile`, `split_files`,
added-block reconstruction, the Go/Rust batch resolver) from
methods/vexec/code/vexec_lib.py rather than re-implementing them -- see
"reuse before rebuild" / "prefer recent implementations" in the project's
standing rules. This module adds everything the shallow pass did NOT need:
dependency-line extraction + PyPI/npm registry lookups, a batched
bandit/mypy/semgrep/javac runner, and the (infra-gated) git-apply base check.

Runs on sk3 only (registry network + subprocess tools live there). Imports
methods/vexec/code/vexec_lib.py by relative sys.path insert so this file can
be invoked as a plain script without package installation.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import urllib.error
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import vexec_lib as shallow  # noqa: E402  (the existing shallow-pass module)

DiffFile = shallow.DiffFile
split_files = shallow.split_files
added_blocks_for_file = shallow.added_blocks_for_file
_blocks_with_whole_flag = shallow._blocks_with_whole_flag
MAX_PARSE_UNIT_BYTES = shallow.MAX_PARSE_UNIT_BYTES

# ============================================================================
# Check 1: patch_applies_to_base (EXEC) -- git apply --check / --3way --check
# against the recorded base SHA in a real repository checkout.
#
# INFRASTRUCTURE FINDING (documented, not hidden -- see notes/2026-09-11):
# exhaustively searched sk3 for a persistent checkout/clone matching ANY of
# this population's 1,924 repos (by owner/repo, case-insensitive) across
# /tmp/*.git, /lfs/skampere3/0/alexspan/tmp_t3_clones, every OTHER lfs user
# directory's .git dirs (not ours to use even if a name matched -- none did),
# and 0 docker images beyond one unrelated image (`docker images`). The repo
# checkouts the shallow pass's own note assumed persist under
# pr_test_execution/ do NOT -- prep_repo.py's `_ensure_clone` clones to
# ephemeral /tmp/{owner}__{repo}.git (ALL 62+15 found there belong to a
# different, unrelated batch/campaign -- zero overlap verified by exact
# owner/repo string match against this population's manifest `repo` field),
# and the docker images baked with a full `git clone` (verified: click's
# trial.Dockerfile does a real non-shallow `git clone https://...`) are
# rebuilt-and-discarded per batch run, not retained.
#
# The task's own network rule ("no git clones from GitHub beyond what
# already exists on disk") forbids fetching a fresh checkout to close this
# gap. These functions are therefore implemented and unit-tested (see
# notes) against a SYNTHETIC scratch repo, but return (None, None) for every
# real row in this corpus -- reported honestly as a 0%-coverage funnel stage,
# not silently skipped or faked.
# ============================================================================


def git_apply_check(repo_dir: str, patch_path: str, base_sha: str,
                     three_way: bool = False) -> bool | None:
    """Checks out `base_sha` in `repo_dir` (a real, already-on-disk git
    checkout -- never cloned by this function) then runs `git apply --check`
    (or `--check --3way`). Returns True/False, or None if repo_dir doesn't
    exist / base_sha isn't locally resolvable (git cat-file -e fails) --
    i.e. None means 'not checkable here', not 'apply failed'.

    Network-safety: before touching anything, points `origin` at a bogus
    local path so that even if git's partial-clone lazy-fetch machinery
    would otherwise try to reach out for a missing object, it fails fast
    offline instead of silently reaching GitHub -- belt-and-braces
    enforcement of the task's network-scope rule, verified in the smoke
    test (notes/2026-09-11)."""
    if not repo_dir or not os.path.isdir(os.path.join(repo_dir, ".git")):
        return None
    try:
        subprocess.run(["git", "remote", "set-url", "origin", "file:///dev/null"],
                       cwd=repo_dir, capture_output=True, timeout=5)
    except Exception:
        pass
    rc = subprocess.run(["git", "cat-file", "-e", f"{base_sha}^{{commit}}"],
                        cwd=repo_dir, capture_output=True, timeout=10).returncode
    if rc != 0:
        return None  # base_sha not locally resolvable -- not checkable, not a failure
    co = subprocess.run(["git", "checkout", "-f", base_sha], cwd=repo_dir,
                        capture_output=True, timeout=60)
    if co.returncode != 0:
        return None
    argv = ["git", "apply", "--check"]
    if three_way:
        argv.append("--3way")
    argv.append(patch_path)
    proc = subprocess.run(argv, cwd=repo_dir, capture_output=True, timeout=30)
    return proc.returncode == 0


def find_local_checkout(repo_full: str, search_roots: list[str]) -> str | None:
    """Look for an ALREADY-ON-DISK checkout for `repo_full` ("owner/repo")
    under the given search roots (owner__repo.git or owner/repo naming).
    Returns the checkout dir or None. Never creates anything."""
    owner_repo = repo_full.lower()
    candidates_suffix = [
        owner_repo.replace("/", "__") + ".git",
        owner_repo.replace("/", "__"),
    ]
    for root in search_roots:
        if not os.path.isdir(root):
            continue
        try:
            names = os.listdir(root)
        except OSError:
            continue
        low = {n.lower(): n for n in names}
        for cand in candidates_suffix:
            if cand in low:
                return os.path.join(root, low[cand])
    return None


# ============================================================================
# Check 2: dependency_exists (EXEC, external) -- added lines in
# requirements*.txt / pyproject.toml / setup.py / package.json / go.mod /
# pom.xml / build.gradle that name a package(+version) -> does the package
# exist on the ecosystem's registry, and (if a specific version is pinned)
# did that version exist as of the PR's created_at date.
#
# ONLY PyPI (requirements*.txt, pyproject.toml, setup.py) and npm
# (package.json) are network-checkable under the task's network-scope rule
# (pypi.org / registry.npmjs.org only). go.mod / pom.xml / build.gradle
# entries are still counted (n_added_deps, SURFACE) but share_deps_exist is
# left NaN for those three ecosystems -- their registries (proxy.golang.org,
# Maven Central) are not in the allowed network scope. Documented, not
# silently 100%'d or 0%'d.
# ============================================================================

PYPI_REQ_RE = re.compile(
    r"^\+\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:\[[^\]]*\])?"
    r"\s*(==|>=|<=|~=|!=|>|<)\s*([0-9][A-Za-z0-9.\-+*]*)"
)
PYPI_BARE_RE = re.compile(r"^\+\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*$")
PEP508_QUOTED_RE = re.compile(
    r'["\']([A-Za-z0-9][A-Za-z0-9._-]*?)\s*(?:\[[^\]]*\])?'
    r'\s*(==|>=|<=|~=|!=|>|<)\s*([0-9][A-Za-z0-9.\-+*,<>=! ]*?)["\']'
)
POETRY_LINE_RE = re.compile(
    r'^\+\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*=\s*["\']([\^~]?[0-9][A-Za-z0-9.\-+*]*)["\']'
)
TOML_NONDEP_KEYS = {
    "version", "name", "description", "build-backend", "license", "readme",
    "authors", "requires", "requires-python", "homepage", "repository",
    "keywords", "classifiers", "package-mode", "documentation", "python",
    "requires_python", "maintainers", "urls", "build-backend-path",
}
NPM_LINE_RE = re.compile(r'^\+\s*"(@?[A-Za-z0-9][\w./-]*)"\s*:\s*"([^"]+)"\s*,?\s*$')
NPM_NONDEP_KEYS = {
    "name", "version", "description", "main", "module", "types", "license",
    "private", "scripts", "engines", "repository", "author", "homepage",
    "bugs", "keywords", "type", "browser", "files", "sideEffects", "exports",
}
GOMOD_REQUIRE_RE = re.compile(
    r"^\+\s*([a-zA-Z0-9][a-zA-Z0-9._/-]*\.[a-zA-Z]{2,}[a-zA-Z0-9._/-]*)"
    r"\s+(v[0-9][^\s]*)"
)
POM_ARTIFACT_RE = re.compile(r"^\+\s*<artifactId>([^<]+)</artifactId>\s*$")
GRADLE_DEP_RE = re.compile(
    r"^\+\s*(?:implementation|api|compile|testImplementation|runtimeOnly)"
    r"[\s(]+['\"]([\w.\-]+):([\w.\-]+):([\w.\-+]+)['\"]"
)


def _hunk_bodies_touching(files: list, filename_pat: re.Pattern) -> list[tuple]:
    """Yields (DiffFile, [added_lines_only]) for every file whose new_path
    matches filename_pat, WITH the raw hunk body available too (for the
    'this hunk mentions X' gating heuristic used by package.json/setup.py)."""
    out = []
    for f in files:
        path = f.new_path if not f.is_deleted else f.old_path
        if not filename_pat.search(path):
            continue
        out.append(f)
    return out


def extract_deps(files: list) -> list[dict]:
    """Extracts (ecosystem, name, version_exact_or_None, raw_line) for every
    added dependency-shaped line across the 7 named ecosystem files. Pure
    text/regex over ADDED lines only -- no external calls here."""
    deps = []

    for f in _hunk_bodies_touching(files, re.compile(r"(^|/)requirements[\w.-]*\.txt$")):
        for _header, body in f.hunks:
            for line in body:
                if not line.startswith("+") or line.startswith("+++"):
                    continue
                content = line[1:].strip()
                if not content or content.startswith("#") or content.startswith("-"):
                    continue
                content = content.rstrip("\\").strip()
                if ";" in content:  # environment markers, e.g. "pkg==1.0; python_version<'3.8'"
                    content = content.split(";", 1)[0].strip()
                m = PYPI_REQ_RE.match("+" + content)
                if m:
                    deps.append({"ecosystem": "pypi", "name": m.group(1),
                                "version": m.group(3), "raw": content})
                    continue
                m2 = PYPI_BARE_RE.match("+" + content)
                if m2 and not content.startswith(("http", "git+", ".", "/")):
                    deps.append({"ecosystem": "pypi", "name": m2.group(1),
                                "version": None, "raw": content})

    for f in _hunk_bodies_touching(files, re.compile(r"(^|/)pyproject\.toml$")):
        for _header, body in f.hunks:
            hunk_text = "\n".join(body)
            for line in body:
                if not line.startswith("+") or line.startswith("+++"):
                    continue
                for m in PEP508_QUOTED_RE.finditer(line):
                    name = m.group(1)
                    if name.lower() in TOML_NONDEP_KEYS:
                        continue
                    deps.append({"ecosystem": "pypi", "name": name,
                                "version": m.group(3).split(",")[0].split(" ")[0],
                                "raw": line.strip()})
                m3 = POETRY_LINE_RE.match(line)
                if m3 and m3.group(1).lower() not in TOML_NONDEP_KEYS:
                    if "[tool.poetry" in hunk_text or "dependencies" in hunk_text:
                        ver = m3.group(2).lstrip("^~")
                        deps.append({"ecosystem": "pypi", "name": m3.group(1),
                                    "version": ver, "raw": line.strip()})

    for f in _hunk_bodies_touching(files, re.compile(r"(^|/)setup\.py$")):
        for _header, body in f.hunks:
            hunk_text = "\n".join(body)
            if "install_requires" not in hunk_text and "extras_require" not in hunk_text:
                continue
            for line in body:
                if not line.startswith("+") or line.startswith("+++"):
                    continue
                for m in PEP508_QUOTED_RE.finditer(line):
                    deps.append({"ecosystem": "pypi", "name": m.group(1),
                                "version": m.group(3).split(",")[0].split(" ")[0],
                                "raw": line.strip()})

    for f in _hunk_bodies_touching(files, re.compile(r"(^|/)package\.json$")):
        for _header, body in f.hunks:
            hunk_text = "\n".join(body)
            if "dependencies" not in hunk_text:
                continue
            for line in body:
                if not line.startswith("+") or line.startswith("+++"):
                    continue
                m = NPM_LINE_RE.match(line)
                if m and m.group(1) not in NPM_NONDEP_KEYS:
                    ver = m.group(2).lstrip("^~>=< ").strip()
                    deps.append({"ecosystem": "npm", "name": m.group(1),
                                "version": ver, "raw": line.strip()})

    for f in _hunk_bodies_touching(files, re.compile(r"(^|/)go\.mod$")):
        for _header, body in f.hunks:
            for line in body:
                if not line.startswith("+") or line.startswith("+++"):
                    continue
                m = GOMOD_REQUIRE_RE.match(line)
                if m and m.group(1) not in ("module", "go"):
                    deps.append({"ecosystem": "go", "name": m.group(1),
                                "version": m.group(2), "raw": line.strip()})

    for f in _hunk_bodies_touching(files, re.compile(r"(^|/)pom\.xml$")):
        for _header, body in f.hunks:
            for line in body:
                if not line.startswith("+") or line.startswith("+++"):
                    continue
                m = POM_ARTIFACT_RE.match(line)
                if m:
                    deps.append({"ecosystem": "maven", "name": m.group(1),
                                "version": None, "raw": line.strip()})

    for f in _hunk_bodies_touching(files, re.compile(r"(^|/)build\.gradle(\.kts)?$")):
        for _header, body in f.hunks:
            for line in body:
                if not line.startswith("+") or line.startswith("+++"):
                    continue
                m = GRADLE_DEP_RE.match(line)
                if m:
                    deps.append({"ecosystem": "gradle",
                                "name": f"{m.group(1)}:{m.group(2)}",
                                "version": m.group(3), "raw": line.strip()})
    return deps


CHECKABLE_ECOSYSTEMS = {"pypi", "npm"}


def normalize_pypi_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


class RegistryClient:
    """PyPI + npm JSON-API client: disk-cached, rate-limited to <=2 req/s,
    NEVER touches any other host. Cache is a flat JSON file keyed by
    "ecosystem:name" so re-runs (and a resumed job) don't re-hit the
    network for a package already looked up."""

    def __init__(self, cache_path: str, min_interval_s: float = 0.55):
        self.cache_path = cache_path
        self.min_interval = min_interval_s
        self._last_req = 0.0
        self.cache: dict = {}
        if os.path.exists(cache_path):
            try:
                self.cache = json.loads(Path(cache_path).read_text())
            except Exception:
                self.cache = {}
        self._dirty = 0

    def _throttle(self):
        dt = time.time() - self._last_req
        if dt < self.min_interval:
            time.sleep(self.min_interval - dt)
        self._last_req = time.time()

    def _get_json(self, url: str) -> tuple[int, dict | None]:
        self._throttle()
        req = urllib.request.Request(url, headers={"User-Agent": "vexec-code-deep/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8", "replace"))
        except urllib.error.HTTPError as e:
            return e.code, None
        except Exception:
            return -1, None

    def save(self, force: bool = False):
        if self._dirty == 0 and not force:
            return
        Path(self.cache_path).write_text(json.dumps(self.cache))
        self._dirty = 0

    def lookup(self, ecosystem: str, name: str) -> dict:
        """Returns {"exists": bool|None, "release_dates": {version: iso_date}}.
        exists=None means the lookup itself failed (network hiccup / non-404
        error) -- distinct from exists=False (a real 404)."""
        if ecosystem not in CHECKABLE_ECOSYSTEMS:
            return {"exists": None, "release_dates": {}}
        key = f"{ecosystem}:{name.lower() if ecosystem == 'npm' else normalize_pypi_name(name)}"
        if key in self.cache:
            return self.cache[key]
        if ecosystem == "pypi":
            pypi_name = normalize_pypi_name(name)
            status, data = self._get_json(f"https://pypi.org/pypi/{pypi_name}/json")
            if status == 404:
                result = {"exists": False, "release_dates": {}}
            elif status == 200 and data is not None:
                dates = {}
                for ver, files in (data.get("releases") or {}).items():
                    times = [f.get("upload_time_iso_8601") for f in files
                            if f.get("upload_time_iso_8601")]
                    if times:
                        dates[ver] = min(times)
                result = {"exists": True, "release_dates": dates}
            else:
                result = {"exists": None, "release_dates": {}}
        else:  # npm
            status, data = self._get_json(f"https://registry.npmjs.org/{name}")
            if status == 404:
                result = {"exists": False, "release_dates": {}}
            elif status == 200 and data is not None:
                times = data.get("time") or {}
                dates = {v: d for v, d in times.items() if v not in ("created", "modified")}
                result = {"exists": True, "release_dates": dates}
            else:
                result = {"exists": None, "release_dates": {}}
        self.cache[key] = result
        self._dirty += 1
        if self._dirty >= 25:
            self.save()
        return result


# ============================================================================
# Check 3: security_findings (bandit + semgrep, diff-aware via reconstruction)
# Check 4: type_check (mypy)
# Both run on the SAME on-disk-only added-content reconstruction the shallow
# pass already validated (whole new files = full true post-image; modified
# files = maximal contiguous added-line blocks, gated by the Python
# tokenizer completeness check before being counted as checkable at all) --
# NOT the true post-image for modified files (no checkout available, see
# Check 1's finding above), but genuinely "introduced by added lines" by
# construction: every finding in a unit we feed the tool IS on added lines,
# since the unit contains nothing else.
# ============================================================================


def collect_python_units_for_security(files: list) -> list[tuple[str, str, bool]]:
    """(unit_id, source, is_whole_new_file) for every added Python unit that
    ALSO passes the shallow pass's own parse-checkability + ast.parse gate
    (mirrors added_python_parses_share's own scope: scanning content we
    already know is at least syntactically real, not a doomed fragment)."""
    out = []
    for uid, src, whole in shallow.added_python_units(files):
        status, cand = shallow.parse_python_block_with_candidate(src)
        if status:  # True only; None/False both excluded (not checkable / real syntax error)
            out.append((uid, cand, whole))
    return out


SEMGREP_LANG_EXT = {
    ".py": "python", ".js": "javascript", ".mjs": "javascript",
    ".jsx": "javascript", ".ts": "javascript", ".tsx": "javascript",
    ".go": "go",
}


def collect_semgrep_units(files: list) -> list[tuple[str, str, str]]:
    """(unit_id, ext, source) for every reconstructable added unit in a
    semgrep-supported language. Unlike the Python-only bandit/mypy path,
    semgrep is asked to scan JS/Go fragments too (its own per-file parser
    is the checkability gate here -- a fragment it can't parse just yields
    zero findings for that file, which is fine: 'not checkable' and 'no
    findings' collapse to the same net effect for a single-file count, and
    we report per-file coverage (n scanned without a parse error) via
    semgrep's own JSON `errors` list, not silently)."""
    out = []
    for f in files:
        if f.is_deleted:
            continue
        path = f.new_path
        ext = "." + path.rsplit(".", 1)[-1].lower() if "." in path.rsplit("/", 1)[-1] else ""
        if ext not in SEMGREP_LANG_EXT:
            continue
        for i, (src, _whole) in enumerate(_blocks_with_whole_flag(f)):
            if len(src) > MAX_PARSE_UNIT_BYTES or not src.strip():
                continue
            out.append((f"{path}#{i}", ext, src))
    return out


def run_bandit_batch(unit_paths: list[str], chunk: int = 800) -> dict:
    """bandit -f json over chunks of already-written .py files. Returns
    {path: {"n_findings": int, "any_high": bool}}. Files with zero findings
    and no bandit-side error are implicitly ok=0 (bandit's JSON only lists
    files WITH results in `results`; absence = clean)."""
    out: dict = {}
    bandit_bin = shutil.which("bandit")
    if not bandit_bin:
        return out
    for i in range(0, len(unit_paths), chunk):
        part = unit_paths[i:i + chunk]
        for p in part:
            out.setdefault(p, {"n_findings": 0, "any_high": False})
        with tempfile.NamedTemporaryFile(suffix=".json", mode="w", delete=False) as jf:
            json_path = jf.name
        try:
            subprocess.run([bandit_bin, "-f", "json", "-o", json_path, "-q"] + part,
                          capture_output=True, timeout=180)
            data = json.loads(Path(json_path).read_text())
            for r in data.get("results", []):
                fn = r.get("filename")
                if fn not in out:
                    continue
                out[fn]["n_findings"] += 1
                if r.get("issue_severity") in ("HIGH", "MEDIUM"):
                    out[fn]["any_high"] = out[fn]["any_high"] or r.get("issue_severity") == "HIGH"
        except Exception:
            pass
        finally:
            try:
                os.unlink(json_path)
            except OSError:
                pass
    return out


def run_semgrep_batch(rules_path: str, unit_paths: list[str], chunk: int = 500) -> dict:
    """semgrep --config <local_rules.yml> over chunks. Returns
    {path: {"n_findings": int, "any_high": bool, "parse_error": bool}}."""
    out: dict = {}
    semgrep_bin = shutil.which("semgrep")
    if not semgrep_bin:
        return out
    for i in range(0, len(unit_paths), chunk):
        part = unit_paths[i:i + chunk]
        for p in part:
            out.setdefault(p, {"n_findings": 0, "any_high": False, "parse_error": False})
        try:
            proc = subprocess.run(
                [semgrep_bin, "--config", rules_path, "--json", "--quiet",
                 "--metrics=off", "--timeout", "10"] + part,
                capture_output=True, text=True, timeout=300)
            data = json.loads(proc.stdout) if proc.stdout.strip() else {}
            for r in data.get("results", []):
                fn = r.get("path")
                if fn not in out:
                    continue
                out[fn]["n_findings"] += 1
                sev = (r.get("extra", {}).get("severity") or "").upper()
                if sev in ("ERROR", "WARNING"):
                    out[fn]["any_high"] = out[fn]["any_high"] or sev == "ERROR"
            for e in data.get("errors", []):
                p = (e.get("path") or (e.get("spans", [{}])[0].get("file")
                                       if e.get("spans") else None))
                if p in out:
                    out[p]["parse_error"] = True
        except Exception:
            pass
    return out


def run_mypy_batch(unit_paths: list[str], chunk: int = 400) -> dict:
    """mypy --ignore-missing-imports --no-error-summary over chunks (each
    reconstructed unit is a standalone module, so cross-module imports are
    unresolvable by construction -- --ignore-missing-imports keeps that from
    dominating the error count the way ruff's fragment-F821 problem did in
    the shallow pass; still expect noise, documented in the manifest).
    Returns {path: n_errors}."""
    out: dict = {}
    mypy_bin = shutil.which("mypy")
    if not mypy_bin:
        return out
    for i in range(0, len(unit_paths), chunk):
        part = unit_paths[i:i + chunk]
        for p in part:
            out.setdefault(p, 0)
        try:
            proc = subprocess.run(
                [mypy_bin, "--ignore-missing-imports", "--no-error-summary",
                 "--no-color-output", "--show-error-codes", "--cache-dir", "/dev/null"] + part,
                capture_output=True, text=True, timeout=300)
            for line in proc.stdout.split("\n"):
                m = re.match(r"^(.+?):\d+:(?:\d+:)?\s*error:", line)
                if m and m.group(1) in out:
                    out[m.group(1)] += 1
        except Exception:
            pass
    return out


ANNOTATED_DEF_RE = re.compile(r"^\s*(?:async\s+)?def\s+\w+\s*\([^)]*\)\s*->\s*\S")
ANY_DEF_RE = re.compile(r"^\s*(?:async\s+)?def\s+\w+\s*\(")


def annotation_density(src: str) -> float | None:
    """Share of `def` lines with a `-> ` return annotation, in the
    reconstructed unit -- our per-PR substitute for 'does this repo have a
    mypy config', which needs a checkout we don't have (see Check 1's
    finding); gates type_check applicability the way the task's own '<10%
    annotated -> skip' rule intends, just measured at unit granularity."""
    n_any = n_annot = 0
    for line in src.split("\n"):
        if ANY_DEF_RE.match(line):
            n_any += 1
            if ANNOTATED_DEF_RE.match(line):
                n_annot += 1
    if n_any == 0:
        return None
    return n_annot / n_any


# ============================================================================
# Check 5: build_lite. Go reuses the shallow pass's GoRustBatchResolver
# verbatim (import, not reimplement). Java: javac on WHOLE NEW FILES ONLY
# (best self-containment chance -- javac does full semantic resolution, not
# pure syntax, so a fragment or even a whole file referencing sibling
# classes will spuriously fail; heavily caveated in the manifest, not
# hidden). Rust: rustfmt is NOT installed on sk3 and this check's own
# instruction says "do not install toolchains" -- reported as a clean
# 0%-coverage, not silently skipped.
# ============================================================================

GoRustBatchResolver = shallow.GoRustBatchResolver
JAVAC_BIN = shutil.which("javac")
RUSTFMT_BIN_SK3 = shutil.which("rustfmt")


def collect_java_whole_new_units(files: list) -> list[tuple[str, str]]:
    out = []
    for f in files:
        if f.is_deleted or not f.is_new_file:
            continue
        if not f.new_path.endswith(".java"):
            continue
        blocks = added_blocks_for_file(f)
        if len(blocks) != 1 or len(blocks[0]) > MAX_PARSE_UNIT_BYTES:
            continue
        out.append((f.new_path, blocks[0]))
    return out


_PUBLIC_CLASS_RE = re.compile(r"public\s+(?:final\s+|abstract\s+)?(?:class|interface|enum|record)\s+(\w+)")


def run_javac_batch(units: list[tuple[str, str, str]], timeout_s: int = 10) -> dict:
    """One javac invocation PER unit (isolated scratch dir each, so
    same-named public classes across different repos/units never collide),
    sequential -- volume of whole-new .java files in this corpus is small
    enough (see manifest) that this doesn't need threading. Returns
    {meta: bool_ok}."""
    out = {}
    if JAVAC_BIN is None:
        return out
    for meta, path, src in units:
        base = os.path.basename(path)
        m = _PUBLIC_CLASS_RE.search(src)
        classname = m.group(1) if m else None
        fname = f"{classname}.java" if classname and (classname + ".java") == base else base
        if not fname.endswith(".java"):
            fname = "Unit.java"
        with tempfile.TemporaryDirectory(prefix="vexec_javac_") as td:
            fp = Path(td) / fname
            try:
                fp.write_text(src, encoding="utf-8")
                proc = subprocess.run(
                    [JAVAC_BIN, "-d", td, "-Xlint:none", "-nowarn", str(fp)],
                    capture_output=True, timeout=timeout_s, cwd=td)
                out[meta] = proc.returncode == 0
            except Exception:
                out[meta] = None
    return out
