"""V-exec / code: deterministic static checks computed from a PR's OWN submitted
diff/patch text (unified `git diff` format), with NO outcome-side information
(no merge status, no review comments, no post-decision CI, no labels).

Every function here takes only the raw diff text (str) of a single PR (plus, for
a couple of checks, the file's added-content reconstruction) and returns a plain
Python value. No function reads a label, a verdict, or anything from the review
thread. This module is imported by extract_features.py; it has no side effects
and no I/O of its own so it can be unit-tested/profiled in isolation.

Design note on "EXEC vs SURFACE" (reviewers' definition): a check is EXEC iff a
deterministic procedure certifies a STATED property of the PR and the output is
not a text statistic (parsing, applying an identity, running a real parser/linter
on reconstructed content). Counting files/lines/tests-touched is SURFACE.
"""
from __future__ import annotations

import ast
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import textwrap
import tokenize
import warnings
from dataclasses import dataclass, field
from pathlib import Path

# compile()/ast.parse() on arbitrary reconstructed source snippets legitimately
# contains old-style regex strings etc. and raises a SyntaxWarning per such
# literal; harmless (we only care whether it raises SyntaxError), but noisy
# enough across a multi-thousand-PR run to be worth silencing explicitly.
warnings.filterwarnings("ignore", category=SyntaxWarning)

try:
    from unidiff import PatchSet
    from unidiff.errors import UnidiffParseError
    HAVE_UNIDIFF = True
except Exception:  # pragma: no cover - environment check only
    HAVE_UNIDIFF = False
    UnidiffParseError = Exception

MAX_DIFF_BYTES = 5_000_000  # size cap: above this we skip all content-level checks

# Size cap on a single reconstructed unit passed to tokenize/ast.parse/compile.
# CONCRETE, VERIFIED finding (2026-09-08, qiskit-experiments/851): a genuine,
# committed whole-new-file addition (clifford_data.py, a Clifford-group lookup
# table rendered as one ~1.2MB physical line) sent CPython's `tokenize`
# module's memory into multiple GB within ~2 seconds -- confirmed by isolating
# the exact call: `tokenize.generate_tokens` alone reproduces it; `ast.parse`
# and `compile` were never even reached. This is a real CPython tokenizer
# pathology on pathologically long single physical lines, not a bug in this
# module's own logic (split_files/added_python_units ran instantly on the
# same PR). Units over this cap are treated as not-checkable rather than
# risking another such spike at scale.
MAX_PARSE_UNIT_BYTES = 200_000

HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
DIFF_GIT_RE = re.compile(r"^diff --git a/(.*?) b/(.*)$")
NEW_FILE_RE = re.compile(r"^--- /dev/null")
CONFLICT_MARKERS = ("<<<<<<<", "=======", ">>>>>>>")
TEST_PATH_RE = re.compile(
    r"(^|/)(test_|tests?/|spec/|specs?/|__tests__/)|(_test|\.test|_spec|\.spec)\.[^/\s]+",
    re.IGNORECASE,
)  # SAME pattern as readout_code_v3.py's TEST_PATH_RE -- reused for consistency,
# not redefined, so "test file" means the same thing across the old and new columns.
TEST_FUNC_RE = re.compile(r"^\+\s*def\s+test_\w*\s*\(")
DEBUG_PATTERNS = {
    "print_call": re.compile(r"^\+.*\bprint\s*\("),
    "console_log": re.compile(r"^\+.*\bconsole\.(log|debug|warn)\s*\("),
    "pdb": re.compile(r"^\+.*\b(import pdb\b|pdb\.set_trace\(\)|breakpoint\(\))"),
    "debugger_stmt": re.compile(r"^\+.*\bdebugger\s*;"),
    "todo_fixme": re.compile(r"^\+.*\b(TODO|FIXME|XXX)\b"),
}


@dataclass
class DiffFile:
    old_path: str
    new_path: str
    is_new_file: bool
    is_deleted: bool
    hunks: list = field(default_factory=list)  # list of (header_line, body_lines)


def split_files(text: str) -> list[DiffFile]:
    """Hand-rolled split of a unified diff into per-file blocks with their raw
    hunk bodies. Independent of the unidiff library so hunk_headers_consistent
    is a check on the patch text itself, not on the library's interpretation
    of it."""
    lines = text.split("\n")
    files: list[DiffFile] = []
    cur: DiffFile | None = None
    cur_hunk_header = None
    cur_hunk_body: list[str] = []

    def flush_hunk():
        nonlocal cur_hunk_header, cur_hunk_body
        if cur is not None and cur_hunk_header is not None:
            cur.hunks.append((cur_hunk_header, cur_hunk_body))
        cur_hunk_header, cur_hunk_body = None, []

    def flush_file():
        flush_hunk()
        if cur is not None:
            files.append(cur)

    is_new = is_del = False
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        m = DIFF_GIT_RE.match(line)
        if m:
            flush_file()
            is_new = is_del = False
            cur = DiffFile(old_path=m.group(1), new_path=m.group(2),
                           is_new_file=False, is_deleted=False)
        elif line.startswith("new file mode"):
            is_new = True
            if cur is not None:
                cur.is_new_file = True
        elif line.startswith("deleted file mode"):
            is_del = True
            if cur is not None:
                cur.is_deleted = True
        elif line.startswith("--- "):
            if line.strip() == "--- /dev/null" and cur is not None:
                cur.is_new_file = True
        elif line.startswith("+++ "):
            pass
        elif HUNK_RE.match(line):
            flush_hunk()
            cur_hunk_header = line
        elif cur_hunk_header is not None and (
            line.startswith(" ") or line.startswith("+") or line.startswith("-")
            or line.startswith("\\") or line == ""
        ):
            cur_hunk_body.append(line)
        else:
            # a line that doesn't belong to a hunk body ends the current hunk
            flush_hunk()
        i += 1
    flush_file()
    return files


def hunk_headers_consistent(files: list[DiffFile]) -> float | None:
    """EXEC: for every hunk, the `@@ -a,b +c,d @@` counts must equal the number
    of context+removed lines (b) and context+added lines (d) actually present
    in the hunk body -- an identity check on the patch, not a text statistic.
    Returns 1.0 if every hunk in the PR is internally consistent, 0.0 if any
    hunk is inconsistent, None if the PR has no parseable hunks at all."""
    n_hunks = 0
    n_bad = 0
    for f in files:
        for header, body in f.hunks:
            m = HUNK_RE.match(header)
            if not m:
                continue
            n_hunks += 1
            b = int(m.group(2)) if m.group(2) is not None else 1
            d = int(m.group(4)) if m.group(4) is not None else 1
            # drop the trailing "no newline at end of file" marker line(s)
            body_real = [l for l in body if not l.startswith("\\")]
            # a hunk body's LAST line, if empty, is a split artifact of the
            # trailing "\n".join -> don't count it
            if body_real and body_real[-1] == "" and not body[-1:] == ['']:
                pass
            old_ct = sum(1 for l in body_real if l.startswith(" ") or l.startswith("-"))
            new_ct = sum(1 for l in body_real if l.startswith(" ") or l.startswith("+"))
            if old_ct != b or new_ct != d:
                n_bad += 1
    if n_hunks == 0:
        return None
    return 0.0 if n_bad > 0 else 1.0


def patch_wellformed(text: str) -> bool | None:
    """EXEC: the unified diff parses as a real patch. Uses `unidiff` (a real
    unified-diff parser) when available; falls back to a hand-rolled check
    that every `diff --git` block has matching `---`/`+++` lines and at least
    one syntactically valid hunk header, so the check still runs without the
    optional dependency."""
    if not text.strip():
        return None
    manual_files = split_files(text)
    if HAVE_UNIDIFF:
        try:
            ps = PatchSet(text)
        except UnidiffParseError:
            return False
        except Exception:
            return False
        if len(ps) > 0:
            return True
        # unidiff parses permissively -- text with no recognizable diff syntax
        # at all silently yields an empty PatchSet instead of raising. Only
        # call that "well-formed" if OUR manual structural pass agrees there
        # really is diff-shaped content here (a real edge case, not garbage).
        return bool(manual_files)
    # fallback manual check (no unidiff installed)
    if not manual_files:
        return False
    for f in manual_files:
        if f.is_new_file or f.is_deleted:
            continue
        for header, _ in f.hunks:
            if not HUNK_RE.match(header):
                return False
    return True


def conflict_markers_present(text: str) -> int:
    """EXEC: literal git conflict markers appearing among ADDED lines (a PR
    that was never properly rebased/merged before being opened)."""
    for line in text.split("\n"):
        if line.startswith("+++"):
            continue
        if line.startswith("+"):
            body = line[1:]
            if any(body.startswith(mk) for mk in CONFLICT_MARKERS):
                return 1
    return 0


def _looks_structurally_complete(src: str) -> bool:
    """A block is 'checkable' only if it could plausibly stand alone: brackets,
    braces and triple-quoted strings are balanced and it doesn't end on an
    open continuation. We use Python's own tokenizer to test this -- if
    tokenize raises an EOF-in-multi-line-statement / unterminated-string style
    error, the fragment is genuinely incomplete (missing surrounding context we
    don't have), and we must not count it as a syntax error."""
    if not src.strip():
        return False
    if len(src) > MAX_PARSE_UNIT_BYTES:
        return False  # see MAX_PARSE_UNIT_BYTES comment: verified tokenize blowup
    try:
        list(tokenize.generate_tokens(io.StringIO(src).readline))
        return True
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return False
    except Exception:
        return False


def try_parse_python_block(src: str) -> bool | None:
    """Returns True (parses), False (checkable but a real SyntaxError), or
    None (not checkable -- the reconstructed fragment isn't self-contained)."""
    status, _ = parse_python_block_with_candidate(src)
    return status


def parse_python_block_with_candidate(src: str) -> tuple[bool | None, str | None]:
    """Same as try_parse_python_block but also returns the exact candidate
    string that parsed (so a downstream linter checks precisely the text whose
    validity we just certified, not some other rendering of the block)."""
    if not _looks_structurally_complete(src):
        return None, None
    candidates = [src]
    ded = textwrap.dedent(src)
    if ded != src:
        candidates.append(ded)
    candidates.append("if True:\n" + textwrap.indent(src, "    "))
    for cand in candidates:
        try:
            ast.parse(cand)
            return True, cand
        except SyntaxError:
            continue
        except Exception:
            continue
    return False, None


def added_blocks_for_file(f: DiffFile) -> list[str]:
    """Reconstruct maximal contiguous runs of pure added ('+') lines within
    each hunk (a context or removed line ends a run, since we don't have the
    surrounding pre-image to splice them back together). For a brand-new file
    (is_new_file), the single hunk's added run already equals the WHOLE file,
    which gives full-post-image confidence rather than a fragment."""
    blocks = []
    for _, body in f.hunks:
        cur: list[str] = []
        for line in body:
            if line.startswith("+"):
                cur.append(line[1:])
            else:
                if cur:
                    blocks.append("\n".join(cur))
                cur = []
        if cur:
            blocks.append("\n".join(cur))
    return blocks


def _blocks_with_whole_flag(f: DiffFile) -> list[tuple[str, bool]]:
    """Shared by every per-language unit extractor: (block, is_whole_new_file)
    for each reconstructed added-content block in one file. A block counts as
    'whole' (full post-image, not a fragment) only when the file is newly
    added AND its added content is a single contiguous block (i.e. the new
    file has no internal hunk boundaries we'd be missing pre-image context
    for)."""
    blocks = added_blocks_for_file(f)
    return [(b, f.is_new_file and len(blocks) == 1 and i == 0)
            for i, b in enumerate(blocks)]


def added_python_units(files: list[DiffFile]) -> list[tuple[str, str, bool]]:
    """Returns (unit_id, source, is_whole_new_file) for every reconstructable
    added-Python unit in the PR (whole new .py files + per-hunk added blocks in
    modified .py files)."""
    units = []
    for f in files:
        path = f.new_path if not f.is_deleted else f.old_path
        if not path.endswith(".py"):
            continue
        if f.is_deleted:
            continue
        for i, (b, whole) in enumerate(_blocks_with_whole_flag(f)):
            units.append((f"{path}#{i}", b, whole))
    return units


CONFIG_EXTS = {".json": "json", ".yaml": "yaml", ".yml": "yaml", ".toml": "toml"}


def added_config_files(files: list[DiffFile]) -> list[tuple[str, str, str]]:
    """Whole NEWLY ADDED (not modified) json/yaml/toml files only -- a modified
    file's diff gives us a partial snippet interleaved with old lines, which
    essentially never parses standalone, so checking it would just measure
    "is this a full file" rather than "is this valid config". Returns
    (path, fmt, full_source)."""
    out = []
    for f in files:
        if not f.is_new_file or f.is_deleted:
            continue
        ext = None
        for e in CONFIG_EXTS:
            if f.new_path.lower().endswith(e):
                ext = e
                break
        if ext is None:
            continue
        blocks = added_blocks_for_file(f)
        if len(blocks) != 1:
            continue  # a "new file" should be exactly one contiguous added run
        out.append((f.new_path, CONFIG_EXTS[ext], blocks[0]))
    return out


def config_valid(fmt: str, src: str) -> bool:
    try:
        if fmt == "json":
            json.loads(src)
        elif fmt == "yaml":
            import yaml
            yaml.safe_load(src)
        elif fmt == "toml":
            try:
                import tomllib
                tomllib.loads(src)
            except ModuleNotFoundError:
                import tomli
                tomli.loads(src)
        else:
            return False
        return True
    except Exception:
        return False


def n_test_files_touched(files: list[DiffFile]) -> int:
    """SURFACE: structural count, not an identity check."""
    n = 0
    for f in files:
        path = f.new_path if not f.is_deleted else f.old_path
        if TEST_PATH_RE.search(path):
            n += 1
    return n


def n_added_test_functions(text: str) -> int:
    """SURFACE: structural count of `def test_*(` among added lines."""
    return sum(1 for line in text.split("\n") if TEST_FUNC_RE.match(line))


def debug_artifact_count(text: str) -> dict:
    """SURFACE: structural count of debug-ish tokens among added lines."""
    counts = {k: 0 for k in DEBUG_PATTERNS}
    for line in text.split("\n"):
        if not line.startswith("+") or line.startswith("+++"):
            continue
        for k, pat in DEBUG_PATTERNS.items():
            if pat.match(line):
                counts[k] += 1
    return counts


# ============================================================================
# "compiles" -- a language-general parse/compile check, per the coordinator's
# explicit request ("this compiles"). Supported languages are dictated by
# what a real, already-installed, network-free parser can certify:
#   .py            -> compile(src, ..., "exec") (stricter than ast.parse: also
#                      catches a few things ast.parse alone lets through)
#   .js/.mjs/.cjs  -> `node --check` on the reconstructed unit, saved with an
#                      .mjs extension (see _JS_EXT_FOR_CHECK below for why)
#   .jsx/.tsx/.ts  -> NOT CHECKABLE. Verified empirically (2026-09-08): node's
#                      plain parser rejects TS type annotations AND JSX syntax
#                      even in a block that is otherwise perfectly valid
#                      (`function add(a: number): number` and `<div/>` both
#                      raise SyntaxError under `node --check`), so scoring
#                      these would just measure "is this TS/JSX", not "is this
#                      valid" -- excluded rather than guessed.
#   .java          -> NOT CHECKABLE locally. `javac` IS on PATH (via sdkman)
#                      but real javac needs a resolvable classpath (imports),
#                      which requires the actual repository checkout on disk;
#                      we only have the diff/patch text, no checkout. A
#                      syntax-only Java parser (`javalang`, or tree-sitter
#                      with a compiled Java grammar) would sidestep the
#                      classpath problem, but neither is installed and no
#                      network install is permitted -- checked explicitly,
#                      see JAVA_CHECKER_AVAILABLE. Recorded honestly as
#                      not-checkable rather than faked with a regex.
# Any other extension (go, rs, ...) is out of scope for this column per the
# coordinator's own language list and is also left not-checkable.
# ============================================================================

try:
    import javalang  # noqa: F401
    JAVA_CHECKER_AVAILABLE = "javalang"
except Exception:
    JAVA_CHECKER_AVAILABLE = None
    try:
        import tree_sitter  # noqa: F401
        # tree_sitter the LIBRARY is installed, but certifying Java syntax
        # needs a compiled Java grammar (.so); none ships with the bare
        # library and none is present on this machine -- checked, not
        # assumed.
        _POSSIBLE_GRAMMAR_DIRS = [
            Path.home() / ".tree-sitter",
            Path("/usr/local/lib/tree-sitter"),
        ]
        _found_java_grammar = any(
            list(d.glob("*java*")) for d in _POSSIBLE_GRAMMAR_DIRS if d.exists()
        )
        if _found_java_grammar:
            JAVA_CHECKER_AVAILABLE = "tree_sitter"
    except Exception:
        pass

NODE_BIN = shutil.which("node")


def _which_with_fallback(name: str, fallback_dirs: list) -> str | None:
    p = shutil.which(name)
    if p:
        return p
    for d in fallback_dirs:
        cand = Path(d).expanduser() / name
        if cand.exists() and os.access(cand, os.X_OK):
            return str(cand)
    return None


# Coordinator follow-up (2026-09-08): the corpus is heavy in Go/Rust (38,527
# .go files touched vs 23,617 .py; 0 .rs files touched in this population --
# checked explicitly, see compiles_for_pr's go/rust section). Checked PATH
# plus the specific fallback dirs named in the request.
GOFMT_BIN = _which_with_fallback("gofmt", ["~/go/bin", "/usr/local/go/bin"])
GO_BIN = _which_with_fallback("go", ["~/go/bin", "/usr/local/go/bin"])
RUSTFMT_BIN = _which_with_fallback("rustfmt", ["~/.cargo/bin"])
CARGO_BIN = _which_with_fallback("cargo", ["~/.cargo/bin"])
RUSTC_BIN = _which_with_fallback("rustc", ["~/.cargo/bin"])


def python_compiles(src: str) -> bool | None:
    """EXEC: compile(src, '<unit>', 'exec') -- used by compiles_share for .py
    units (stricter than bare ast.parse: also rejects e.g. `return` outside a
    function at compile time in some CPython builds, and is the literal
    'this compiles' check for Python)."""
    status, cand = parse_python_block_with_candidate(src)
    if status is None:
        return None
    if not status:
        return False
    try:
        compile(cand, "<vexec-unit>", "exec")
        return True
    except Exception:
        return False


def _js_looks_structurally_complete(src: str) -> bool:
    """Balance-scan for braces/brackets/parens outside of strings/comments/
    template literals. Deliberately simple (no ${...} nesting inside
    template literals, no regex-literal-vs-division disambiguation) -- a
    cheap static gate, not a JS lexer. Errs toward 'incomplete' (returns
    False) when unsure, which only costs coverage, never correctness."""
    if not src.strip():
        return False
    if len(src) > MAX_PARSE_UNIT_BYTES:
        return False  # consistency with the Python-side cap; also bounds what
        # we'd otherwise write to a temp file and hand to a `node` subprocess
    depth = 0
    i, n = 0, len(src)
    state = None  # None | 'sq' | 'dq' | 'tpl' | 'line_comment' | 'block_comment'
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if state == "line_comment":
            if c == "\n":
                state = None
        elif state == "block_comment":
            if c == "*" and nxt == "/":
                state = None
                i += 1
        elif state in ("sq", "dq", "tpl"):
            if c == "\\":
                i += 1  # skip escaped char
            elif (state == "sq" and c == "'") or (state == "dq" and c == '"') or (
                state == "tpl" and c == "`"
            ):
                state = None
        else:
            if c == "/" and nxt == "/":
                state = "line_comment"
                i += 1
            elif c == "/" and nxt == "*":
                state = "block_comment"
                i += 1
            elif c == "'":
                state = "sq"
            elif c == '"':
                state = "dq"
            elif c == "`":
                state = "tpl"
            elif c in "({[":
                depth += 1
            elif c in ")}]":
                depth -= 1
                if depth < 0:
                    return False
        i += 1
    return depth == 0 and state is None


_JS_EXT_FOR_CHECK = {".js": ".mjs", ".mjs": ".mjs", ".cjs": ".mjs"}
NOT_CHECKABLE_JS_EXTS = {".jsx", ".tsx", ".ts"}


def js_compiles(src: str, ext: str) -> bool | None:
    """EXEC: `node --check` on the reconstructed unit. `ext` selects the temp
    file's saved extension; see _JS_EXT_FOR_CHECK. Every candidate is written
    as .mjs regardless of whether the source came from a .js/.mjs/.cjs file,
    because plain `.js` under Node defaults to CommonJS and falsely rejects
    ordinary `import`/`export` syntax (verified empirically), while a normal
    CommonJS-style file still parses fine when checked as ESM."""
    if NODE_BIN is None or ext not in _JS_EXT_FOR_CHECK:
        return None
    if not _js_looks_structurally_complete(src):
        return None
    with tempfile.NamedTemporaryFile(suffix=".mjs", mode="w", delete=False) as f:
        f.write(src)
        path = f.name
    try:
        proc = subprocess.run([NODE_BIN, "--check", path], capture_output=True,
                              text=True, timeout=10)
        return proc.returncode == 0
    except Exception:
        return None
    finally:
        try:
            Path(path).unlink()
        except OSError:
            pass


# ---------------------------------------------------------------------- Go --
# `gofmt` (the CLI, unlike the `go/format` library's format.Source) always
# requires a COMPLETE source file starting with `package X` -- verified
# empirically: a bare fragment (a function decl, an if-statement, a single
# import line) all fail with "expected 'package', found ...", which tells us
# nothing about the fragment's own validity. So, exactly as for Python's
# "if True:" wrapper, we brace fragments before parsing and accept if ANY
# wrapping parses. A whole newly-added file already has its own `package`
# clause, so it is tried RAW first.
_c_family_looks_structurally_complete = _js_looks_structurally_complete  # alias:
# the brace/paren/bracket + //, /* */, "...", `...` balance scanner is not
# actually JS-specific; Go's lexical comment/string syntax is the same shape.
# (Known imprecision carried over: Go raw strings `` `...` `` don't process
# backslash escapes the way this scanner assumes, and it doesn't understand
# Rust's nested block comments or lifetime `'a` annotations -- documented,
# not fixed, since it only ever costs coverage, never correctness: an
# incorrectly-flagged 'incomplete' unit is dropped from the denominator
# rather than mis-scored.)


def _run_go_or_rust_tool_check(argv: list, src: str, suffix: str) -> tuple[bool, str, str]:
    with tempfile.NamedTemporaryFile(suffix=suffix, mode="w", delete=False) as f:
        f.write(src)
        path = f.name
    try:
        proc = subprocess.run(argv + [path], capture_output=True, text=True, timeout=10)
        return proc.returncode == 0, proc.stdout, proc.stderr
    finally:
        try:
            Path(path).unlink()
        except OSError:
            pass


def go_candidates(src: str, whole: bool) -> list[str] | None:
    """Checkability gate + ordered list of synthetic wrappings to try (shared
    by the slow per-unit go_parses() and the batched GoRustBatchResolver).
    Returns None if not checkable at all (too big / structurally incomplete)."""
    if len(src) > MAX_PARSE_UNIT_BYTES or not _c_family_looks_structurally_complete(src):
        return None
    candidates = [src] if whole else []
    candidates += [
        "package p\n" + src,                              # top-level decl fragment
        "package p\nfunc _() {\n" + src + "\n}\n",         # statement-list fragment
        "package p\nimport (\n" + src + "\n)\n",           # bare import-line fragment
    ]
    return candidates


def rust_candidates(src: str, whole: bool) -> list[str] | None:
    """Same role as go_candidates() for Rust. `whole` is accepted for
    signature symmetry but doesn't change the candidate order: rustfmt
    accepts a bare top-level item directly whether it came from a whole new
    file or a modified-file fragment that happens to be a full item."""
    if len(src) > MAX_PARSE_UNIT_BYTES or not _c_family_looks_structurally_complete(src):
        return None
    return [src, "fn __vexec_wrap() {\n" + src + "\n}\n"]


def go_parses(src: str, whole: bool) -> bool | None:
    """EXEC (slow, per-unit path -- kept for small-scale/ad-hoc use and unit
    tests; extract_features.py uses the batched GoRustBatchResolver instead
    for the full corpus, since one `gofmt`/`rustfmt` process per unit does
    not scale to this corpus's ~86K Go units). `gofmt -e <file>` -- exit 0
    means the content parses as valid Go."""
    if GOFMT_BIN is None:
        return None
    candidates = go_candidates(src, whole)
    if candidates is None:
        return None
    for cand in candidates:
        try:
            ok, _, _ = _run_go_or_rust_tool_check([GOFMT_BIN, "-e"], cand, ".go")
        except Exception:
            ok = False
        if ok:
            return True
    return False


# ------------------------------------------------------------------- Rust --
def rust_parses(src: str, whole: bool) -> bool | None:
    """EXEC (slow, per-unit path; see go_parses' docstring). `rustfmt --check
    --edition 2021 <file>` -- verified empirically that rustfmt distinguishes
    a pure reformatting diff (goes to STDOUT, exit 1) from a genuine parse
    error (an `error: ...` message on STDERR, exit 1) -- plain exit-code
    checking can't tell these apart, so we read stderr."""
    if RUSTFMT_BIN is None:
        return None
    candidates = rust_candidates(src, whole)
    if candidates is None:
        return None
    for cand in candidates:
        try:
            ok, _out, err = _run_go_or_rust_tool_check(
                [RUSTFMT_BIN, "--check", "--edition", "2021"], cand, ".rs")
        except Exception:
            continue
        if ok or not err.strip():  # exit 0, or exit!=0 with no "error:" -> just a format diff
            return True
    return False


# --------------------------------------------------------- batched go/rust --
# The per-unit path above needs one `gofmt`/`rustfmt` process PER CANDIDATE
# PER UNIT -- with ~86K reconstructed Go units across this corpus (8 repos:
# rdk, dgraph, spire, oauth2-proxy, cobra, alertmanager, flow-go, gateway-api)
# and up to 3 candidates each, that's up to a quarter million process spawns,
# empirically far too slow (verified: the first full run was killed after
# 15+ minutes still processing dgraph, one of eight Go repos). gofmt/rustfmt
# both accept MANY file paths in ONE invocation and report per-file results
# (verified empirically: `gofmt -e -l a.go b.go c.go` lists files needing
# reformat on stdout and per-file `path:line:col: message` errors on stderr;
# a file that's already valid AND canonically formatted appears in neither
# stream -- so "success" = "not named in an error line"; same story for
# `rustfmt --check` across multiple files, whose error lines carry the path
# on a `--> path:line:col` line, not the leading `error:` line). This lets
# the whole corpus resolve in a small, bounded number of tool invocations
# (chunked, and round-robin over the 2-3 candidate slots) instead of one per
# unit.
_GOFMT_ERR_RE = re.compile(r"^(?P<path>.+\.go):\d+:\d+:")
_RUSTFMT_ERR_RE = re.compile(r"-->\s*(?P<path>.+\.rs):\d+:\d+")
_BATCH_CHUNK = 1500


def _run_batch(tool: str, paths: list[str]) -> set[str]:
    """Runs `tool` once per _BATCH_CHUNK-sized slice of `paths`, returns the
    set of paths that had a genuine parse/syntax error (everything else in
    `paths` is a success -- valid, whether or not canonically formatted)."""
    failed: set[str] = set()
    if tool == "go":
        argv0, err_re = [GOFMT_BIN, "-e", "-l"], _GOFMT_ERR_RE
    else:
        argv0, err_re = [RUSTFMT_BIN, "--check", "--edition", "2021"], _RUSTFMT_ERR_RE
    for i in range(0, len(paths), _BATCH_CHUNK):
        chunk = paths[i:i + _BATCH_CHUNK]
        try:
            proc = subprocess.run(argv0 + chunk, capture_output=True, text=True, timeout=120)
        except Exception:
            failed.update(chunk)  # can't tell -> conservatively count as unresolved/failed
            continue
        for line in proc.stderr.split("\n"):
            m = err_re.search(line)
            if m:
                failed.add(m.group("path"))
    return failed


class GoRustBatchResolver:
    """Collects (meta, ext, src, whole) units during the main extraction loop
    WITHOUT running any subprocess, then resolves ALL of them in a handful of
    batched tool invocations at the end. `meta` is caller-defined and need
    NOT be unique per unit (e.g. it can just be the row index -- a PR
    typically contributes many units) -- resolve() returns one
    (meta, checkable, ok) tuple PER UNIT, in insertion order, so the caller
    aggregates by summing over entries with the same meta; uniqueness among
    units themselves is handled internally via an auto-incrementing id.
    Candidate strings are generated lazily, one round at a time, and written
    straight to a scratch temp dir (never held as one big in-memory list) --
    same memory discipline as the ruff-lint streaming fix (see
    notes/2026-09-10__vexec_code.md)."""

    def __init__(self):
        self.units: list[tuple] = []  # (uid, meta, ext, src, whole)
        self._next_uid = 0

    def add(self, meta, ext: str, src: str, whole: bool):
        self.units.append((self._next_uid, meta, ext, src, whole))
        self._next_uid += 1

    def resolve(self) -> list[tuple]:
        """Returns [(meta, checkable: bool, ok: bool|None), ...], one entry
        per added unit (order not guaranteed to match insertion order).
        checkable=False units (ok=None) should be excluded from any share
        computation by the caller (same semantics as the per-unit path's
        None return)."""
        result: list[tuple] = []
        by_lang = {"go": [], "rs": []}  # (uid, meta, cands)
        for uid, meta, ext, src, whole in self.units:
            lang = "go" if ext == ".go" else "rs"
            cands = (go_candidates(src, whole) if lang == "go"
                    else rust_candidates(src, whole))
            if cands is None:
                result.append((meta, False, None))
                continue
            by_lang[lang].append((uid, meta, cands))

        for lang, items in by_lang.items():
            tool_bin = GOFMT_BIN if lang == "go" else RUSTFMT_BIN
            suffix = ".go" if lang == "go" else ".rs"
            if tool_bin is None or not items:
                for _uid, meta, _cands in items:
                    result.append((meta, False, None))
                continue
            pending = {uid: (meta, cands) for uid, meta, cands in items}
            max_rounds = max(len(c) for _m, c in pending.values())
            with tempfile.TemporaryDirectory(prefix=f"vexec_{lang}fmt_") as td:
                tdp = Path(td)
                for round_idx in range(max_rounds):
                    round_uids = [u for u, (_m, c) in pending.items() if round_idx < len(c)]
                    if not round_uids:
                        break
                    path_to_uid = {}
                    for j, u in enumerate(round_uids):
                        p = tdp / f"r{round_idx}_u{j}{suffix}"
                        p.write_text(pending[u][1][round_idx], encoding="utf-8")
                        path_to_uid[str(p)] = u
                    failed_paths = _run_batch(lang, list(path_to_uid.keys()))
                    for sp, u in path_to_uid.items():
                        if sp not in failed_paths:
                            result.append((pending[u][0], True, True))
                            del pending[u]
                        try:
                            Path(sp).unlink()
                        except OSError:
                            pass
                # anything still pending after every candidate round was tried
                # and failed at every round -> checkable, genuine parse failure
                for _u, (meta, _cands) in pending.items():
                    result.append((meta, True, False))
        return result


def local_go_or_rust_module_root(files: list, diff_dir: Path) -> dict:
    """Records whether a resolvable module root (go.mod with a full checkout,
    or Cargo.toml with vendored deps) exists anywhere near this PR's diff, so
    `go vet`/`cargo check` can be attempted when genuinely possible and
    honestly skipped otherwise. Checked once per repo in extract_features.py
    (not per-PR) since the answer is repo-invariant given this dataset's
    layout: only diff files were synced locally (verified: `find
    pr_test_execution/batch_runs -iname go.mod -o -iname Cargo.toml` finds
    nothing but one unrelated repo's dependency cache, no actual checkouts)."""
    repo_dir = diff_dir.parent  # batch_runs/<repo>/
    has_go_mod = any(repo_dir.rglob("go.mod"))
    has_cargo_toml = any(repo_dir.rglob("Cargo.toml"))
    has_checkout = any(p.is_dir() and p.name not in ("diffs", "logs")
                       for p in repo_dir.iterdir()) if repo_dir.exists() else False
    return {"has_go_mod": has_go_mod, "has_cargo_toml": has_cargo_toml,
            "has_checkout_dir": has_checkout}


COMPILE_EXT_STATUS = {}  # populated lazily by compiles_for_pr for manifest reporting


def compiles_for_pr(files: list) -> dict:
    """Aggregates python_compiles + js_compiles across every reconstructable
    added unit in a PR (.py/.js/.mjs/.cjs only -- these are cheap enough,
    zero or low subprocess overhead, to resolve inline per-PR). .go/.rs units
    are NOT handled here: with ~86K Go units in this corpus, one gofmt
    process per unit does not scale (verified: killed a run stuck 15+
    minutes into one of eight Go repos) -- collect_go_rust_units() below
    feeds them into a GoRustBatchResolver instead, resolved ONCE across the
    whole corpus after the main per-PR loop; extract_features.py folds those
    results into this function's totals afterward to get the final,
    all-languages compiles_share per PR. java/ts/jsx are always 'not
    checkable' here, counted separately as 'blocked_by_tooling', not
    silently folded into the denominator as if they were attempted and
    passed."""
    n_checkable = n_ok = 0
    blocked_by_tooling = 0
    by_ext = {}

    def _record(ext, r):
        nonlocal n_checkable, n_ok
        if r is None:
            return
        n_checkable += 1
        n_ok += int(r)
        d = by_ext.setdefault(ext, [0, 0])
        d[0] += 1
        d[1] += int(r)

    for f in files:
        if f.is_deleted:
            continue
        path = f.new_path
        ext = "." + path.rsplit(".", 1)[-1].lower() if "." in path.rsplit("/", 1)[-1] else ""
        if ext == ".java":
            blocked_by_tooling += len(added_blocks_for_file(f))
            continue
        if ext in NOT_CHECKABLE_JS_EXTS:
            blocked_by_tooling += len(added_blocks_for_file(f))
            continue
        if ext == ".py":
            for src, _whole in _blocks_with_whole_flag(f):
                _record(".py", python_compiles(src))
        elif ext in _JS_EXT_FOR_CHECK:
            for src, _whole in _blocks_with_whole_flag(f):
                _record(ext, js_compiles(src, ext))
        # .go/.rs: see collect_go_rust_units() -- deliberately not handled here.
    return {
        "n_checkable": n_checkable,
        "n_ok": n_ok,
        "share": (n_ok / n_checkable) if n_checkable else None,
        "blocked_by_tooling": blocked_by_tooling,
        "by_ext": by_ext,
    }


def collect_go_rust_units(files: list, row_key, resolver: "GoRustBatchResolver") -> None:
    """Feeds every reconstructable .go/.rs added unit in this PR into the
    shared batch resolver, tagged with `row_key` (so results can be summed
    back per-row after the one-shot batch resolve). Does NOT run any
    subprocess itself."""
    for f in files:
        if f.is_deleted:
            continue
        path = f.new_path
        ext = "." + path.rsplit(".", 1)[-1].lower() if "." in path.rsplit("/", 1)[-1] else ""
        if ext not in (".go", ".rs"):
            continue
        for src, whole in _blocks_with_whole_flag(f):
            resolver.add((row_key, ext), ext, src, whole)
