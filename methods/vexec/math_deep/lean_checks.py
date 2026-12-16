#!/usr/bin/env python3
"""Lean 4 syntax-level checks over a unified diff (mathlib V-exec check B1),
plus declared-name extraction for the collision check (B2).

All checks read the DIFF ONLY (input side). Nothing here touches labels,
reviews, CI labels or merge metadata.

Per PR:
  parse_diff(diff) -> [FileDiff(path, is_new, hunks=[Hunk(lines=[(tag, text)])])]
  post_image(hunk)  -> the hunk's post-image lines (context + added), tagged
  find_declarations(post-image lines) -> DeclBlock(header, name, kind, lines,
                                          complete, added_header, touched)
Checks (EXEC-lite: deterministic certificates of stated syntactic properties):
  header_wellformed(block)      theorem/lemma/def/instance/... header shape
  brackets_balanced(text)       ()[]{}⟨⟩⦃⦄⟦⟧ after stripping comments/strings
  sorry / admit in ADDED code lines (not comments/docstrings/strings)
  debugging commands (#check/#eval/#print/#reduce/#exit/#synth/#whnf/#simp/#norm_num/#help/#find) in ADDED code lines of non-test files
  namespace/section ... end balance for NEW files (complete text available)
  new Mathlib/*.lean files registered in Mathlib.lean (mathlib's mk_all rule)
  duplicate declaration names within the PR's own added declarations
  @[deprecated ...] carries a `since :=` field (mathlib linter rule)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

DECL_KINDS = ("theorem", "lemma", "def", "abbrev", "instance", "structure", "class", "inductive",
              "axiom", "opaque", "example", "alias")
_MODIFIERS = r"(?:(?:private|protected|noncomputable|nonrec|unsafe|partial|scoped|local|irreducible)\s+)*"
_ATTR = r"(?:@\[[^\]]*\]\s*)*"
_DECL_HEADER_RE = re.compile(
    r"^(?P<indent>\s*)" + _ATTR + _MODIFIERS +
    r"(?P<kind>theorem|lemma|def|abbrev|instance|structure|class inductive|class|inductive|axiom|opaque|example|alias)\b"
    r"(?:\s+(?P<name>[^\s:(\[{⦃⟨)\]}]+|⟨[^⟩]*⟩))?"
)
_IDENT_RE = re.compile(r"^(?:_root_\.)?[A-Za-z_«][A-Za-z0-9_'!?«».₀-₉ₐ-ₜᵢ-ᵥᵣᵤ]*$|^⟨[^⟩]*⟩$")
_PRIORITY_RE = re.compile(r"\((?:priority|kind|attr)\s*:=\s*[^)]*\)")
# a line at column 0 that starts a new top-level command ends the previous block
_CMD_START_RE = re.compile(
    r"^(?:@\[|theorem\b|lemma\b|def\b|abbrev\b|instance\b|structure\b|class\b|inductive\b|axiom\b|opaque\b|example\b|alias\b|"
    r"private\b|protected\b|noncomputable\b|nonrec\b|unsafe\b|partial\b|scoped\b|local\b|irreducible\b|"
    r"namespace\b|end\b|section\b|open\b|variable\b|variables\b|universe\b|set_option\b|attribute\b|deriving\b|"
    r"macro\b|syntax\b|elab\b|notation\b|infix\b|infixl\b|infixr\b|prefix\b|postfix\b|macro_rules\b|"
    r"/--|/-!|/-|--|#|import\b|export\b|initialize\b|register_|library_note\b|add_decl_doc\b|assert_not_exists\b|"
    r"suppress_compilation\b|unseal\b|seal\b|omit\b|include\b|mutual\b|termination_by\b|decreasing_by\b|in\b|declare_)"
)
_DEBUG_CMD_RE = re.compile(r"(?<![\w#])#(?:check|eval|print|reduce|exit|synth|whnf|simp|norm_num|help|find|conv|explode|test|guard_expr|guard_hyp|count_heartbeats|time)\b")
_SORRY_RE = re.compile(r"(?<![\w.'])sorry(?![\w'])")
_ADMIT_RE = re.compile(r"(?<![\w.'])admit(?![\w'])")
_OPEN = {"(": ")", "[": "]", "{": "}", "⟨": "⟩", "⦃": "⦄", "⟦": "⟧", "⟪": "⟫"}
_CLOSE = {v: k for k, v in _OPEN.items()}


@dataclass
class Hunk:
    old_start: int
    new_start: int
    lines: List[Tuple[str, str]] = field(default_factory=list)   # (tag in {' ','+','-'}, text)


@dataclass
class FileDiff:
    path: str
    is_new: bool = False
    is_deleted: bool = False
    hunks: List[Hunk] = field(default_factory=list)


_DIFF_GIT_RE = re.compile(r"^diff --git a/(?P<a>\S+) b/(?P<b>\S+)$")
_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def parse_diff(diff: str) -> List[FileDiff]:
    files: List[FileDiff] = []
    cur: Optional[FileDiff] = None
    hunk: Optional[Hunk] = None
    for raw in (diff or "").split("\n"):
        m = _DIFF_GIT_RE.match(raw)
        if m:
            cur = FileDiff(path=m.group("b")); files.append(cur); hunk = None
            continue
        if cur is None:
            continue
        if raw.startswith("new file mode"):
            cur.is_new = True; continue
        if raw.startswith("deleted file mode"):
            cur.is_deleted = True; continue
        if raw.startswith("--- ") or raw.startswith("+++ ") or raw.startswith("index ") or raw.startswith("similarity ") \
                or raw.startswith("rename ") or raw.startswith("old mode") or raw.startswith("new mode") or raw.startswith("Binary files"):
            continue
        m = _HUNK_RE.match(raw)
        if m:
            hunk = Hunk(int(m.group(1)), int(m.group(3))); cur.hunks.append(hunk); continue
        if hunk is None:
            continue
        if raw.startswith("\\ No newline"):
            continue
        tag = raw[:1] if raw[:1] in ("+", "-", " ") else " "
        text = raw[1:] if raw[:1] in ("+", "-", " ") else raw
        hunk.lines.append((tag, text))
    return files


def is_lean(path: str) -> bool:
    return path.endswith(".lean")


def is_test_path(path: str) -> bool:
    return path.startswith("test/") or path.startswith("MathlibTest/") or "/test/" in path or path.startswith("scripts/")


_META_PREFIXES = ("Mathlib/Tactic/", "Mathlib/Util/", "Mathlib/Lean/", "Mathlib/Testing/", "Mathlib/Mathport/", "Mathlib/Init/")


def is_math_file(path: str) -> bool:
    """Mathematical content (not tactic/meta-programming, not tests): the
    files where a literal `sorry` or a `#eval` is a defect rather than a
    syntax-quotation or a linter test fixture."""
    return path.startswith("Mathlib/") and path.endswith(".lean") and not path.startswith(_META_PREFIXES)


_CHAR_BRACKET_RE = re.compile(r"'[()\[\]{}⟨⟩⦃⦄⟦⟧⟪⟫]'")
_QUOTATION_RE = re.compile(r"`\(|\(tactic\||\(term\||\(command\||\(conv\|")


# ------------------------------------------------------------ text cleaning --
def strip_comments_and_strings(lines: List[str]) -> List[str]:
    """Replace the contents of -- line comments, /- ... -/ block comments
    (nested), docstrings (/-- ... -/) and "string literals" with spaces,
    preserving line structure. Char literals 'x' are left alone."""
    out = []
    depth = 0   # block comment nesting
    in_str = False
    for line in lines:
        line = _CHAR_BRACKET_RE.sub("'_'", line)   # char literals '(' etc. must not count as brackets
        buf = []
        i, n = 0, len(line)
        while i < n:
            if depth > 0:
                if line.startswith("-/", i):
                    depth -= 1; buf.append("  "); i += 2; continue
                if line.startswith("/-", i):
                    depth += 1; buf.append("  "); i += 2; continue
                buf.append(" "); i += 1; continue
            if in_str:
                if line[i] == "\\" and i + 1 < n:
                    buf.append("  "); i += 2; continue
                if line[i] == '"':
                    in_str = False; buf.append('"'); i += 1; continue
                buf.append(" "); i += 1; continue
            if line.startswith("/-", i):
                depth += 1; buf.append("  "); i += 2; continue
            if line.startswith("--", i):
                buf.append(" " * (n - i)); break
            if line[i] == '"':
                in_str = True; buf.append('"'); i += 1; continue
            buf.append(line[i]); i += 1
        out.append("".join(buf))
        in_str = False  # Lean strings can span lines, but resetting per line is the safer failure mode here
    return out


def brackets_balanced(code_lines: List[str]) -> Optional[bool]:
    """None when no brackets at all."""
    stack = []
    seen = False
    for line in code_lines:
        for ch in line:
            if ch in _OPEN:
                stack.append(ch); seen = True
            elif ch in _CLOSE:
                seen = True
                if not stack or stack[-1] != _CLOSE[ch]:
                    return False
                stack.pop()
    if not seen:
        return None
    return len(stack) == 0


# ------------------------------------------------------------ declarations --
@dataclass
class DeclBlock:
    kind: str
    name: Optional[str]
    header_line: str
    lines: List[str]              # post-image code lines of the block (raw)
    tags: List[str]               # per-line tag (' ' or '+')
    complete: bool                # block delimited by a following column-0 command inside the hunk
    header_added: bool
    touched: bool                 # any '+' line in the block
    file: str = ""


def _valid_header(m, raw_line: str) -> bool:
    """Reject docstring prose that happens to start with a keyword
    ("lemma. -/", "theorem foo is used ..."): the name must be a Lean
    identifier (or an alias anonymous-constructor pattern) and the raw line
    must not close a comment."""
    if "-/" in raw_line:
        return False
    stripped = raw_line.rstrip()
    # docstring prose that a hunk boundary exposed as "code": a real header
    # never ends with a period and never contains a backtick code span.
    if stripped.endswith(".") or "`" in stripped:
        return False
    name = m.group("name")
    kind = m.group("kind")
    if name is None:
        return kind in ("instance", "example")
    return bool(_IDENT_RE.match(name))


def find_declarations(post: List[Tuple[str, str]], file: str = "") -> List[DeclBlock]:
    """post = [(tag, text)] post-image lines of one hunk (context + added).
    Header detection runs on comment/string-stripped text (a hunk that
    starts inside a docstring is stripped from the first '-/' onward)."""
    blocks: List[DeclBlock] = []
    n = len(post)
    stripped = strip_comments_and_strings([t for _, t in post])
    i = 0
    while i < n:
        tag, text = post[i]
        m = _DECL_HEADER_RE.match(stripped[i])
        if m and (m.group("indent") == "" or len(m.group("indent")) <= 2) and _valid_header(m, text):
            # block extends until the next column-0 command line
            j = i + 1
            while j < n and not (_CMD_START_RE.match(stripped[j]) and not stripped[j].startswith((" ", "\t"))):
                j += 1
            complete = j < n
            lines = [t for _, t in post[i:j]]
            tags = [tg for tg, _ in post[i:j]]
            blocks.append(DeclBlock(kind=m.group("kind"), name=m.group("name"), header_line=text,
                                    lines=lines, tags=tags, complete=complete, header_added=(tag == "+"),
                                    touched=any(tg == "+" for tg in tags), file=file))
            i = j
        else:
            i += 1
    return blocks


def _top_level_has(s: str, needle: str) -> bool:
    """needle occurs in s at bracket depth 0 (binders () [] {} ⦃⦄ ⟨⟩)."""
    depth = 0
    i, n = 0, len(s)
    while i < n:
        ch = s[i]
        if ch in _OPEN:
            depth += 1
        elif ch in _CLOSE:
            depth -= 1
        elif depth == 0 and s.startswith(needle, i):
            return True
        i += 1
    return False


def _split_top_level_assign(s: str) -> Tuple[str, Optional[str]]:
    """Split at the FIRST ':=' occurring at bracket depth 0 (so named
    arguments '(G := G)' and '(priority := 100)' are not mistaken for the
    body marker). Returns (head, body-or-None)."""
    depth = 0
    i, n = 0, len(s)
    while i < n:
        ch = s[i]
        if ch in _OPEN:
            depth += 1
        elif ch in _CLOSE:
            depth -= 1
        elif depth == 0 and s.startswith(":=", i):
            return s[:i], s[i + 2:]
        i += 1
    return s, None


def _has_body(head: str, body: Optional[str], text: str) -> bool:
    if body is not None:
        return True
    # structure-style bodies and pattern-matching definitions
    return bool(re.search(r"(?:^|\s)where(?:\s|$)", text)) or bool(re.search(r"\n\s*\|", text))


def header_wellformed(block: DeclBlock) -> Optional[bool]:
    """None = cannot judge (block incomplete and no terminator seen yet)."""
    code = strip_comments_and_strings(block.lines)
    text = "\n".join(code)
    text = _PRIORITY_RE.sub(" ", text)
    kind = block.kind
    has_name = bool(block.name) and not block.name.startswith(":")
    head, body = _split_top_level_assign(text)
    has_body = _has_body(head, body, text)
    if kind in ("theorem", "lemma"):
        if not has_name:
            return False
        has_colon = _top_level_has(head, ":")
        if not block.complete and not has_body:
            return None
        return bool(has_colon and (has_body or block.complete))
    if kind in ("def", "abbrev"):
        if not has_name:
            return False
        if not block.complete and not has_body:
            return None
        return bool(has_body)
    if kind == "opaque":
        # `opaque foo : T` (no body, Inhabited-backed) is legal Lean 4
        if not has_name:
            return False
        if not block.complete and not has_body and not _top_level_has(head, ":"):
            return None
        return bool(has_body or _top_level_has(head, ":"))
    if kind == "instance":
        has_colon = _top_level_has(head, ":")
        if not block.complete and not has_body:
            return None
        return bool(has_colon and (has_body or block.complete))
    if kind in ("structure", "class", "class inductive", "inductive"):
        if not has_name:
            return False
        if not block.complete and not ("where" in text or "\n|" in text or "\n  |" in text or ":=" in text or "extends" in text):
            return None
        return True
    if kind == "axiom":
        return bool(has_name and _top_level_has(head, ":"))
    if kind == "example":
        # `example := e` (no type ascription) is legal
        if not block.complete and not has_body:
            return None
        return bool(has_body or block.complete)
    if kind == "alias":
        return bool(has_name and body is not None)
    return None


_SECTION_OPEN_RE = re.compile(r"^(?:@\[[^\]]*\]\s*)?(?:(?:noncomputable|public|private|scoped)\s+)*section\b\s*([^\s]*)")
_NAMESPACE_RE = re.compile(r"^namespace\s+(\S+)")
_END_RE = re.compile(r"^end\b\s*(\S*)\s*$")
_MUTUAL_RE = re.compile(r"^mutual\b")


# ------------------------------------------------------------ namespaces ---
def namespace_section_balance(full_lines: List[str]) -> Dict[str, Optional[bool]]:
    """For a COMPLETE file. Lean 4 semantics: `namespace A.B` opens two
    levels, `end A.B` closes two; `section`/`section Foo` and `mutual` are
    closed by `end`/`end Foo`; an `end` with no opener or with a name that
    does not match the top of the stack is an ERROR; scopes still open at
    end-of-file are LEGAL (auto-closed) and reported separately.
    Returns {"ends_match": bool|None, "unclosed_at_eof": bool|None}."""
    code = strip_comments_and_strings(full_lines)
    stack: List[Tuple[str, Optional[str]]] = []   # ("section"|"namespace"|"mutual", name)
    seen = False
    ends_ok = True
    for line in code:
        s = line.rstrip()
        if s.startswith((" ", "\t")):
            continue
        m = _NAMESPACE_RE.match(s)
        if m:
            for part in m.group(1).split("."):
                stack.append(("namespace", part))
            seen = True; continue
        m = _SECTION_OPEN_RE.match(s)
        if m:
            stack.append(("section", m.group(1) or None)); seen = True; continue
        if _MUTUAL_RE.match(s):
            stack.append(("mutual", None)); seen = True; continue
        m = _END_RE.match(s)
        if m:
            seen = True
            closer = m.group(1) or None
            if closer is None:
                if not stack or stack[-1][0] == "namespace":
                    ends_ok = False; continue
                stack.pop(); continue
            parts = closer.split(".")
            if len(parts) == 1 and stack and stack[-1][0] == "section":
                # named section closed by `end Name`
                kind, name = stack.pop()
                if name is not None and name != closer:
                    ends_ok = False
                continue
            # dotted `end A.B` pops len(parts) levels; Lean 4 accepts a mix of
            # namespaces and NAMED sections here (observed: `namespace Ring` +
            # `noncomputable section NormalClosure` closed by
            # `end Ring.NormalClosure` in a merged PR)
            if len(stack) < len(parts):
                ends_ok = False; continue
            top = [nm for kd, nm in stack[-len(parts):]]
            kinds = [kd for kd, nm in stack[-len(parts):]]
            if top != parts or any(k == "mutual" for k in kinds):
                ends_ok = False; continue
            del stack[-len(parts):]
    if not seen:
        return {"ends_match": None, "unclosed_at_eof": None}
    return {"ends_match": ends_ok, "unclosed_at_eof": len(stack) > 0}


def qualified_names_in_file(full_lines: List[str]) -> List[Tuple[str, str]]:
    """(kind, fully-qualified name) for every declaration in a COMPLETE file,
    tracking namespace nesting. Private declarations are excluded; names
    beginning with '_' or containing '«' are kept verbatim."""
    code = strip_comments_and_strings(full_lines)
    ns: List[str] = []
    out = []
    for raw, s in zip(full_lines, code):
        s = s.rstrip()
        if s.startswith((" ", "\t")):
            continue
        m = _NAMESPACE_RE.match(s)
        if m:
            ns.extend(m.group(1).split(".")); continue
        m = _END_RE.match(s)
        if m and m.group(1):
            parts = m.group(1).split(".")
            if ns[-len(parts):] == parts:
                del ns[-len(parts):]
            continue
        m = _DECL_HEADER_RE.match(s)
        if m and m.group("name") and m.group("indent") == "" and _valid_header(m, raw):
            if re.search(r"\bprivate\b", s.split(m.group("kind"))[0]):
                continue
            name = m.group("name")
            names = []
            if name.startswith("⟨"):
                names = [x.strip() for x in name.strip("⟨⟩").split(",") if x.strip() and x.strip() != "_"]
            else:
                names = [name]
            for nm in names:
                if nm.startswith("_root_."):
                    fq = nm[len("_root_."):]
                else:
                    fq = ".".join(ns + [nm]) if ns else nm
                out.append((m.group("kind"), fq))
    return out


# ------------------------------------------------------------ per-PR driver --
@dataclass
class PRReport:
    n_files: int = 0
    n_lean_files: int = 0
    n_new_lean_files: int = 0
    n_added_lines: int = 0
    n_removed_lines: int = 0
    diff_truncated: bool = False
    n_decls: int = 0              # declaration blocks with an ADDED header (added declarations)
    n_decls_touched: int = 0      # blocks (context header) with any added line
    n_decls_judged: int = 0
    n_decls_wellformed: int = 0
    n_decls_incomplete: int = 0
    n_blocks_bracket_judged: int = 0
    n_blocks_bracket_ok: int = 0
    has_sorry: Optional[bool] = None
    n_sorry_lines: int = 0
    has_admit: Optional[bool] = None
    has_debug_cmds: Optional[bool] = None
    n_debug_cmd_lines: int = 0
    # restricted to mathematical files (is_math_file) and to lines that are
    # not syntax quotations -- the defect-grade versions
    n_math_added_lines: int = 0
    has_sorry_math: Optional[bool] = None
    n_sorry_lines_math: int = 0
    has_debug_cmds_math: Optional[bool] = None
    n_debug_cmd_lines_math: int = 0
    debug_cmds_found: List[str] = field(default_factory=list)
    n_new_files_ns_judged: int = 0
    n_new_files_ns_balanced: int = 0     # every `end` matches an opener (EXEC)
    n_new_files_ns_unclosed_eof: int = 0  # scopes left open at EOF (legal; style)
    n_new_mathlib_files: int = 0
    n_new_mathlib_files_registered: int = 0
    n_deprecated_attrs: int = 0
    n_deprecated_with_since: int = 0
    added_names: List[Tuple[str, str, str]] = field(default_factory=list)   # (file, kind, name as written)
    added_names_fq: List[Tuple[str, str, str]] = field(default_factory=list)   # new files only: fully qualified
    removed_names: List[str] = field(default_factory=list)
    dup_decl_in_pr: Optional[bool] = None
    example_snippets: Dict[str, str] = field(default_factory=dict)


def analyze_pr(diff: str, diff_cap: int = 150000) -> PRReport:
    rep = PRReport()
    rep.diff_truncated = len(diff or "") >= diff_cap
    files = parse_diff(diff)
    rep.n_files = len(files)
    registered_imports = set()
    for fd in files:
        if fd.path == "Mathlib.lean":
            for h in fd.hunks:
                for tag, text in h.lines:
                    if tag == "+":
                        m = re.match(r"^(?:public\s+)?import\s+(\S+)", text.strip())
                        if m:
                            registered_imports.add(m.group(1))
    sorry_lines, admit_lines, debug_lines = 0, 0, 0
    sorry_math, debug_math, math_added = 0, 0, 0
    debug_found = []
    added_names: List[Tuple[str, str, str]] = []
    for fd in files:
        if not is_lean(fd.path) or fd.is_deleted:
            continue
        rep.n_lean_files += 1
        test_file = is_test_path(fd.path)
        if fd.is_new:
            rep.n_new_lean_files += 1
            full = [t for h in fd.hunks for tag, t in h.lines if tag != "-"]
            nsb = namespace_section_balance(full)
            if nsb["ends_match"] is not None:
                rep.n_new_files_ns_judged += 1
                rep.n_new_files_ns_balanced += int(nsb["ends_match"])
                rep.n_new_files_ns_unclosed_eof += int(bool(nsb["unclosed_at_eof"]))
                if not nsb["ends_match"]:
                    rep.example_snippets.setdefault("end_mismatch", fd.path)
            if fd.path.startswith("Mathlib/"):
                rep.n_new_mathlib_files += 1
                mod = fd.path[:-len(".lean")].replace("/", ".")
                if mod in registered_imports:
                    rep.n_new_mathlib_files_registered += 1
            for kind, fq in qualified_names_in_file(full):
                rep.added_names_fq.append((fd.path, kind, fq))
        math_file = is_math_file(fd.path)
        for h in fd.hunks:
            added_raw = [t for tag, t in h.lines if tag == "+"]
            added_code = strip_comments_and_strings(added_raw)
            if math_file:
                math_added += len(added_raw)
            for raw_line, line in zip(added_raw, added_code):
                quoted = bool(_QUOTATION_RE.search(raw_line))
                if _SORRY_RE.search(line):
                    sorry_lines += 1
                    rep.example_snippets.setdefault("sorry", f"{fd.path}: {line.strip()[:120]}")
                    if math_file and not quoted:
                        sorry_math += 1
                        rep.example_snippets.setdefault("sorry_math", f"{fd.path}: {line.strip()[:120]}")
                if _ADMIT_RE.search(line):
                    admit_lines += 1
                if not test_file:
                    for m in _DEBUG_CMD_RE.finditer(line):
                        debug_lines += 1; debug_found.append(m.group(0))
                        rep.example_snippets.setdefault("debug", f"{fd.path}: {line.strip()[:120]}")
                        if math_file and not quoted:
                            debug_math += 1
                            rep.example_snippets.setdefault("debug_math", f"{fd.path}: {line.strip()[:120]}")
            for tag, t in h.lines:
                if tag == "+":
                    rep.n_added_lines += 1
                    m = re.search(r"@\[[^\]]*deprecated\b([^\]]*)\]", t)
                    if m:
                        rep.n_deprecated_attrs += 1
                        if "since" in m.group(1):
                            rep.n_deprecated_with_since += 1
                elif tag == "-":
                    rep.n_removed_lines += 1
                    m = _DECL_HEADER_RE.match(t)
                    if m and m.group("name"):
                        rep.removed_names.append(m.group("name"))
            post = [(tag, t) for tag, t in h.lines if tag != "-"]
            hunk_id = f"{fd.path}@{h.new_start}"
            for blk in find_declarations(post, file=fd.path):
                if not blk.touched:
                    continue
                if blk.header_added:
                    rep.n_decls += 1
                    if blk.name and blk.kind != "example":
                        if blk.name.startswith("⟨"):
                            for nm in blk.name.strip("⟨⟩").split(","):
                                nm = nm.strip()
                                if nm and nm != "_":
                                    added_names.append((hunk_id, blk.kind, nm))
                        else:
                            added_names.append((hunk_id, blk.kind, blk.name))
                else:
                    rep.n_decls_touched += 1
                if not blk.complete:
                    rep.n_decls_incomplete += 1
                wf = header_wellformed(blk)
                if wf is not None:
                    rep.n_decls_judged += 1
                    rep.n_decls_wellformed += int(wf)
                    if not wf:
                        rep.example_snippets.setdefault("malformed_header", f"{fd.path}: {blk.header_line.strip()[:160]}")
                if blk.complete:
                    bb = brackets_balanced(strip_comments_and_strings(blk.lines))
                    if bb is not None:
                        rep.n_blocks_bracket_judged += 1
                        rep.n_blocks_bracket_ok += int(bb)
                        if not bb:
                            rep.example_snippets.setdefault("unbalanced", f"{fd.path}: {blk.header_line.strip()[:160]}")
    rep.n_sorry_lines = sorry_lines
    rep.has_sorry = bool(sorry_lines > 0) if rep.n_added_lines > 0 else None
    rep.has_admit = bool(admit_lines > 0) if rep.n_added_lines > 0 else None
    rep.n_debug_cmd_lines = debug_lines
    rep.has_debug_cmds = bool(debug_lines > 0) if rep.n_added_lines > 0 else None
    rep.debug_cmds_found = sorted(set(debug_found))
    rep.n_math_added_lines = math_added
    rep.n_sorry_lines_math = sorry_math
    rep.has_sorry_math = bool(sorry_math > 0) if math_added > 0 else None
    rep.n_debug_cmd_lines_math = debug_math
    rep.has_debug_cmds_math = bool(debug_math > 0) if math_added > 0 else None
    rep.added_names = added_names
    # duplicate declarations: fully-qualified names within the PR's NEW files
    # only (namespace-aware). Short-name repeats in modified files are NOT
    # flagged even within one hunk: spot-checks showed they are Real./Complex.
    # style same-name pairs whose namespace context lies outside the hunk.
    if rep.added_names_fq:
        c: Dict[Tuple[str, str], int] = {}
        for f, k, nm in rep.added_names_fq:
            if k in ("instance", "example"):
                continue
            c[(f, nm)] = c.get((f, nm), 0) + 1
        rep.dup_decl_in_pr = any(v > 1 for v in c.values()) if c else None
        if rep.dup_decl_in_pr:
            rep.example_snippets.setdefault("dup", str([k for k, v in c.items() if v > 1][:3]))
    return rep
