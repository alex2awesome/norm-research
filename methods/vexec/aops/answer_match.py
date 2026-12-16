#!/usr/bin/env python3
"""Deterministic final-answer extraction + reference-key matching for the AoPS
'editorial approach' (curation) cell.

Everything in this module reads ONLY the forum post body (input side) and the
AoPS wiki answer key (a mathematical reference, not the curation label). It
never reads `judgement` (same-approach-as-editorial), `is_correct`/`has_answer`
(the LLM-judge flags baked into the old published V), or any editor note.

Two independent things happen here:
  1. `extract_final_answer(body)` -- pulls a candidate final-answer string out
     of the post text via a fixed priority list of deterministic patterns
     (\\boxed, \\fbox, "the answer is ...", trailing "=" on the last displayed
     equation, bold numbers, and -- AIME only, lowest priority -- a bare
     trailing integer). No knowledge of the key is used here.
  2. `build_problem_key_index` / `ProblemKey` -- parses `answer_keys.parquet`
     plus (for AMC-family contests, whose key is the multiple-choice LETTER,
     not a value) the answer-choice list embedded in the problem `statement`
     (`parse_amc_choices`), into a set of acceptable normalized target
     strings for that problem.
  3. `compare_to_targets(candidate, targets)` -- string-normalized exact
     match (STRICT), escalating on failure to numeric (fraction/decimal, tol
     1e-9) and then sympy symbolic equivalence (LOOSE). Records which tier
     decided (`MatchResult.normalizer_used`).
"""
from __future__ import annotations

import re
import signal
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from fractions import Fraction
from typing import Dict, List, Optional, Tuple


class _SymbolicTimeout(Exception):
    pass


@contextmanager
def _time_limit(seconds: float):
    """Hard wall-clock guard (SIGALRM, main-thread/Unix only) around sympy
    parse/evalf calls. Genuine AoPS solutions occasionally state a candidate
    "final answer" that is itself a huge closed-form expression -- e.g. an
    observed power tower `2^{2^{2^{2^{2008}+2008}+2008}}` -- and naive
    parsing/evalf of such an expression is effectively unbounded in time and
    memory (arbitrary-precision exponentiation of a number with more digits
    than fit in memory). Rather than special-case every explosive pattern,
    any single symbolic-parse/compare attempt that runs past `seconds` is
    abandoned and treated as "did not resolve symbolically" (loose=None),
    never as a false match or a crash."""
    def _handler(signum, frame):
        raise _SymbolicTimeout()
    old = signal.signal(signal.SIGALRM, _handler)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)

import sympy
from sympy.parsing.latex import parse_latex_lark
from sympy.utilities.exceptions import SymPyDeprecationWarning

# sympy's lark LaTeX backend emits a handful of harmless "non-Expr in Mul"
# deprecation warnings on ordinary fraction/paren expressions (SymPy 1.14);
# they are noise here (thousands of rows) and not a correctness signal.
warnings.filterwarnings("ignore", category=SymPyDeprecationWarning)

# --------------------------------------------------------------------------
# 0. balanced-brace group extraction (\boxed{...}, \fbox{...}, \text{...})
# --------------------------------------------------------------------------


def _find_balanced_groups(s: str, command: str) -> List[Tuple[int, int, str]]:
    """All occurrences of ``\\command{...}`` in `s`, brace-balanced.

    Returns (start, end, inner_content) triples in order of appearance.
    Ported from the balanced-brace walk in
    datasets/math/aops/_ref_aops_instruct/tools/export_hf.py:extract_last_boxed,
    generalized to (a) any command name and (b) all occurrences, not just the
    last.
    """
    out = []
    marker = "\\" + command + "{"
    idx = 0
    while True:
        start = s.find(marker, idx)
        if start == -1:
            break
        depth = 0
        i = start + len(marker)
        content_start = i
        while i < len(s):
            if s[i] == "{":
                depth += 1
            elif s[i] == "}":
                if depth == 0:
                    break
                depth -= 1
            i += 1
        if i < len(s):
            out.append((start, i + 1, s[content_start:i]))
            idx = i + 1
        else:
            break  # unbalanced -- stop scanning from here
    return out


def count_boxed(body: str) -> int:
    return len(_find_balanced_groups(body or "", "boxed"))


def unwrap_text_commands(s: str, max_passes: int = 4) -> str:
    """Replace \\text{X} (and \\mathrm{X}, \\textbf{X}) with X, inner content
    kept verbatim. Iterated a few times for shallow nesting."""
    for _ in range(max_passes):
        groups = []
        for cmd in ("text", "mathrm", "textbf", "operatorname"):
            groups.extend(_find_balanced_groups(s, cmd))
        if not groups:
            break
        groups.sort(key=lambda g: g[0])
        # rebuild, replacing outermost non-overlapping matches only
        out = []
        last = 0
        used_any = False
        for start, end, inner in groups:
            if start < last:
                continue
            out.append(s[last:start])
            out.append(inner)
            last = end
            used_any = True
        out.append(s[last:])
        s = "".join(out)
        if not used_any:
            break
    return s


# --------------------------------------------------------------------------
# 1. math-fragment extraction (used by latex_compiles_share and the
#    trailing-"=" extraction rule)
# --------------------------------------------------------------------------

_DISPLAY_PATTERNS = [
    re.compile(r"\$\$(.*?)\$\$", re.S),
    re.compile(r"\\\[(.*?)\\\]", re.S),
    re.compile(r"\\begin\{align\*?\}(.*?)\\end\{align\*?\}", re.S),
    re.compile(r"\\begin\{equation\*?\}(.*?)\\end\{equation\*?\}", re.S),
    re.compile(r"\\begin\{eqnarray\*?\}(.*?)\\end\{eqnarray\*?\}", re.S),
]
_INLINE_PATTERNS = [
    re.compile(r"\\\((.*?)\\\)", re.S),
    re.compile(r"(?<!\$)\$(?!\$)(.*?)(?<!\$)\$(?!\$)", re.S),
]


def extract_math_fragments(text: str) -> List[Tuple[int, str]]:
    """Returns [(position_in_original_text, fragment_content), ...] in
    left-to-right order. Display environments are pulled first and blanked
    out of the working copy so inline-$ scanning cannot cross a display
    boundary; position recorded is the fragment's start offset in the
    ORIGINAL string (so "last fragment" ordering is correct)."""
    s = text or ""
    frags: List[Tuple[int, str]] = []
    working = list(s)  # mutable, we'll blank matched spans with spaces

    def working_str():
        return "".join(working)

    for pat in _DISPLAY_PATTERNS:
        for m in pat.finditer(working_str()):
            frags.append((m.start(), m.group(1)))
            for i in range(m.start(), m.end()):
                working[i] = " "
    for pat in _INLINE_PATTERNS:
        for m in pat.finditer(working_str()):
            frags.append((m.start(), m.group(1)))
            for i in range(m.start(), m.end()):
                working[i] = " "
    frags.sort(key=lambda t: t[0])
    return [(pos, f) for pos, f in frags if f.strip()]


# --------------------------------------------------------------------------
# 2. LaTeX-compiles / brace-balance checks (STEP 2)
# --------------------------------------------------------------------------

try:
    from pylatexenc.latexwalker import LatexWalker
    _HAVE_LATEXWALKER = True
except Exception:  # pragma: no cover
    _HAVE_LATEXWALKER = False


@lru_cache(maxsize=20000)
def fragment_parses(fragment: str) -> bool:
    """A single math fragment parses as well-formed LaTeX (structural parse,
    pylatexenc's LatexWalker -- deterministic, non-text-statistic output)."""
    if not _HAVE_LATEXWALKER:
        return False
    try:
        w = LatexWalker(fragment)
        nodes, _, _ = w.get_latex_nodes(pos=0)
        return True
    except Exception:
        return False


def latex_compiles_share(body: str) -> Tuple[Optional[float], int, int]:
    """Returns (share_parsed, n_fragments, n_parsed). share_parsed is None
    when there are zero math fragments (no coverage, not a failure)."""
    frags = extract_math_fragments(body or "")
    n = len(frags)
    if n == 0:
        return None, 0, 0
    n_ok = sum(1 for _, f in frags if fragment_parses(f))
    return n_ok / n, n, n_ok


_ESCAPED_BRACE_RE = re.compile(r"\\[{}]")


def unbalanced_braces_or_envs(body: str) -> bool:
    """True iff `{`/`}` (excluding literal \\{ \\}) are not balanced, or any
    \\begin{env}/\\end{env} pair is mismatched/unclosed. A pure brace/stack
    identity check -- deterministic, non-text-statistic."""
    s = body or ""
    stripped = _ESCAPED_BRACE_RE.sub("", s)
    depth = 0
    for ch in stripped:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return True
    if depth != 0:
        return True
    stack = []
    for m in re.finditer(r"\\begin\{([a-zA-Z*]+)\}|\\end\{([a-zA-Z*]+)\}", s):
        b, e = m.group(1), m.group(2)
        if b:
            stack.append(b)
        else:
            if not stack or stack[-1] != e:
                return True
            stack.pop()
    if stack:
        return True
    return False


# --------------------------------------------------------------------------
# 3. final-answer extraction (STEP 1) -- priority list, label-blind
# --------------------------------------------------------------------------

_ANSWER_PHRASE_RE = re.compile(
    r"\b(?:the\s+|our\s+|final\s+|so\s+the\s+|thus\s+the\s+)*answer\s+"
    r"(?:is|of|to\s+this\s+problem\s+is|:)\s*:?\s*",
    re.I,
)
_MATH_RIGHT_AFTER_RE = re.compile(r"^\s*(\$\$(.*?)\$\$|\$(.*?)\$|\\\[(.*?)\\\]|\\\((.*?)\\\))")
_SENTENCE_STOP_RE = re.compile(r"[.!?\n]")
_BOLD_RE = [
    re.compile(r"\\textbf\{([^{}]*)\}"),
    re.compile(r"\\mathbf\{([^{}]*)\}"),
    re.compile(r"\*\*([^*]+)\*\*"),
]
_TRAILING_INT_RE = re.compile(r"(?<![\d.])(\d{1,3})(?![\d.])")


@dataclass
class Extraction:
    raw: Optional[str] = None
    method: Optional[str] = None
    n_boxed: int = 0


def _reduce_trailing_equals(s: str) -> str:
    """"the answer is 7+1=8" -> "8": an answer-phrase capture sometimes
    includes the arithmetic that PRODUCES the value, not just the value.
    Reuses the same last-"=" rule as the dedicated trailing_equals method."""
    s2 = s.replace(r"\equal{}", "=").replace(r"\equal", "=")
    if "=" in s2:
        rhs = s2.rsplit("=", 1)[1].strip()
        if rhs:
            return rhs
    return s


def _text_after_phrase(body: str, end_idx: int) -> Optional[str]:
    tail = body[end_idx:end_idx + 300]
    m = _MATH_RIGHT_AFTER_RE.match(tail)
    if m:
        for g in m.groups()[1:]:
            if g is not None:
                return _reduce_trailing_equals(g)
    stop = _SENTENCE_STOP_RE.search(tail)
    chunk = tail[:stop.start()] if stop else tail[:120]
    chunk = chunk.strip(" :=")
    return _reduce_trailing_equals(chunk) if chunk else None


def extract_final_answer(body: str, contest: Optional[str] = None) -> Extraction:
    b = body or ""
    n_boxed = count_boxed(b)

    boxed = _find_balanced_groups(b, "boxed")
    if boxed:
        return Extraction(raw=boxed[-1][2], method="boxed", n_boxed=n_boxed)

    fboxed = _find_balanced_groups(b, "fbox")
    if fboxed:
        return Extraction(raw=fboxed[-1][2], method="fbox", n_boxed=n_boxed)

    phrase_matches = list(_ANSWER_PHRASE_RE.finditer(b))
    if phrase_matches:
        m = phrase_matches[-1]
        cand = _text_after_phrase(b, m.end())
        if cand:
            return Extraction(raw=cand, method="answer_phrase", n_boxed=n_boxed)

    frags = extract_math_fragments(b)
    for pos, frag in reversed(frags):
        f2 = frag.replace(r"\equal{}", "=").replace(r"\equal", "=")
        if "=" in f2:
            rhs = f2.rsplit("=", 1)[1].strip()
            if rhs:
                return Extraction(raw=rhs, method="trailing_equals", n_boxed=n_boxed)

    for pat in _BOLD_RE:
        matches = list(pat.finditer(b))
        if matches:
            cand = matches[-1].group(1).strip()
            if cand and re.search(r"[0-9A-Ea-e]", cand):
                return Extraction(raw=cand, method="bold", n_boxed=n_boxed)

    if contest == "AIME":
        tail = b[-200:]
        ints = _TRAILING_INT_RE.findall(tail)
        if ints:
            return Extraction(raw=ints[-1], method="bare_integer_aime_fallback", n_boxed=n_boxed)

    return Extraction(raw=None, method=None, n_boxed=n_boxed)


# --------------------------------------------------------------------------
# 4. AMC answer-choice parsing (from the PROBLEM STATEMENT -- input side)
# --------------------------------------------------------------------------

_CHOICE_MARKER_RE = re.compile(
    # trailing (?:\\[ ,;:!])? consumes ONLY a genuine LaTeX spacing macro
    # (\ , \, \; \: \!) right after the marker -- NOT a bare `\?`, which
    # would also eat the leading backslash of the choice's own value when it
    # starts with a command (e.g. "\dfrac1{97}" -> corrupted to "frac1{97}").
    r"\\(?:textbf|text|mathrm)\{\(([A-E])\)[^{}]*\}\s*(?:\\[ ,;:!])?\s*"
)


def parse_amc_choices(statement: str) -> Dict[str, str]:
    """Best-effort (A)-(E) -> value map parsed from the problem statement's
    own answer-choice line. Input-side only (never reads the key or the
    curation label). Returns {} when fewer than 4 clean markers are found."""
    s = statement or ""
    matches = list(_CHOICE_MARKER_RE.finditer(s))
    if len(matches) < 4:
        return {}
    out: Dict[str, str] = {}
    for i, m in enumerate(matches):
        letter = m.group(1)
        start = m.end()
        if i + 1 < len(matches):
            seg = s[start:matches[i + 1].start()]
        else:
            seg = s[start:start + 200]
            cut = re.search(r"</math>|</imath>|\\\]|\$\$", seg)
            if cut:
                seg = seg[:cut.start()]
        seg = re.sub(r"\\qquad|\\quad|\\,|\\;|\\!", " ", seg)
        seg = seg.strip(" \t\r\n\\")
        if letter in out:  # duplicate marker (rare re-mention) -- keep first
            continue
        out[letter] = seg
    if len(out) < 4 or set(out) - set("ABCDE"):
        return {}
    return out


# --------------------------------------------------------------------------
# 5. normalization + comparison (STEP 1: strict + numeric + symbolic)
# --------------------------------------------------------------------------

_DEGREE_RE = re.compile(r"\^\{?\\circ\}?|°")
_THOUSANDS_RE = re.compile(r"(?<=\d),(?=\d{3}(?:\D|$))")
_SINGLE_LETTER_RE = re.compile(r"^\(?\s*([A-Ea-e])\s*\)?\.?$")
_PURE_INT_RE = re.compile(r"^([+-]?)0*(\d+)$")
# AoPS AMC solutions overwhelmingly box/state "(LETTER) value" as ONE unit
# (e.g. \boxed{\textbf{(A)}\ 385}, \text{(E)}~4) rather than the value alone.
# Strip a leading choice-letter TAG when non-empty content follows it, so the
# remaining value normalizes to something comparable against the key's
# mapped-value target (a bare "(A)" alone, remainder empty, still falls
# through to the plain single-letter branch below).
_LEADING_CHOICE_TAG_RE = re.compile(r"^\(([A-Ea-e])\)(.+)$")


def normalize_answer_string(raw: Optional[str]) -> Optional[str]:
    """Generic, key-agnostic cleanup. Deterministic string transform only."""
    if raw is None:
        return None
    s = str(raw)
    s = s.strip()
    if not s:
        return None
    # strip outer math delimiters (repeatedly, shallow)
    for _ in range(3):
        s2 = s.strip()
        if s2.startswith("$$") and s2.endswith("$$") and len(s2) > 3:
            s2 = s2[2:-2]
        elif s2.startswith("$") and s2.endswith("$") and len(s2) > 1:
            s2 = s2[1:-1]
        elif s2.startswith(r"\(") and s2.endswith(r"\)"):
            s2 = s2[2:-2]
        elif s2.startswith(r"\[") and s2.endswith(r"\]"):
            s2 = s2[2:-2]
        if s2 == s:
            break
        s = s2
    s = s.replace(r"\left", "").replace(r"\right", "")
    s = s.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    s = s.replace(r"\equal{}", "=").replace(r"\plus{}", "+").replace(r"\minus{}", "-")
    s = unwrap_text_commands(s)
    for sp in (r"\!", r"\,", r"\;", r"\:", r"\ ", r"\qquad", r"\quad", "~"):
        s = s.replace(sp, "")
    s = _DEGREE_RE.sub("", s)
    s = re.sub(r"\s+", "", s)
    s = s.strip(".;: \t")
    m = _LEADING_CHOICE_TAG_RE.match(s)
    if m and m.group(2):
        s = m.group(2)
    s = _THOUSANDS_RE.sub("", s)
    s = s.strip(".;: \t")
    m = _SINGLE_LETTER_RE.match(s)
    if m:
        return m.group(1).upper()
    m = _PURE_INT_RE.match(s)
    if m:
        sign, digits = m.groups()
        return (sign if sign == "-" else "") + digits
    return s


def strip_trailing_unit_if_key_bare(cand_norm: Optional[str], key_is_numeric: bool) -> Optional[str]:
    """'units where the key has none': if the key side is a bare number and
    the candidate is number-plus-trailing-letters with no internal letters
    otherwise (e.g. '5cm' vs key '5'), drop the trailing letters."""
    if cand_norm is None or not key_is_numeric:
        return cand_norm
    m = re.match(r"^([+-]?[0-9./\\{}^*]+)([a-zA-Z]+)$", cand_norm)
    if m:
        return m.group(1)
    return cand_norm


def _is_numeric_like(s: Optional[str]) -> bool:
    if s is None:
        return False
    return bool(re.fullmatch(r"[+-]?\d+(\.\d+)?", s) or re.fullmatch(r"[+-]?\d+/\d+", s))


_FRAC_CMD_RE = re.compile(r"\\frac\{([^{}]+)\}\{([^{}]+)\}")
_FRAC_SHORT_RE = re.compile(r"\\frac(\d)(\d)")


@lru_cache(maxsize=20000)
def try_parse_numeric(s: Optional[str]) -> Optional[Fraction]:
    """Parse an int / decimal / 'a/b' / \\frac{a}{b} string into an exact
    Fraction (decimals via Fraction(str) which is exact in base 10)."""
    if s is None:
        return None
    t = s
    m = _FRAC_CMD_RE.fullmatch(t)
    if m:
        num, den = try_parse_numeric(m.group(1)), try_parse_numeric(m.group(2))
        if num is not None and den is not None and den != 0:
            return num / den
        return None
    m = _FRAC_SHORT_RE.fullmatch(t)
    if m:
        return Fraction(int(m.group(1)), int(m.group(2)))
    if re.fullmatch(r"[+-]?\d+/\d+", t):
        n, d = t.split("/")
        try:
            return Fraction(int(n), int(d))
        except ZeroDivisionError:
            return None
    if re.fullmatch(r"[+-]?\d+(\.\d+)?", t):
        try:
            return Fraction(t)
        except (ValueError, ZeroDivisionError):
            return None
    return None


_SYMBOLIC_CANDIDATE_RE = re.compile(r"^[0-9A-Za-z+\-*/^_.,(){}\\ ]{1,80}$")
_MAX_SYMBOLIC_OPS = 40
_SQRT_SHORTHAND_RE = re.compile(r"\\sqrt(\d)")
# a single CHARACTER, not a multi-letter name: this grammar treats adjacent
# bare letters as separate implicitly-multiplied symbols (e.g. "pi" parses
# as i*p, not one identifier), so any multi-char placeholder would silently
# split apart the same way. A single rarely-used letter avoids that failure
# mode; collision with a real same-letter variable in the SAME short answer
# string is the only risk, and is checked for below.
_PI_PLACEHOLDER_CHAR = "Z"


@lru_cache(maxsize=20000)
def try_parse_symbolic(s: Optional[str]):
    """Parse a short LaTeX expression with sympy's lark-based LaTeX backend
    (no antlr/network dependency). Guarded against pathological inputs: only
    a restricted character set and length is attempted, and expressions with
    an implausible number of operators (garbled parses of prose, not a final
    answer) are rejected -- both guards exist because `sympy.simplify` on an
    adversarial parse tree can be extremely slow/large; see notes file.

    Two narrow, deterministic pre-substitutions compensate for this specific
    grammar's gaps (verified empirically, not tuned to any label): (a) bare
    "pi" parses as the product of symbols i*p, not the constant, and "\\pi"
    is rejected outright -- so \\pi is swapped for a private placeholder
    symbol and substituted back to sympy.pi after parsing; (b) the
    single-digit shorthand \\sqrtN (no braces) is rejected -- normalized to
    \\sqrt{N} first, matching the \\frac digit-shorthand handling above."""
    if s is None or not _SYMBOLIC_CANDIDATE_RE.match(s):
        return None
    t = s.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    t = _SQRT_SHORTHAND_RE.sub(r"\\sqrt{\1}", t)
    has_pi = r"\pi" in t
    # bail out rather than guess if the placeholder letter is already used as
    # a plain (non-\pi) symbol in the same string -- e.g. "\pi Z" -- since we
    # cannot then tell the two apart after substitution.
    if has_pi and re.search(r"(?<![A-Za-z\\])" + _PI_PLACEHOLDER_CHAR + r"(?![A-Za-z])", t.replace(r"\pi", "")):
        return None
    if has_pi:
        t = t.replace(r"\pi", _PI_PLACEHOLDER_CHAR)
    try:
        with _time_limit(2.0):
            expr = parse_latex_lark(t)
            if not isinstance(expr, sympy.Basic):
                return None  # e.g. a bare Python tuple from "3, 13, 39"-style input
            if has_pi:
                expr = expr.subs(sympy.Symbol(_PI_PLACEHOLDER_CHAR), sympy.pi)
            # sympy auto-evaluates numeric Pow at construction time, so a
            # nested exponent tower (observed on this corpus, e.g. a "final
            # answer" quoting `2^{2^{2^{2^{2008}+2008}+2008}}`) can already
            # blow up memory/time INSIDE parse_latex_lark itself, before
            # count_ops ever runs -- hence the parse call is inside the
            # same wall-clock guard, not just the evalf below.
            n_ops = sympy.count_ops(expr)
    except Exception:
        return None
    if n_ops > _MAX_SYMBOLIC_OPS:
        return None
    return expr


@lru_cache(maxsize=50000)
def _symbolic_equal(a: str, b: str) -> bool:
    """Numeric (evalf) comparison of two parsed constant expressions -- NOT
    `sympy.simplify(a - b) == 0`, which can be extremely slow/unbounded on a
    garbled parse tree (observed multi-minute hangs on this corpus during
    development). For closed-form constants (no free symbols), evalf-based
    comparison at high precision is equivalent and bounded-time."""
    a_sym, b_sym = try_parse_symbolic(a), try_parse_symbolic(b)
    if a_sym is None or b_sym is None:
        return False
    if a_sym.free_symbols or b_sym.free_symbols:
        return False  # only compare closed-form constants, never solve for a variable
    try:
        with _time_limit(2.0):
            av = complex(a_sym.evalf(30))
            bv = complex(b_sym.evalf(30))
    except Exception:
        return False
    scale = max(1.0, abs(av), abs(bv))
    return abs(av - bv) <= 1e-9 * scale


@dataclass
class MatchResult:
    strict: Optional[bool] = None
    loose: Optional[bool] = None
    normalizer_used: Optional[str] = None


def compare_to_targets(cand_raw: Optional[str], key_targets_raw: List[str]) -> MatchResult:
    """cand_raw: extracted, un-normalized answer text.
    key_targets_raw: acceptable reference strings (already contest-resolved,
    e.g. ['512'] for AIME/AMC-value or ['C','512'] for AMC letter+value),
    un-normalized. Returns strict/loose match against ANY target."""
    if cand_raw is None or not key_targets_raw:
        return MatchResult()
    cand_norm = normalize_answer_string(cand_raw)
    target_norms = [normalize_answer_string(t) for t in key_targets_raw]
    target_norms = [t for t in target_norms if t is not None]
    if cand_norm is None or not target_norms:
        return MatchResult()

    any_target_numeric = any(_is_numeric_like(t) for t in target_norms)
    cand_norm_adj = strip_trailing_unit_if_key_bare(cand_norm, any_target_numeric)

    # STRICT: string-normalized exact match against any target
    if cand_norm_adj in target_norms:
        return MatchResult(strict=True, loose=True, normalizer_used="string")
    strict = False

    # LOOSE tier 1: numeric equivalence (tol 1e-9, exact for Fractions)
    cand_num = try_parse_numeric(cand_norm_adj)
    if cand_num is not None:
        for t in target_norms:
            tnum = try_parse_numeric(t)
            if tnum is not None:
                if abs(float(cand_num) - float(tnum)) <= 1e-9:
                    return MatchResult(strict=False, loose=True, normalizer_used="numeric")

    # LOOSE tier 2: sympy symbolic equivalence (both sides must parse)
    if try_parse_symbolic(cand_norm_adj) is not None:
        for t in target_norms:
            if _symbolic_equal(cand_norm_adj, t):
                return MatchResult(strict=False, loose=True, normalizer_used="symbolic")

    return MatchResult(strict=False, loose=False, normalizer_used=None)


# --------------------------------------------------------------------------
# 6. per-problem key resolution
# --------------------------------------------------------------------------

@dataclass
class ProblemKey:
    contest: Optional[str] = None
    key_available: bool = False
    key_targets: List[str] = field(default_factory=list)  # e.g. ['C', '512']
    amc_choice_map_available: bool = False


def build_problem_key_index(answer_keys_df, population_df) -> Dict[str, ProblemKey]:
    """problem (e.g. '1983_AIME#10') -> ProblemKey. `population_df` supplies
    one `statement` per problem for AMC choice-map parsing (input side)."""
    idx: Dict[str, ProblemKey] = {}
    stmt_by_problem = (
        population_df.drop_duplicates("problem").set_index("problem")["statement"].to_dict()
    )
    for _, row in answer_keys_df.iterrows():
        if not bool(row["is_valid"]):
            continue
        join_key = f'{row["variant"]}#{row["problem_n"]}'
        contest = row["contest"]
        alts = str(row["answer_all"]).split("|") if row["answer_all"] else [str(row["answer"])]
        alts = [a.strip() for a in alts if a.strip()]
        pk = ProblemKey(contest=contest)
        if contest == "AIME":
            pk.key_targets = list(dict.fromkeys(alts + [str(row["answer"])]))
            pk.key_available = bool(pk.key_targets)
        else:  # AMC10 / AMC12 / AMC8 -- key is a letter
            letters = [a for a in alts if re.fullmatch(r"[A-E]", a)]
            targets = list(letters)
            stmt = stmt_by_problem.get(join_key, "")
            choice_map = parse_amc_choices(stmt)
            pk.amc_choice_map_available = bool(choice_map)
            for letter in letters:
                if letter in choice_map:
                    targets.append(choice_map[letter])
            pk.key_targets = list(dict.fromkeys(targets))
            pk.key_available = bool(pk.key_targets)
        idx[join_key] = pk
    return idx
