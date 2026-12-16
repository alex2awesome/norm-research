#!/usr/bin/env python3
"""Deterministic LaTeX equality-chain checker (Math.SE V-exec, checks A1/A2/A4).

Reads ONLY answer text. Never touches accepted / score / bounty / position.

Pipeline for one answer body:
  extract_math_fragments  (reused from methods/vexec/aops/answer_match.py)
    -> split_statements    : rows of align-like environments, top-level
                             \\quad / , / ; / \\implies / \\Rightarrow separators
    -> split_relation_chain: top-level relation tokens ("=" , \\leq, <, ...)
                             giving [(lhs, rel, rhs), ...] steps
    -> parse_side          : sympy lark LaTeX backend, SIGALRM guard (5 s),
                             placeholder letters for the grammar's missing
                             Greek letters, ambiguity resolution
    -> equality_holds      : numeric test at 5 random points over the free
                             symbols (tol 1e-6 relative), real domain first,
                             then integer domain; closed-form constants via
                             evalf(30).

Every step is classified as one of
  checked_holds / checked_fails / unresolved (parsed but could not be
  evaluated: undefined functions, unevaluated Sum/Integral, all points
  singular) / unparsed (one side does not parse) / skipped (non-"=" relation,
  ellipsis, \\text, \\pm, definitions of the form <symbol> = <expr>).

Definitions: a single-"=" statement whose LHS is a bare symbol or an
undefined-function application (f(x) = ..., a_n = ..., I(s) = ...) is a
DEFINITION, not an identity claim; it is recorded (n_definitions) and not
checked. Chains (>= 2 "=" at top level) are always treated as claims.
"""
from __future__ import annotations

import random
import re
import signal
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import sympy
from lark import Tree
from sympy.core.function import AppliedUndef
from sympy.parsing.latex import parse_latex_lark
from sympy.utilities.exceptions import SymPyDeprecationWarning

warnings.filterwarnings("ignore", category=SymPyDeprecationWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

PARSE_TIMEOUT_S = 5.0
N_RANDOM_POINTS = 5
REL_TOL = 1e-6
MIN_VALID_POINTS = 3
MAX_SIDE_CHARS = 400
MAX_OPS = 200


class _Timeout(Exception):
    pass


@contextmanager
def time_limit(seconds: float):
    """SIGALRM wall-clock guard (main thread of the process). Ported from
    methods/vexec/aops/answer_match.py:_time_limit."""
    def _handler(signum, frame):
        raise _Timeout()
    old = signal.signal(signal.SIGALRM, _handler)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


# --------------------------------------------------------------------------
# 1. fragment extraction (display + inline) -- answer body only
# --------------------------------------------------------------------------

_DISPLAY_PATTERNS = [
    re.compile(r"\$\$(.*?)\$\$", re.S),
    re.compile(r"\\\[(.*?)\\\]", re.S),
    re.compile(r"\\begin\{(align\*?|equation\*?|eqnarray\*?|gather\*?|multline\*?|alignat\*?|flalign\*?|displaymath|math)\}(.*?)\\end\{\1\}", re.S),
]
_INLINE_PATTERNS = [
    re.compile(r"\\\((.*?)\\\)", re.S),
    re.compile(r"(?<![\$\\])\$(?!\$)(.*?)(?<!\\)\$(?!\$)", re.S),
]


def extract_math_fragments(text: str) -> List[Tuple[int, str, bool]]:
    """[(pos, content, is_display)] left-to-right; display envs blanked before
    inline scanning (same scheme as aops/answer_match.extract_math_fragments)."""
    s = text or ""
    working = list(s)
    frags: List[Tuple[int, str, bool]] = []

    def cur():
        return "".join(working)

    for pat in _DISPLAY_PATTERNS:
        for m in pat.finditer(cur()):
            content = m.group(m.lastindex)
            frags.append((m.start(), content, True))
            for i in range(m.start(), m.end()):
                working[i] = " "
    for pat in _INLINE_PATTERNS:
        for m in pat.finditer(cur()):
            frags.append((m.start(), m.group(1), False))
            for i in range(m.start(), m.end()):
                working[i] = " "
    frags.sort(key=lambda t: t[0])
    return [(p, f, d) for p, f, d in frags if f.strip()]


def strip_question_prefix(text: str) -> str:
    """Population text is 'QUESTION: <title>\\n\\nANSWER:\\n<body>' -- keep the body."""
    s = text or ""
    m = re.search(r"\nANSWER:\n", s)
    return s[m.end():] if m else s


# --------------------------------------------------------------------------
# 2. A2: balance checks over the raw body
# --------------------------------------------------------------------------

_ESCAPED_BRACE_RE = re.compile(r"\\[{}]")
_ENV_RE = re.compile(r"\\begin\{([a-zA-Z*]+)\}|\\end\{([a-zA-Z*]+)\}")


def balance_report(body: str) -> Dict[str, object]:
    s = body or ""
    stripped = _ESCAPED_BRACE_RE.sub("", s)
    depth, brace_ok = 0, True
    for ch in stripped:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                brace_ok = False
                break
    if depth != 0:
        brace_ok = False
    stack, env_ok = [], True
    for m in _ENV_RE.finditer(s):
        b, e = m.group(1), m.group(2)
        if b:
            stack.append(b)
        else:
            if not stack or stack[-1] != e:
                env_ok = False
                break
            stack.pop()
    if stack:
        env_ok = False
    n_left = len(re.findall(r"\\left\b", s))
    n_right = len(re.findall(r"\\right\b", s))
    lr_ok = n_left == n_right
    # display delimiters: $$ even; \[ matched with \]
    dd_ok = (s.count("$$") % 2 == 0) and (len(re.findall(r"\\\[", s)) == len(re.findall(r"\\\]", s)))
    # inline $ parity (after removing $$ and escaped \$)
    s1 = s.replace("$$", "").replace("\\$", "")
    inline_ok = (s1.count("$") % 2 == 0)
    return {
        "braces_balanced": brace_ok,
        "envs_balanced": env_ok,
        "left_right_balanced": lr_ok,
        "display_delims_balanced": dd_ok,
        "inline_dollars_balanced": inline_ok,
        "latex_balanced": bool(brace_ok and env_ok and lr_ok and dd_ok and inline_ok),
        "n_envs": len(re.findall(r"\\begin\{", s)),
        "n_left_right": n_left + n_right,
    }


# --------------------------------------------------------------------------
# 3. statement + chain splitting
# --------------------------------------------------------------------------

_SKIP_TOKENS = re.compile(
    r"\\(?:text|mbox|hbox|textrm|textbf|textit|operatorname|mathbb|mathcal|mathfrak|mathscr|mathbf|boldsymbol|"
    r"vec|hat|tilde|bar|dot|ddot|widehat|widetilde|overline|underline|underbrace|overbrace|"
    r"cdots|ldots|dots|dotsb|dotsc|vdots|ddots|pm|mp|pmod|bmod|mod|equiv|cases|substack|"
    r"partial|nabla|Re|Im|forall|exists|in|notin|subset|subseteq|supset|cup|cap|setminus|emptyset|varnothing|"
    r"circ|oplus|otimes|langle|rangle|lVert|rVert|Vert|infty|choose|atop|stackrel|overset|underset|xrightarrow|"
    r"binom|det|dim|ker|deg|gcd|lcm|max|min|sup|inf|arg|hom|Pr|E|Var|Cov|mathrm|mathit|mathsf|mathtt|"
    r"neg|lnot|land|lor|wedge|vee|top|bot|vdash|models|perp|parallel|angle|triangle|square|"
    r"prime|dagger|ast|star|bullet|because|therefore|ni|owns|mid|nmid|divides|sqcup|sqcap|amalg|"
    r"lfloor|rfloor|lceil|rceil|left|right|big|Big|bigg|Bigg|bigl|bigr|Bigl|Bigr|biggl|biggr|Biggl|Biggr)\b"
)
# tokens that are fine to leave for the parser are NOT listed above; the
# list is applied AFTER normalisation (which rewrites the supported ones),
# so anything still present here means "this side is not an expression".
_ALLOWED_AFTER_NORM = {"lfloor", "rfloor", "lceil", "rceil", "binom", "max", "min", "infty", "mathrm", "det"}

_SEP_ARROWS = re.compile(
    r"\\(?:implies|Rightarrow|Longrightarrow|Leftrightarrow|Longleftrightarrow|iff|Leftarrow|longrightarrow|rightarrow|to|mapsto|therefore|hence|so|Longleftarrow)\b"
)

_REL_TOKEN = re.compile(
    r"(?<![<>=!:])=(?![=<>])|\\(?:leq|le|geq|ge|neq|ne|approx|equiv|sim|simeq|cong|propto|ll|gg|leqslant|geqslant|lt|gt|not)\b|<=|>=|(?<![-<>])<(?![-<>=])|(?<![-<>])>(?![<>=])|:="
)

_BRACKET_OPEN = {"{": "}", "(": ")", "[": "]"}
_BRACKET_CLOSE = {"}", ")", "]"}


def _top_level_split(s: str, sep_regex: re.Pattern, keep_sep: bool = False) -> List[str]:
    """Split s at matches of sep_regex occurring at bracket depth 0
    ({}, (), [] -- \\{ \\} counted as brackets too)."""
    out, buf, depth, i = [], [], 0, 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch == "\\" and i + 1 < n and s[i + 1] in "{}":
            depth += 1 if s[i + 1] == "{" else -1
            buf.append(s[i:i + 2]); i += 2; continue
        if ch in _BRACKET_OPEN:
            depth += 1; buf.append(ch); i += 1; continue
        if ch in _BRACKET_CLOSE:
            depth -= 1; buf.append(ch); i += 1; continue
        if depth == 0:
            m = sep_regex.match(s, i)
            if m and m.end() > i:
                out.append("".join(buf)); buf = []
                if keep_sep:
                    out.append(m.group(0))
                i = m.end(); continue
        buf.append(ch); i += 1
    out.append("".join(buf))
    return out


_ALIGN_ENV_RE = re.compile(r"\\(?:begin|end)\{(?:aligned|alignedat|gathered|split|array|align\*?|alignat\*?|eqnarray\*?|gather\*?|multline\*?|flalign\*?|cases|matrix|pmatrix|bmatrix|vmatrix|Vmatrix|smallmatrix)\}(?:\{[^{}]*\})?")


def split_statements(fragment: str) -> List[str]:
    """One math fragment -> list of candidate statement strings, each of
    which may contain a relation chain. Align-style rows that start with a
    relation continue the previous row's chain."""
    s = fragment
    s = re.sub(r"\\(?:tag|label)\*?\{[^{}]*\}", " ", s)
    s = re.sub(r"\\(?:nonumber|notag|displaystyle|textstyle|scriptstyle|allowbreak|noalign\{[^{}]*\})", " ", s)
    if re.search(r"\\begin\{(?:cases|matrix|pmatrix|bmatrix|vmatrix|Vmatrix|smallmatrix|array)\}", s):
        return []
    s = _ALIGN_ENV_RE.sub(" ", s)
    s = s.replace("\\hline", " ")
    # \quad/\qquad become separators BEFORE the other spacing macros (\, \; ...)
    # are removed -- otherwise the comma inside "\," is mistaken for a
    # top-level list separator (observed on "\int_0^1 x^2 \, dx").
    s = re.sub(r"\\q?quad\b", " ;; ", s)
    s = _SPACING_RE.sub(" ", s)
    # rows
    rows = [r for r in re.split(r"\\\\(?:\[[^\]]*\])?|\\cr\b|\\newline\b", s)]
    stmts: List[str] = []
    for r in rows:
        r = r.replace("&", " ").strip()
        if not r:
            continue
        if stmts and re.match(r"^\s*(?:=|\\(?:leq|le|geq|ge|neq|ne|approx|equiv|sim|simeq|cong)\b|<|>|\\quad|\\qquad)", r) and _REL_TOKEN.match(r.lstrip().lstrip("\\quad").lstrip()):
            stmts[-1] = stmts[-1] + " " + r
        elif stmts and re.match(r"^\s*(?:=|\\(?:leq|le|geq|ge|neq|ne|approx|equiv)\b|<=|>=|<|>)", r):
            stmts[-1] = stmts[-1] + " " + r
        else:
            stmts.append(r)
    out: List[str] = []
    for st in stmts:
        # arrows split a statement into independent claims
        parts = _top_level_split(st, _SEP_ARROWS)
        for p in parts:
            # ";;" (from \quad) and ";" act as separators; then top-level ","
            for q in _top_level_split(p, re.compile(r";;|;")):
                pieces = _top_level_split(q, re.compile(r","))
                pieces = [x.strip(" .") for x in pieces]
                # if splitting at commas destroys the only '=', keep the whole
                if any("=" in x for x in pieces):
                    out.extend([x for x in pieces if x])
                elif q.strip():
                    out.append(q.strip(" ."))
    return [x for x in out if x]


def split_relation_chain(stmt: str) -> List[str]:
    """['A', '=', 'B', '\\leq', 'C', ...] with relation tokens at odd indices."""
    toks = _top_level_split(stmt, _REL_TOKEN, keep_sep=True)
    return [t.strip() for t in toks]


# --------------------------------------------------------------------------
# 4. normalisation + parsing (lark backend)
# --------------------------------------------------------------------------

# grammar-unsupported greek letters -> placeholder single letters, restored
# to Symbol(name) after parsing (the AoPS \\pi trick, generalised).
_MISSING_GREEK = ["pi", "sigma", "Gamma", "Delta", "Theta", "Lambda", "Xi", "Pi", "Sigma",
                  "Upsilon", "Phi", "Psi", "Omega", "iota"]
_PLACEHOLDER_POOL = list("ZQWJVXYUKHBGD")  # single letters; chosen per fragment among unused ones

_SPACING_RE = re.compile(r"\\(?:,|;|:|!| |quad|qquad|space|thinspace|enspace|hspace\*?\{[^{}]*\}|phantom\{[^{}]*\}|vphantom\{[^{}]*\}|hphantom\{[^{}]*\}|smash\{[^{}]*\}|mkern[^ ]*|kern[^ ]*)|~")
_SIZE_RE = re.compile(r"\\(?:left|right|middle|big|Big|bigg|Bigg|bigl|bigr|Bigl|Bigr|biggl|biggr|Biggl|Biggr|bigm|Bigm)\b\.?")
_FUNC_POW_PAREN_RE = re.compile(r"\\(ln|log|sin|cos|tan|sec|csc|cot|sinh|cosh|tanh|arcsin|arccos|arctan)\^(\{[^{}]+\}|\d)\s*\(([^()]*)\)")


class Normalized:
    __slots__ = ("text", "placeholders", "has_euler", "has_imag", "skip_reason")

    def __init__(self, text, placeholders, has_euler, has_imag, skip_reason=None):
        self.text = text
        self.placeholders = placeholders
        self.has_euler = has_euler
        self.has_imag = has_imag
        self.skip_reason = skip_reason


def normalize_statement(stmt: str) -> Normalized:
    """Fragment-level rewrite applied BEFORE relation splitting so both sides
    share the same placeholder map."""
    s = stmt
    s = s.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac").replace(r"\cfrac", r"\frac")
    s = s.replace(r"\dbinom", r"\binom").replace(r"\tbinom", r"\binom")
    s = re.sub(r"\\mathrm\{d\}", "d", s)
    s = re.sub(r"\\mathrm\{e\}", "e", s)
    s = re.sub(r"\\mathrm\{i\}", "i", s)
    s = re.sub(r"\\operatorname\{(sin|cos|tan|sec|csc|cot|sinh|cosh|tanh|arcsin|arccos|arctan|ln|log|exp|min|max)\}", r"\\\1", s)
    s = re.sub(r"\\(?:sqrt)(\d)", r"\\sqrt{\1}", s)
    s = re.sub(r"\\(?:cdot|times)\b", "*", s)
    s = re.sub(r"\\div\b", "/", s)
    s = _SIZE_RE.sub("", s)
    s = _SPACING_RE.sub(" ", s)
    s = s.replace(r"\lvert", "|").replace(r"\rvert", "|").replace(r"\vert", "|")
    s = _FUNC_POW_PAREN_RE.sub(r"(\\\1(\3))^\2", s)
    s = re.sub(r"\\(ln|log)\^(\{[^{}]+\}|\d)\s*([a-zA-Z])", r"(\\\1 \3)^\2", s)
    s = re.sub(r"\\(exp)\b", r"\\exp", s)
    s = re.sub(r"\{\}", "", s)
    s = re.sub(r"\\!", "", s)
    s = s.replace("\n", " ")
    skip = None
    if re.search(r"\\(?:cdots|ldots|dots|dotsb|dotsc|vdots|ddots)\b|\.\.\.", s):
        skip = "ellipsis"
    elif re.search(r"\\(?:text|mbox|hbox|textrm|textbf|textit)\b", s):
        skip = "text"
    elif re.search(r"\\(?:pm|mp)\b", s):
        skip = "plusminus"
    elif re.search(r"\\(?:pmod|bmod|mod|equiv)\b", s):
        skip = "modular"
    elif re.search(r"\\(?:mathbb|mathcal|mathfrak|mathscr|in|notin|subset|subseteq|cup|cap|setminus|emptyset|forall|exists)\b", s):
        skip = "set_or_logic"
    # placeholders for missing greek
    placeholders: Dict[str, str] = {}
    pool = [c for c in _PLACEHOLDER_POOL if not re.search(r"(?<![A-Za-z\\])" + c + r"(?![A-Za-z])", s)]
    for g in _MISSING_GREEK:
        pat = re.compile(r"\\" + g + r"(?![A-Za-z])")
        if pat.search(s):
            if not pool:
                skip = skip or "no_placeholder_letter"
                break
            letter = pool.pop(0)
            placeholders[letter] = g
            s = pat.sub(letter, s)
    # Euler's number: an "e" immediately raised to a power, outside any
    # \command name (the lark grammar reads adjacent letters as a product, so
    # "Re^{x}" is R * e^x and must trigger too).
    s_nocmd = re.sub(r"\\[A-Za-z]+", " ", s)
    has_euler = bool(re.search(r"(?<!\\)e\s*\^", s_nocmd)) or bool(re.search(r"\\exp\b", s))
    # imaginary unit: a standalone "i" that is never used as an index
    # (no "_i", "_{i", "{i=", "i \in", "i<", "i,j") anywhere in the statement.
    stmt_nocmd = re.sub(r"\\[A-Za-z]+", " ", stmt)
    standalone_i = re.search(r"(?<![A-Za-z_{])i(?![A-Za-z])", stmt_nocmd) is not None
    index_i = re.search(r"_\{?\s*i\b|\{\s*i\s*=|(?<![A-Za-z\\])i\s*\\(?:in|le|leq|ne|neq|to|geq|ge)\b|(?<![A-Za-z\\])i\s*[<>]|\bi\s*,\s*j\b", stmt) is not None
    has_imag = (standalone_i and not index_i) or ("\\sqrt{-1}" in stmt)
    return Normalized(s, placeholders, has_euler, has_imag, skip)


_FUNC_LETTERS = set("fghpquvwFGHUVWPQLTSRDJKMNIEABCXYZ") | {"phi", "varphi", "psi", "Phi", "Psi"}


def _ambig_score(expr) -> Tuple[int, int, int]:
    undef_nonfunc = 0
    funcletter_syms = 0
    arg_size = 0
    try:
        for a in expr.atoms(AppliedUndef):
            if str(a.func).rstrip("'") not in _FUNC_LETTERS:
                undef_nonfunc += 1
        for sy in expr.free_symbols:
            base = str(sy).rstrip("'")
            if base in _FUNC_LETTERS and base in ("f", "g", "h", "phi", "varphi", "psi"):
                funcletter_syms += 1
        for f in expr.atoms(sympy.Function):
            if isinstance(f, AppliedUndef):
                continue
            for a in f.args:
                arg_size += 1 + sympy.count_ops(a)
    except Exception:
        return (99, 99, 10 ** 6)
    return (undef_nonfunc, funcletter_syms, arg_size)


def _resolve_ambig(r):
    if isinstance(r, Tree):
        if r.data != "_ambig":
            return None
        cands = [_resolve_ambig(c) for c in r.children]
        cands = [c for c in cands if c is not None]
        if not cands:
            return None
        return min(cands, key=_ambig_score)
    if isinstance(r, sympy.Basic):
        return r
    return None


def _restore(expr, norm: Normalized):
    subs = {}
    for letter, g in norm.placeholders.items():
        if g == "pi":
            subs[sympy.Symbol(letter)] = sympy.pi
        else:
            subs[sympy.Symbol(letter)] = sympy.Symbol(g)
    if norm.has_euler:
        subs[sympy.Symbol("e")] = sympy.E
    if norm.has_imag:
        subs[sympy.Symbol("i")] = sympy.I
    if subs:
        expr = expr.subs(subs, simultaneous=True)
    # \Gamma(x) placeholder used as an undefined function -> gamma
    for letter, g in norm.placeholders.items():
        if g == "Gamma":
            for a in list(expr.atoms(AppliedUndef)):
                if str(a.func) == letter and len(a.args) == 1:
                    expr = expr.subs(a, sympy.gamma(a.args[0]))
    return expr


@lru_cache(maxsize=100000)
def _parse_cached(side: str, ph_key: Tuple[Tuple[str, str], ...], has_euler: bool, has_imag: bool):
    norm = Normalized(side, dict(ph_key), has_euler, has_imag)
    try:
        with time_limit(PARSE_TIMEOUT_S):
            r = parse_latex_lark(side)
            expr = _resolve_ambig(r)
            if expr is None or not isinstance(expr, sympy.Expr):
                return None, "nonexpr"
            if sympy.count_ops(expr) > MAX_OPS:
                return None, "too_large"
            expr = _restore(expr, norm)
            return expr, None
    except _Timeout:
        return None, "timeout"
    except Exception:
        return None, "parse_error"


def parse_side(side: str, norm: Normalized):
    """(expr or None, failure reason or None)."""
    t = side.strip().strip(".,;:")
    if not t:
        return None, "empty"
    if len(t) > MAX_SIDE_CHARS:
        return None, "too_long"
    if "\\" in t:
        leftovers = set(re.findall(r"\\([A-Za-z]+)", t))
        supported = {"frac", "sqrt", "sin", "cos", "tan", "sec", "csc", "cot", "sinh", "cosh", "tanh",
                     "arcsin", "arccos", "arctan", "ln", "log", "exp", "sum", "prod", "int", "lim", "to",
                     "infty", "binom", "lfloor", "rfloor", "lceil", "rceil", "max", "min",
                     "alpha", "beta", "gamma", "delta", "epsilon", "varepsilon", "zeta", "eta", "theta",
                     "vartheta", "kappa", "lambda", "mu", "nu", "xi", "rho", "tau", "upsilon", "phi",
                     "varphi", "chi", "psi", "omega", "det", "cdot", "times", "div", "mathit"}
        if leftovers - supported:
            return None, "unsupported_cmd"
    return _parse_cached(t, tuple(sorted(norm.placeholders.items())), norm.has_euler, norm.has_imag)


# --------------------------------------------------------------------------
# 5. equality test
# --------------------------------------------------------------------------

_UNEVAL = (sympy.Sum, sympy.Product, sympy.Integral, sympy.Limit, sympy.Derivative)


def _finalize(expr):
    """doit() for Sum/Product/Integral/Limit/Derivative under the guard."""
    if expr.has(*_UNEVAL):
        try:
            with time_limit(PARSE_TIMEOUT_S):
                expr = expr.doit()
        except Exception:
            return None
        if expr.has(*_UNEVAL):
            return None
    if expr.atoms(AppliedUndef):
        return None
    return expr


def _is_definition_lhs(expr) -> bool:
    if isinstance(expr, sympy.Symbol):
        return True
    if isinstance(expr, AppliedUndef):
        return True
    if isinstance(expr, sympy.Derivative):
        return True
    return False


def _eval_at(expr, point: Dict) -> Optional[complex]:
    try:
        v = expr.evalf(25, subs=point)
        if v.has(sympy.zoo, sympy.nan, sympy.oo, -sympy.oo) or not v.is_number:
            return None
        c = complex(v)
        if c != c or abs(c) == float("inf"):
            return None
        return c
    except Exception:
        return None


def _sample_point(syms, rng, domain):
    pt = {}
    for s in syms:
        if domain == "real":          # mixed sign, away from 0
            v = rng.uniform(0.3, 2.7) * rng.choice((-1, 1))
            pt[s] = sympy.Float(v, 30)
        elif domain == "int":         # mixed-sign integers
            pt[s] = sympy.Integer(rng.randint(2, 9) * rng.choice((-1, 1)))
        elif domain == "pos_real":
            pt[s] = sympy.Float(rng.uniform(0.3, 2.7), 30)
        else:                          # pos_int
            pt[s] = sympy.Integer(rng.randint(2, 9))
    return pt


def numeric_equal(a, b, seed: int = 0) -> Optional[str]:
    """Returns 'holds' (mixed-sign real or mixed-sign integer domain),
    'holds_positive_only' (only on positive reals / positive integers),
    'fails', or None (unresolved). Infinite constants compare by sign."""
    fa = _finalize(a)
    fb = _finalize(b)
    if fa is None or fb is None:
        return None
    syms = sorted(fa.free_symbols | fb.free_symbols, key=str)
    try:
        with time_limit(PARSE_TIMEOUT_S):
            if not syms:
                if fa.has(sympy.oo, -sympy.oo, sympy.zoo) or fb.has(sympy.oo, -sympy.oo, sympy.zoo):
                    ea, eb = fa.evalf(30), fb.evalf(30)
                    return "holds" if (ea == eb and ea.is_infinite) else "fails"
                va = complex(fa.evalf(30)); vb = complex(fb.evalf(30))
                scale = max(1.0, abs(va), abs(vb))
                return "holds" if abs(va - vb) <= REL_TOL * scale else "fails"
            rng = random.Random(seed)
            any_valid_domain = False
            for domain in ("real", "int", "pos_real", "pos_int"):
                n_valid, n_ok = 0, 0
                for _ in range(N_RANDOM_POINTS):
                    pt = _sample_point(syms, rng, domain)
                    va = _eval_at(fa, pt); vb = _eval_at(fb, pt)
                    if va is None or vb is None:
                        continue
                    n_valid += 1
                    scale = max(1.0, abs(va), abs(vb))
                    if abs(va - vb) <= REL_TOL * scale:
                        n_ok += 1
                if n_valid >= MIN_VALID_POINTS:
                    any_valid_domain = True
                    if n_ok == n_valid:
                        return "holds" if domain in ("real", "int") else "holds_positive_only"
            return "fails" if any_valid_domain else None
    except Exception:
        return None


# --------------------------------------------------------------------------
# 6. per-answer driver (A1 + A4)
# --------------------------------------------------------------------------

@dataclass
class StepRecord:
    lhs: str
    rhs: str
    status: str            # checked_holds / checked_fails / unresolved / unparsed / skipped / definition
    reason: Optional[str] = None
    in_chain: bool = False
    is_display: bool = False
    constant: bool = False  # both sides closed-form constants (pure arithmetic identity)


@dataclass
class AnswerReport:
    n_fragments: int = 0
    n_statements_with_relation: int = 0
    n_equalities: int = 0          # "=" steps seen at top level (SURFACE)
    n_chain_equalities: int = 0
    n_definitions: int = 0
    n_ambiguous_equations: int = 0   # single "symbolic = constant" or disjoint-symbol steps that FAIL (equations to solve, not identity errors)
    n_skipped: int = 0
    n_unparsed: int = 0
    n_unresolved: int = 0
    n_checked: int = 0
    n_holds: int = 0
    n_holds_positive_only: int = 0   # counted inside n_checked but NOT inside n_holds
    n_fails: int = 0
    n_chain_checked: int = 0
    n_chain_holds: int = 0
    n_const_checked: int = 0
    n_const_holds: int = 0
    n_numeric_claims: int = 0
    n_numeric_claims_checked: int = 0
    n_numeric_claims_hold: int = 0
    steps: List[StepRecord] = field(default_factory=list)
    numeric_claims: List[Tuple[str, str, str, Optional[bool]]] = field(default_factory=list)


_NUM_CONST_RE = re.compile(r"^[+-]?\d+(?:\.\d+)?$|^[+-]?\\frac\{\d+\}\{\d+\}$|^[+-]?\d+/\d+$")


def analyze_answer(body: str, seed: int = 0, keep_steps: bool = True) -> AnswerReport:
    rep = AnswerReport()
    frags = extract_math_fragments(body)
    rep.n_fragments = len(frags)
    prior_equations: List[Tuple[object, object]] = []  # (lhs_expr, rhs_expr) for A4
    for _pos, frag, is_display in frags:
        for stmt in split_statements(frag):
            toks = split_relation_chain(stmt)
            if len(toks) < 3:
                continue
            rep.n_statements_with_relation += 1
            n_eq = sum(1 for t in toks[1::2] if t == "=")
            in_chain = n_eq >= 2
            rep.n_equalities += n_eq
            rep.n_chain_equalities += n_eq if in_chain else 0
            norm = normalize_statement(stmt)
            # re-split after normalisation so sides carry the placeholders
            toks_n = split_relation_chain(norm.text)
            if len(toks_n) != len(toks):
                toks_n = None
            sides = toks_n[0::2] if toks_n else None
            rels = toks_n[1::2] if toks_n else None
            if norm.skip_reason or sides is None:
                rep.n_skipped += n_eq
                if keep_steps:
                    rep.steps.append(StepRecord(stmt[:200], "", "skipped", norm.skip_reason or "resplit_mismatch", in_chain, is_display))
                continue
            parsed = [parse_side(sd, norm) for sd in sides]
            # A4 bookkeeping: single "symbol = numeric constant" claims
            if n_eq == 1 and len(sides) == 2 and rels[0] == "=":
                l_expr, _ = parsed[0]
                r_txt = sides[1].strip()
                if isinstance(l_expr, sympy.Symbol) and _NUM_CONST_RE.match(r_txt.replace(" ", "")):
                    r_expr, _ = parsed[1]
                    rep.n_numeric_claims += 1
                    verdict = None
                    if r_expr is not None:
                        # nearest preceding equation whose free symbols == {symbol}
                        for pl, pr in reversed(prior_equations):
                            fs = pl.free_symbols | pr.free_symbols
                            if fs == {l_expr}:
                                try:
                                    with time_limit(PARSE_TIMEOUT_S):
                                        va = _eval_at(pl, {l_expr: r_expr}); vb = _eval_at(pr, {l_expr: r_expr})
                                except Exception:
                                    va = vb = None
                                if va is not None and vb is not None:
                                    scale = max(1.0, abs(va), abs(vb))
                                    verdict = abs(va - vb) <= REL_TOL * scale
                                    break
                    if verdict is not None:
                        rep.n_numeric_claims_checked += 1
                        rep.n_numeric_claims_hold += int(verdict)
                    rep.numeric_claims.append((str(l_expr), r_txt, "checked" if verdict is not None else "no_prior_equation", verdict))
            for k, rel in enumerate(rels):
                if rel != "=":
                    continue
                le, lr = parsed[k]
                re_, rr = parsed[k + 1]
                if le is None or re_ is None:
                    rep.n_unparsed += 1
                    if keep_steps:
                        rep.steps.append(StepRecord(sides[k][:200], sides[k + 1][:200], "unparsed", lr or rr, in_chain, is_display))
                    continue
                if not in_chain and _is_definition_lhs(le):
                    rep.n_definitions += 1
                    if keep_steps:
                        rep.steps.append(StepRecord(sides[k][:200], sides[k + 1][:200], "definition", None, in_chain, is_display))
                    # a definition x = <expr in other symbols> is still an equation usable for A4? no: only claims
                    continue
                # equations with free symbols on both sides are remembered for A4
                if le.free_symbols or re_.free_symbols:
                    prior_equations.append((le, re_))
                res = numeric_equal(le, re_, seed=seed + k)
                const = not (le.free_symbols or re_.free_symbols)
                lf, rf = le.free_symbols, re_.free_symbols
                # An "=" that FAILS but has the shape of an equation-to-solve
                # (one side a pure constant, the other symbolic; or disjoint
                # symbol sets, e.g. "1000 = a+b+c" or "y = 2x+1") is not
                # evidence of an error: it is bucketed separately. A HOLD on
                # the same shape (e.g. sin^2 x + cos^2 x = 1) is still counted
                # -- this asymmetry is deliberate and reported.
                equation_shape = (bool(lf) != bool(rf)) or (lf and rf and not (lf & rf))
                if res is None:
                    rep.n_unresolved += 1
                    st = "unresolved"
                elif res == "fails" and equation_shape:
                    rep.n_ambiguous_equations += 1
                    st = "ambiguous_equation"
                else:
                    rep.n_checked += 1
                    if in_chain:
                        rep.n_chain_checked += 1
                    if const:
                        rep.n_const_checked += 1
                    if res == "holds":
                        rep.n_holds += 1
                        st = "checked_holds"
                        if in_chain:
                            rep.n_chain_holds += 1
                        if const:
                            rep.n_const_holds += 1
                    elif res == "holds_positive_only":
                        rep.n_holds_positive_only += 1
                        st = "holds_positive_only"
                    else:
                        rep.n_fails += 1
                        st = "checked_fails"
                if keep_steps:
                    rep.steps.append(StepRecord(sides[k][:200], sides[k + 1][:200], st, None, in_chain, is_display, const))
    return rep


# --------------------------------------------------------------------------
# 7. final-answer equivalence with free symbols (A3 helper)
# --------------------------------------------------------------------------

def expressions_equivalent(a_raw: str, b_raw: str, seed: int = 0) -> Optional[bool]:
    """Both strings parse (after normalisation) and agree numerically at
    random points over their (identical) free-symbol sets; None if either
    side does not parse / cannot be evaluated."""
    if a_raw is None or b_raw is None:
        return None
    stmt = f"{a_raw} = {b_raw}"
    norm = normalize_statement(stmt)
    if norm.skip_reason:
        return None
    toks = split_relation_chain(norm.text)
    if len(toks) != 3 or toks[1] != "=":
        return None
    ea, _ = parse_side(toks[0], norm)
    eb, _ = parse_side(toks[2], norm)
    if ea is None or eb is None:
        return None
    fa, fb = _finalize(ea), _finalize(eb)
    if fa is None or fb is None:
        return None
    if fa.free_symbols != fb.free_symbols:
        return False
    r = numeric_equal(fa, fb, seed=seed)
    if r is None:
        return None
    return r in ("holds", "holds_positive_only")
