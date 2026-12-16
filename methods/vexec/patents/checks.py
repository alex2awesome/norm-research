#!/usr/bin/env python3
"""Deterministic V-exec claim-structure checks for the patents claim-level
cell ("patents_verdict (claim-fell)": label = whether a claim fell/was
rejected during examination).

Every function here reads ONLY:
  - a claim's own `element` text (the claim as filed, i.e. the operative
    claim language itself), and
  - the SAME application's OTHER claims' `element` text + `claim_num`
    (i.e. facts about the application's own claim set, as filed).

Nothing here ever reads `rejection_type` (~label, alone-AUC .988 per
build_patents_v3_claimonly.py), `n_disclose`/`gold_disclose`/`n_refs`
(the examiner's cited-reference disclosure bookkeeping -- outcome side),
`label`/`fell` (the target), or the claim's own `claim_num` AS A MODEL
FEATURE (patents_verdict_layer1.py's own "special_rule" flags the printed
claim ordinal as driving ~70-85% of an otherwise-unrelated dense AUC on
this exact cell -- claim_num is used ONLY to test §112(d) precedence and
to key corpus lookups, never emitted as a feature value).

Per the reviewers' definition: a V-exec check is a
deterministic PROCEDURE that certifies a STATED property; a text
statistic (regex presence/count) is SURFACE, not EXEC. Below, functions
that only extract/count are SURFACE; functions that resolve a formal
claim-drafting rule against the application's own claim set are EXEC.

IMPORTANT DATA-COMPLETENESS CAVEAT (see notes/2026-09-10__vexec_patents.md):
`patents_option3_claims_slim.jsonl` contains a SAMPLED subset of each
application's claims (mean 2.79 claims/app; typical filed applications
run 15-25+ claims), not the complete filed claim set. Every check below
that needs to look up ANOTHER claim of the same application (dependency
target existence, category compatibility, antecedent chain, multiple-
on-multiple, contiguous numbering) is therefore corpus-coverage-limited
by construction, NOT just by claim content -- a referenced claim number
being "missing from corpus" usually means "not sampled into this file",
not "does not exist in the real application". Every such check reports
NaN (undetermined) rather than False when the needed corpus lookup is
unavailable, and coverage is reported explicitly per column.
"""
import re

# --------------------------------------------------------------------------
# (a) dependency extraction: is this claim dependent, on which claim
# number(s), and is it a multiple-dependent claim?
# --------------------------------------------------------------------------

_CONNECTOR = (
    r"(?:of|according\s+to|as\s+in|as\s+claimed\s+in|as\s+set\s+forth\s+in|set\s+forth\s+in|"
    r"as\s+recited\s+in|as\s+defined\s+in|as\s+described\s+in|in\s+accordance\s+with|claimed\s+in|per)"
)

_OMNIBUS_RE = re.compile(
    _CONNECTOR + r"\s+(?:any\s+(?:one\s+)?of\s+)?(?:the\s+)?preceding\s+claims?\b", re.I
)

_TRIGGER_RE = re.compile(
    _CONNECTOR + r"\s+(?:any\s+(?:one\s+)?of\s+)?(?:the\s+)?claims?\b", re.I
)

_NUMLIST_RE = re.compile(r"\s*((?:\d+\s*(?:[-–—]|to|,|and|or)\s*)*\d+)")

_RANGE_RE = re.compile(r"(\d+)\s*(?:[-–—]|to)\s*(\d+)")
_SINGLE_RE = re.compile(r"^(\d+)$")

MAX_RANGE_SPAN = 300  # sanity guard against a runaway range parse


def parse_claim_number_list(s):
    """Parse a claim-number reference tail ("1 - 8", "1, 2, or 3", "41 or 42")
    into a sorted list of distinct claim numbers. Deterministic, no model
    involved -- a pure string-parsing utility."""
    s = s.strip()
    if not s:
        return []
    full_range = _RANGE_RE.fullmatch(s)
    if full_range:
        a, b = int(full_range.group(1)), int(full_range.group(2))
        if a <= b and (b - a) <= MAX_RANGE_SPAN:
            return list(range(a, b + 1))
        return sorted({a, b})
    nums = set()
    for part in re.split(r",|\band\b|\bor\b", s, flags=re.I):
        part = part.strip()
        if not part:
            continue
        rm = _RANGE_RE.fullmatch(part)
        if rm:
            a, b = int(rm.group(1)), int(rm.group(2))
            if a <= b and (b - a) <= MAX_RANGE_SPAN:
                nums.update(range(a, b + 1))
            else:
                nums.update((a, b))
            continue
        sm = _SINGLE_RE.fullmatch(part)
        if sm:
            nums.add(int(sm.group(1)))
    return sorted(nums)


def extract_dependency(element, claim_num):
    """Returns {is_dependent, is_omnibus, dep_targets (sorted list[int]),
    is_multiple}. `dep_targets` for an omnibus reference ("... any of the
    preceding claims") is expanded to range(1, claim_num) by convention
    (documented choice -- an omnibus reference is, by definition, to every
    earlier claim); for claim_num<=1 this yields an empty (pathological /
    malformed) list."""
    out = {"is_dependent": False, "is_omnibus": False, "dep_targets": [], "is_multiple": False}
    om = _OMNIBUS_RE.search(element)
    if om:
        out["is_dependent"] = True
        out["is_omnibus"] = True
        targets = list(range(1, claim_num)) if claim_num and claim_num > 1 else []
        out["dep_targets"] = targets
        out["is_multiple"] = len(targets) > 1
        return out
    m = _TRIGGER_RE.search(element)
    if not m:
        return out
    tail = element[m.end(): m.end() + 120]
    nm = _NUMLIST_RE.match(tail)
    if not nm:
        return out
    nums = parse_claim_number_list(nm.group(1))
    if not nums:
        return out
    out["is_dependent"] = True
    out["dep_targets"] = nums
    out["is_multiple"] = len(nums) > 1
    return out


# --------------------------------------------------------------------------
# (b) preamble noun / statutory-category bucket, for the "compatible
# statutory category" half of dependency_resolves
# --------------------------------------------------------------------------

_ARTICLE_RE = re.compile(r"^\s*(?:a|an|the)\b\s*", re.I)
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z-]*")

# Function words that end a patent-claim preamble's CATEGORY noun phrase.
# Deliberately broad: every one of the dependency connectors above ('of
# claim', 'according to claim', 'as in claim', 'as claimed in claim', 'as
# set forth in claim', 'as recited in claim', 'as defined in claim', 'as
# described in claim', 'in accordance with claim', 'set forth in claim',
# 'claimed in claim') begins with one of these bare words ('of'/'according'/
# 'as'/'in'/'set'/'claimed'), so a single short stop-word list both (a)
# terminates the category-noun phrase at the first preposition/participle
# ('A method OF treating a disease IN a subject, comprising:' -> stops at
# 'of', giving phrase 'method' -- catches the case a right-headed-compound-
# only rule gets wrong, since 'method of X in Y' is NOT a compound noun) and
# (b) reproduces the old connector-specific cutoffs as a side effect.
_STOP_WORDS = sorted({
    "of", "for", "in", "to", "with", "from", "by", "on", "at", "as", "per", "according",
    "comprising", "consisting", "wherein", "having", "configured", "adapted", "operable",
    "capable", "including", "operative", "storing", "effective", "suitable", "arranged",
    "set", "claimed", "used", "designed", "that", "which", "who", "whose",
}, key=len, reverse=True)
_TERMINATOR_RE = re.compile(r"\b(?:" + "|".join(_STOP_WORDS) + r")\b|,", re.I)

_PROCESS_HEADS = {
    "method", "methods", "process", "processes", "technique", "techniques",
    "procedure", "procedures", "way", "ways",
}


def preamble_head_noun(element):
    """Heuristic head-noun extraction: the last word of the noun phrase
    between the claim's leading article (A/An/The) and the first stop-word
    (see _STOP_WORDS) or comma. For a short compound with no internal
    preposition ('non-transitory computer-readable storage medium' ->
    'medium', 'content management system' -> 'system') English is
    right-headed, so the LAST token of the captured phrase is the head
    noun; terminating at the first preposition/participle is what keeps
    this correct for the much more common 'A method OF/FOR ... , comprising'
    preamble shape, where the head noun is the FIRST word, not whatever
    noun happens to sit at the end of the following prepositional clause.
    SURFACE extraction; used only to feed the EXEC category-compatibility
    comparison below."""
    m = _ARTICLE_RE.match(element)
    if not m:
        return None
    rest = element[m.end():]
    tm = _TERMINATOR_RE.search(rest)
    phrase = rest[: tm.start()] if tm else rest[:80]
    toks = _WORD_RE.findall(phrase)
    if not toks:
        return None
    return toks[-1].lower()


def preamble_category(head):
    """Two-bucket statutory-category proxy: 'process' (method/process claims)
    vs 'other' (apparatus/system/device/composition/product/medium/... --
    everything else). This deliberately does NOT try to further separate
    apparatus vs. manufacture vs. composition of matter (35 U.S.C. 101's
    finer categories): the task's own worked example ("method refers to
    method, apparatus to apparatus") is a process/non-process distinction,
    and that is the dominant real drafting-error pattern (a dependent
    claim's preamble noun switching from 'method' to 'system' or vice
    versa across a claim boundary) that this check is meant to catch."""
    if head is None:
        return None
    return "process" if head in _PROCESS_HEADS else "other"


# --------------------------------------------------------------------------
# (c) antecedent-basis heuristic
# --------------------------------------------------------------------------

_DEFINITE_RE = re.compile(r"\b(?:the|said)\s+((?:[A-Za-z][A-Za-z-]*\s+){0,2}[A-Za-z][A-Za-z-]*)")
_INDEFINITE_RE = re.compile(r"\b(?:an?|at\s+least\s+one)\s+((?:[A-Za-z][A-Za-z-]*\s+){0,2}[A-Za-z][A-Za-z-]*)")


def _normalize_token(t):
    """lowercase, hyphen removal, naive plural->singular by stripping a
    trailing 's' (literal per task spec; known to occasionally mis-singularize
    an already-singular word ending in 's', e.g. 'apparatus'->'apparatu' --
    a documented heuristic limitation, not a correctness claim)."""
    t = t.lower().replace("-", "")
    if len(t) > 3 and t.endswith("s"):
        t = t[:-1]
    return t


def _phrase_windows(phrase):
    """All trailing 1/2/3-token normalized windows of a captured phrase
    (head-final English compounds mean the RIGHTMOST tokens are the most
    informative windows to match on)."""
    toks = [t for t in phrase.split() if t]
    toks_n = [_normalize_token(t) for t in toks]
    windows = set()
    for L in (1, 2, 3):
        if len(toks_n) >= L:
            windows.add(tuple(toks_n[-L:]))
    return windows


def extract_indefinite_windows(text):
    """All normalized antecedent-candidate windows ('a/an/at least one X')
    anywhere in `text`. Used for ancestor claims (any position in an
    ancestor counts, since the whole ancestor claim precedes this one)."""
    windows = set()
    for m in _INDEFINITE_RE.finditer(text):
        windows |= _phrase_windows(m.group(1))
    return windows


def definite_phrase_matches(text, prior_indefinite_windows):
    """For each 'the X'/'said X' occurrence in `text` (this claim's OWN
    text), check whether a matching 'a/an/at least one X' antecedent
    occurred EARLIER: either earlier in this same claim's own text, or
    anywhere in `prior_indefinite_windows` (the union of indefinite windows
    already extracted from this claim's ancestor claims, which necessarily
    precede it). Returns a list of {text, has_antecedent} dicts, one per
    definite-phrase occurrence -- this is the EXEC decision (match / no
    match against the corpus-available antecedent set); locating the phrase
    boundaries themselves is the declared SURFACE/heuristic segmentation
    step per the task spec ('EXEC-lite; document carefully')."""
    own_indef = list(_INDEFINITE_RE.finditer(text))
    out = []
    for dm in _DEFINITE_RE.finditer(text):
        windows = _phrase_windows(dm.group(1))
        own_prior = set()
        for im in own_indef:
            if im.start() < dm.start():
                own_prior |= _phrase_windows(im.group(1))
        candidates = own_prior | prior_indefinite_windows
        out.append({"text": dm.group(0), "has_antecedent": bool(windows & candidates)})
    return out
