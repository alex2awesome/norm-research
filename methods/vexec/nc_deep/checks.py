#!/usr/bin/env python3
"""The five deep N&C V-exec checks (task items 1-5). Every function looks only
at a single comment's own text plus PRE-COMMENT-PERIOD docket/NPRM metadata --
never agency response, outcome, or response_type/agree labels.

Check 1 (quoted rule text verbatim) and check 2 (requested change in scope)
need the docket's own NPRM text/scope (nprm_parse.py, fetch_nprm.py). Check 3
(cosigner-count identity) and check 5a (period-length claim) are pure text
identities against the comment's own claims. Check 5b (dollar-figure
arithmetic) reuses methods/vexec/press/checks.py::arithmetic_consistency
verbatim (same procedure as the press-release V-exec pass, per the task's own
instruction "as in the press-release pass") -- Reuse before rebuild.
Check 4 (deadline compliance via a per-comment POSTED date) is SKIPPED: no
regulations.gov v4 API key is present in this environment or the sibling
repo's config (verified 2026-09-09 -- REGS_GOV_API_KEY unset, no literal key
in ai_corpus/config/sources.yaml), which is the task's own stated condition
for attempting it ("if regulations.gov postedDate can be obtained ... else
skip and say why").
"""
from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import numpy as np
from rapidfuzz import fuzz

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]

sys.path.insert(0, str(REPO / "outputs" / "vexec" / "nc"))
from cite_extract import extract_cfr  # noqa: E402

import nprm_parse  # noqa: E402
import quote_extract  # noqa: E402

# Loaded by explicit file path (not sys.path + `import checks`) because that
# module's own filename is ALSO "checks.py" -- a plain `import checks` here
# would resolve to this very file (already mid-initialization) instead.
_press_checks_path = REPO / "methods" / "vexec" / "press" / "checks.py"
_spec = importlib.util.spec_from_file_location("_press_vexec_checks", _press_checks_path)
_press_checks = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_press_checks)
arithmetic_consistency = _press_checks.arithmetic_consistency

# --------------------------------------------------------------- check 1 ----
FUZZY_THRESHOLD = 0.9


def check_quotes_verbatim(text: str, nprm_norm: str | None, nprm_tokens: list[str] | None):
    """Extract quoted-rule spans from `text` (quote_extract.extract_quotes)
    and, for each, search the docket's own NPRM full text for the (normalized)
    span: exact substring match first (fast path), else a token-level fuzzy
    alignment (rapidfuzz.fuzz.partial_ratio_alignment run on TOKEN LISTS, not
    raw characters, so the ">= .9 token similarity" threshold in the task spec
    is computed on tokens) locating the best-aligning window in the NPRM text
    and scoring it. Three mutually exclusive per-quote outcomes: exact /
    fuzzy (score>=.9, not exact) / not_found.

    Returns dict(n_quotes, share_quotes_verbatim, share_quotes_fuzzy,
    any_quote_not_found, quote_audit=[{text,status,score,matched_window}]).
    NaN EXEC columns when n_quotes==0 OR the docket has no NPRM text at all
    (nprm_norm is None) -- SURFACE n_quotes is still reported in the latter
    case so the coverage funnel can distinguish "quoted nothing" from "quoted
    something but no NPRM to check against"."""
    quotes = quote_extract.extract_quotes(text or "")
    n_quotes = len(quotes)
    if n_quotes == 0:
        return dict(n_quotes=0, share_quotes_verbatim=np.nan, share_quotes_fuzzy=np.nan,
                    any_quote_not_found=np.nan, quote_audit=[])
    if nprm_norm is None or not nprm_tokens:
        return dict(n_quotes=n_quotes, share_quotes_verbatim=np.nan, share_quotes_fuzzy=np.nan,
                    any_quote_not_found=np.nan, quote_audit=[])

    audit = []
    for q in quotes:
        qn = nprm_parse.normalize_for_match(q["text"])
        qt = nprm_parse.tokenize(qn)
        if not qt:
            continue
        if qn in nprm_norm:
            audit.append(dict(text=q["text"], n_words=q["n_words"], status="exact",
                               score=1.0, matched_window=qn))
            continue
        align = fuzz.partial_ratio_alignment(qt, nprm_tokens)
        score = align.score / 100.0
        window = " ".join(nprm_tokens[align.dest_start:align.dest_end])
        status = "fuzzy" if score >= FUZZY_THRESHOLD else "not_found"
        audit.append(dict(text=q["text"], n_words=q["n_words"], status=status,
                           score=round(score, 4), matched_window=window))

    if not audit:
        return dict(n_quotes=n_quotes, share_quotes_verbatim=np.nan, share_quotes_fuzzy=np.nan,
                    any_quote_not_found=np.nan, quote_audit=[])
    n = len(audit)
    n_exact = sum(1 for r in audit if r["status"] == "exact")
    n_fuzzy = sum(1 for r in audit if r["status"] == "fuzzy")
    n_not_found = sum(1 for r in audit if r["status"] == "not_found")
    return dict(
        n_quotes=n_quotes,
        share_quotes_verbatim=n_exact / n,
        share_quotes_fuzzy=n_fuzzy / n,
        any_quote_not_found=float(n_not_found > 0),
        quote_audit=audit,
    )


# --------------------------------------------------------------- check 2 ----
def check_scope(text: str, amended_parts: set | None, amended_sections: set | None):
    """Distinct CFR (title,part[,section]) authorities the comment cites
    (cite_extract.extract_cfr -- SAME grammar as the previous, shallower N&C
    V-exec pass's `n_cfr_cites`, reused rather than rebuilt) vs. the DOCKET'S
    OWN NPRM-declared amendment scope (nprm_parse.extract_amended_scope):
    a section-level citation is in-scope if EITHER its exact section is in
    amended_sections OR its enclosing part is in amended_parts (a comment
    citing a wholly new section being ADDED by the rule, which by definition
    did not exist before, is still in-scope); a part-level-only citation is
    in-scope iff its part is in amended_parts."""
    hits = extract_cfr(text or "")
    if not hits:
        return dict(n_scope_refs=0, share_refs_in_scope=np.nan, any_ref_out_of_scope=np.nan)
    seen = set()
    distinct = []
    for h in hits:
        key = (h["title"], h["part"], h["section"])
        if key in seen:
            continue
        seen.add(key)
        distinct.append(h)
    if not amended_parts:
        # None (docket unresolved/no NPRM text) OR an empty set (NPRM/surrogate
        # document parsed fine but declares NO amendment scope at all, e.g. a
        # surrogate Notice-type document with nothing to amend) -- either way
        # there is nothing to compare against, so this must be NaN, not a
        # trivial "everything is out of scope."
        return dict(n_scope_refs=len(hits), share_refs_in_scope=np.nan, any_ref_out_of_scope=np.nan)
    flags = []
    for h in distinct:
        t, p = h["title"], str(h["part"]).upper()
        s = str(h["section"]).upper() if h["section"] else None
        if s:
            ok = (t, p, s) in amended_sections or (t, p) in amended_parts
        else:
            ok = (t, p) in amended_parts
        flags.append(ok)
    return dict(
        n_scope_refs=len(hits),
        share_refs_in_scope=float(np.mean(flags)),
        any_ref_out_of_scope=float(any(not f for f in flags)),
    )


# --------------------------------------------------------------- check 3 ----
_COSIGNER_UNDERSIGNED_RE = re.compile(
    r"(?:the\s+)?undersigned\s+([\d,]{1,7})\s+"
    r"(organizations?|individuals?|persons?|groups?|entities?|companies?|businesses?|members?|"
    r"signatories|co-?signers?|residents?|citizens?|people|consumers?|constituents?|supporters?|"
    r"voters?)",
    re.I,
)
_COSIGNER_SIGNATORIES_RE = re.compile(r"([\d,]{1,7})\s+signator(?:y|ies)", re.I)
_CLOSING_CUES = ("sincerely", "respectfully submitted", "the undersigned:",
                  "signatories:", "signed by", "on behalf of the following")
_BULLET_LINE_RE = re.compile(r"^\s*(?:\d{1,3}[\.\)]|[-*•])\s*\S")


def extract_cosigner_claim(text: str):
    for pat in (_COSIGNER_UNDERSIGNED_RE, _COSIGNER_SIGNATORIES_RE):
        m = pat.search(text or "")
        if m:
            try:
                return int(m.group(1).replace(",", ""))
            except ValueError:
                continue
    return None


def count_signatory_lines(text: str):
    """Heuristic count of "name-per-line" signatory-block lines near an
    explicit closing cue (Sincerely, / Respectfully submitted, / a "the
    undersigned:" list intro / bulleted-org-list marker). Returns None (not
    0) when NO closing cue is found anywhere in the text -- deliberately does
    NOT fall back to guessing from an arbitrary tail window, because this
    corpus's `text` field is frequently TRUNCATED before a long comment's real
    signature block (verified directly, e.g. USCIS-2019-0010-11097: a
    39-organization coalition letter whose scraped text cuts off mid-sentence
    in the body, nowhere near "Sincerely" -- guessing from the truncated tail
    there would count ordinary body-paragraph lines as "signatories," an
    artifact of truncation, not a real mismatch). A candidate line is short
    (<=150 chars, so a wrapped sentence of prose is excluded) and non-empty."""
    if not text:
        return None
    low = text.lower()
    cue_pos = max((low.rfind(c) for c in _CLOSING_CUES), default=-1)
    if cue_pos < 0:
        return None
    tail = text[cue_pos:]
    lines = [l.strip() for l in tail.split("\n")]
    lines = [l for l in lines if l]
    count = 0
    skipped_cue = False
    for l in lines:
        if not skipped_cue and any(c in l.lower() for c in _CLOSING_CUES):
            skipped_cue = True
            continue
        if len(l) > 150 or len(l) < 2:
            continue
        count += 1
    return count


def check_cosigner(text: str):
    claim = extract_cosigner_claim(text or "")
    if claim is None:
        return dict(has_cosigner_claim=0.0, cosigner_count_matches=np.nan,
                    cosigner_claim_n=np.nan, cosigner_counted_n=np.nan)
    counted = count_signatory_lines(text)
    if counted is None:
        return dict(has_cosigner_claim=1.0, cosigner_count_matches=np.nan,
                    cosigner_claim_n=float(claim), cosigner_counted_n=np.nan)
    return dict(has_cosigner_claim=1.0, cosigner_count_matches=float(claim == counted),
                cosigner_claim_n=float(claim), cosigner_counted_n=float(counted))


# --------------------------------------------------------------- check 5a ---
_PERIOD_CLAIM_RE = re.compile(r"(\d{1,3})[\s-]*day\s+(?:public\s+)?comment\s+period", re.I)


def extract_period_claim(text: str):
    m = _PERIOD_CLAIM_RE.search(text or "")
    return int(m.group(1)) if m else None


def check_period_length(text: str, fr_period_days):
    claim = extract_period_claim(text or "")
    if claim is None:
        return dict(has_period_claim=0.0, period_length_claim_matches=np.nan, period_claim_days=np.nan)
    if fr_period_days is None or (isinstance(fr_period_days, float) and np.isnan(fr_period_days)):
        return dict(has_period_claim=1.0, period_length_claim_matches=np.nan, period_claim_days=float(claim))
    return dict(has_period_claim=1.0,
                period_length_claim_matches=float(int(claim) == int(fr_period_days)),
                period_claim_days=float(claim))


# --------------------------------------------------------------- check 5b ---
def check_arithmetic(text: str):
    r = arithmetic_consistency(text or "")
    return dict(n_checkable_claims=r["n_checkable_claims"],
                share_arithmetic_consistent=r["share_claims_consistent"])
