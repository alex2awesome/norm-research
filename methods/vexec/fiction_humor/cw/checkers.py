#!/usr/bin/env python3
"""WritingPrompts prompt-constraint grammar (V-exec check #31 /
notes/2026-09-10__vexec_inventive_proposals.md item 31).

Deterministic, label-blind, reads only `prompt` (to detect + parse a
constraint) and `story` (to check it). Never reads `judgement`.

Design (verified against all 5,136 unique prompts in
methods/taste_decomposition/closure/cw_community/cw_honest_population.csv,
2026-09-11 -- see notes/2026-09-11__vexec_fiction_humor.md for the full
worked-example table):

CHECKABLE constraint types (a deterministic verifier is implemented below):
  word_limit        -- "in under 200 words", "six-word story", "N words or less"
  sentence_limit     -- "5 sentence limit", "in exactly twelve sentences"
  paragraph_limit    -- "N paragraphs" (grammar implemented; 0 instances found)
  must_include_token -- "must contain the following words: ...", quoted tokens
  forbidden_word      -- "without using the word(s) ..."
  forbidden_letter    -- "without using the letter E" (lipogram)
  forbidden_dialogue  -- "no dialogue" / "without any dialogue"
  form_letter         -- salutation + sign-off structural markers
  form_list           -- >=2 bullet/numbered lines (grammar implemented; 0 found)
  second_person       -- 2nd-person pronoun dominance (grammar implemented; 0 found)
  acrostic_named      -- acrostic WITH an explicit target string named in the
                          prompt (grammar implemented; 0 found -- the corpus's
                          one "acrostic" prompt names no target, see below)

EXCLUDED / judgment-call constraint types (detected, NOT verified -- see
notes file for the reasoning per type):
  compound_numeric    -- multi-part numeric structure ("a 10-word sentence,
                          then a 9-word sentence, ...") -- a single word_limit
                          check would misrepresent the real constraint
  form_textmessage    -- "text message" appears in-world (a character
                          receives a text) far more often than as a
                          formatting instruction; disambiguating the two
                          requires reading intent, not a deterministic rule
  cast_count          -- "exactly three characters" (a cast-size constraint)
                          -- extracting N is easy, but certifying that a
                          story contains exactly N distinct personas needs
                          coreference/NER, not a deterministic identity check
  acrostic_unnamed     -- "write an acrostic" with no target string given
                          anywhere in the prompt -- nothing to verify against
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from common import count_paragraphs, count_sentences, count_words

NUM_WORDS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "fifty": 50,
    "hundred": 100,
}
_NUMTOK = r"(?:\d+|" + "|".join(NUM_WORDS.keys()) + r")"


def _to_int(tok: str) -> int:
    tok = tok.lower()
    return int(tok) if tok.isdigit() else NUM_WORDS[tok]


@dataclass
class Constraint:
    ctype: str                      # e.g. "word_limit"
    checkable: bool                 # False => EXCLUDED / judgment call
    exclusion_reason: Optional[str] = None
    params: dict = field(default_factory=dict)
    matched_text: str = ""


# ---------------------------------------------------------------- extraction
_OP_WORDS = r"(?:exactly|under|no\s+more\s+than|at\s+most|at\s+least|fewer\s+than)"
_OP_CANON = {
    "exactly": "exactly", "under": "under", "no more than": "no more than",
    "at most": "at most", "at least": "at least", "fewer than": "fewer than",
}


def _find_limit(prompt: str, unit: str, allow_story_form: bool = False):
    """Tries a fixed sequence of surface patterns for '<op>? N <unit>(s)'
    constraints and returns (full_match_text, op_word_or_None, num_token)
    for the first one that matches, or None. `unit` is singular, e.g.
    'word'/'sentence'/'paragraph'."""
    candidates = [
        rf"\bin\s+({_OP_WORDS})\s+({_NUMTOK})\s*[-\s]?{unit}s?\b",
        rf"\bin\s+({_NUMTOK})\s*[-\s]?{unit}s?\b",
        rf"\b({_NUMTOK})[-\s]{unit}s?\s*(?:or\s+(?:less|fewer)|limit)\b",
        rf"\b{unit}\s+(?:limit|count)\s*(?:of|is|:)?\s*({_NUMTOK})\b",
    ]
    if allow_story_form:
        candidates.append(rf"\b({_NUMTOK})[-\s]{unit}\s+story\b")
    for pat in candidates:
        m = re.search(pat, prompt, re.I)
        if not m:
            continue
        groups = [g for g in m.groups() if g]
        if len(groups) == 2:
            op_word, num_tok = groups
            return m.group(0), _OP_CANON.get(op_word.lower().strip(), None), num_tok
        elif len(groups) == 1:
            return m.group(0), None, groups[0]
    return None
_MUST_INCLUDE_RE = re.compile(
    r"\bmust\s+(?:include|contain|use)\s+the\s+words?\b"
    r"|\bhas\s+to\s+(?:include|contain)\s+the\s+words?\b"
    r"|\binclude\s+the\s+(?:word|phrase)s?\b"
    r"|\bmust\s+(?:contain|include)\s+the\s+following\b"
    r"|\bincorporate\s+the\s+words?\b"
    r"|\buse\s+the\s+following\s+words?\b",
    # NOTE: deliberately no bare "\buse the words?\b" branch -- it fires on
    # negated phrasing too ("...but you can't use the words punched,
    # kicked, ..."), which is a FORBIDDEN_WORD constraint, not a
    # must-include one; every true positive found in this corpus matches
    # one of the more specific branches above instead.
    re.I,
)
_FORBIDDEN_LETTER_RE = re.compile(
    r"\bwithout\s+using\s+the\s+letter\s*[\"']?([a-z])[\"']?"
    r"|\bavoid(?:ing)?\s+the\s+letter\s*[\"']?([a-z])[\"']?"
    r"|\bnot\s+use\s+the\s+letter\s*[\"']?([a-z])[\"']?",
    re.I,
)
_FORBIDDEN_DIALOGUE_RE = re.compile(r"\bno\s+dialogue\b|\bwithout\s+(?:any\s+)?dialogue\b", re.I)
_FORBIDDEN_WORD_RE = re.compile(
    r"\bwithout\s+using\s+the\s+words?\b|\bcannot\s+use\s+the\s+words?\b"
    r"|\bmay\s+not\s+use\s+the\s+words?\b|\bdon'?t\s+use\s+the\s+words?\b"
    r"|\bcan'?t\s+use\s+the\s+words?\b",
    re.I,
)
_FORM_LETTER_RE = re.compile(
    r"\bin\s+the\s+form\s+of\s+a\s+letter\b|\bwritten\s+as\s+a\s+letter\b"
    r"|\b(?:write|tell)\b.{0,40}?\bletter\s+(?:to|from)\b",
    re.I,
)
_FORM_LIST_RE = re.compile(
    r"\bas\s+a\s+(?:numbered\s+)?list\b|\bin\s+list\s+form\b|\bform\s+of\s+a\s+list\b", re.I
)
_FORM_TEXTMESSAGE_RE = re.compile(r"\btext\s+messages?\b", re.I)
_ACROSTIC_RE = re.compile(r"\bacrostic\b", re.I)
_SECOND_PERSON_RE = re.compile(r"\bsecond[\s-]person\b", re.I)
# a numeral set WITHOUT "a"/"an" -- "with a character" is ordinary phrasing
# (article, not a numeral), not a cast-size constraint; also drop the bare
# "with"/"using"/"featuring" triggers, which are far too generic ("with a
# character saying X") and only keep the constraint-specific ones.
_CAST_NUMTOK = r"(?:\d+|" + "|".join(k for k in NUM_WORDS if k not in ("a", "an")) + r")"
_CAST_COUNT_RE = re.compile(
    rf"\b(?:only|exactly|just)\s+({_CAST_NUMTOK})\s+characters?\b", re.I
)
_QUOTED_RE = re.compile(r"[\"“]([^\"”]{1,40})[\"”]|'([^']{1,40})'")


def _extract_quoted_tokens(span: str) -> list[str]:
    out = []
    for m in _QUOTED_RE.finditer(span):
        tok = (m.group(1) or m.group(2) or "").strip()
        if tok and len(tok.split()) <= 5:
            out.append(tok)
    return out


def _extract_bare_word_list(span: str) -> list[str]:
    """Fallback for 'the words punched, kicked, grabbed, or hit.' with no
    quotes: take the comma/and/or-separated bare-word run right after the
    trigger up to the next sentence end. The trigger regex may or may not
    have already consumed a trailing "word(s)"/"phrase(s)" token itself
    (e.g. "...use the words" vs "...must contain the following"), so the
    leading "word(s):" prefix here is OPTIONAL, not required.
    """
    m = re.search(r"^\s*(?:words?|phrases?)?\s*:?\s*([a-zA-Z' ,]+?)(?:[.!?]|$)", span, re.I)
    if not m or not m.group(1).strip():
        return []
    chunk = m.group(1)
    parts = re.split(r",|\band\b|\bor\b", chunk)
    toks = [p.strip(" '\"") for p in parts if p.strip(" '\"")]
    # drop obvious non-word-list noise (single stray articles etc.)
    return [t for t in toks if 1 <= len(t.split()) <= 3 and t.lower() not in {"the", "a", "an"}]


def _span_after(prompt: str, match: re.Match, window: int = 260) -> str:
    end = match.end()
    return prompt[end:end + window]


def extract_constraints(prompt: str) -> list[Constraint]:
    """Returns every constraint the prompt text states, tagged checkable
    True/False. A prompt with no match returns []."""
    prompt = prompt or ""
    out: list[Constraint] = []

    # a cheap superset scan for "<N>-word"/"<N> word(s)" occurrences, used
    # only to detect a MULTI-part numeric structure (e.g. "a 10-word
    # sentence, then a 9-word sentence, ...") -- distinct from the precise
    # _find_limit() match used for the single-constraint case below.
    _word_occurrences = re.findall(rf"\b{_NUMTOK}[-\s]words?\b", prompt, re.I)
    if len(_word_occurrences) >= 2:
        out.append(Constraint("compound_numeric", checkable=False,
                               exclusion_reason="multiple distinct word-count clauses in one prompt "
                                                 "(e.g. a decreasing-length sentence structure); a single "
                                                 "word-count check on the whole story would not certify "
                                                 "the stated property",
                               matched_text=" | ".join(_word_occurrences)))
    else:
        found = _find_limit(prompt, "word", allow_story_form=True)
        if found:
            text, op_word, num_tok = found
            n = _to_int(num_tok)
            op = _classify_op(op_word, text)
            out.append(Constraint("word_limit", checkable=True,
                                   params={"n": n, "op": op, "op_inferred": op_word is None},
                                   matched_text=text))

    found = _find_limit(prompt, "sentence", allow_story_form=True)
    if found:
        text, op_word, num_tok = found
        n = _to_int(num_tok)
        op = _classify_op(op_word, text)
        out.append(Constraint("sentence_limit", checkable=True,
                               params={"n": n, "op": op, "op_inferred": op_word is None},
                               matched_text=text))

    found = _find_limit(prompt, "paragraph", allow_story_form=True)
    if found:
        text, op_word, num_tok = found
        n = _to_int(num_tok)
        op = _classify_op(op_word, text)
        out.append(Constraint("paragraph_limit", checkable=True,
                               params={"n": n, "op": op, "op_inferred": op_word is None},
                               matched_text=text))

    mi = _MUST_INCLUDE_RE.search(prompt)
    if mi:
        span = _span_after(prompt, mi)
        toks = _extract_quoted_tokens(span) or _extract_bare_word_list(span)
        if toks:
            out.append(Constraint("must_include_token", checkable=True,
                                   params={"tokens": toks}, matched_text=mi.group(0) + " " + span[:60]))
        else:
            out.append(Constraint("must_include_token", checkable=False,
                                   exclusion_reason="trigger phrase matched but no quoted or listed "
                                                     "token could be extracted deterministically",
                                   matched_text=mi.group(0)))

    fw = _FORBIDDEN_WORD_RE.search(prompt)
    if fw:
        span = _span_after(prompt, fw)
        toks = _extract_quoted_tokens(span) or _extract_bare_word_list(span)
        if toks:
            out.append(Constraint("forbidden_word", checkable=True,
                                   params={"tokens": toks}, matched_text=fw.group(0) + " " + span[:60]))
        else:
            out.append(Constraint("forbidden_word", checkable=False,
                                   exclusion_reason="trigger phrase matched but no quoted or listed "
                                                     "token could be extracted deterministically",
                                   matched_text=fw.group(0)))

    fl = _FORBIDDEN_LETTER_RE.search(prompt)
    if fl:
        letter = next(g for g in fl.groups() if g)
        out.append(Constraint("forbidden_letter", checkable=True,
                               params={"letter": letter.lower()}, matched_text=fl.group(0)))

    fd = _FORBIDDEN_DIALOGUE_RE.search(prompt)
    if fd:
        out.append(Constraint("forbidden_dialogue", checkable=True, matched_text=fd.group(0)))

    fletter = _FORM_LETTER_RE.search(prompt)
    if fletter:
        out.append(Constraint("form_letter", checkable=True, matched_text=fletter.group(0)))

    flist = _FORM_LIST_RE.search(prompt)
    if flist:
        out.append(Constraint("form_list", checkable=True, matched_text=flist.group(0)))

    ftxt = _FORM_TEXTMESSAGE_RE.search(prompt)
    if ftxt:
        out.append(Constraint("form_textmessage", checkable=False,
                               exclusion_reason="'text message' appears far more often describing an "
                                                 "in-world event (a character receives a text) than as a "
                                                 "formatting instruction on the story itself; disambiguating "
                                                 "requires reading intent, not a deterministic rule",
                               matched_text=ftxt.group(0)))

    acro = _ACROSTIC_RE.search(prompt)
    if acro:
        target = _extract_acrostic_target(prompt)
        if target:
            out.append(Constraint("acrostic_named", checkable=True,
                                   params={"target": target}, matched_text=acro.group(0)))
        else:
            out.append(Constraint("acrostic_unnamed", checkable=False,
                                   exclusion_reason="prompt asks for an acrostic but names no target "
                                                     "word/phrase anywhere in the prompt text, so there is "
                                                     "nothing to check the story's first letters against",
                                   matched_text=acro.group(0)))

    sp = _SECOND_PERSON_RE.search(prompt)
    if sp:
        out.append(Constraint("second_person", checkable=True, matched_text=sp.group(0)))

    cc = _CAST_COUNT_RE.search(prompt)
    if cc:
        out.append(Constraint("cast_count", checkable=False,
                               exclusion_reason="extracting the stated count N is deterministic, but "
                                                 "certifying that a story contains exactly N distinct "
                                                 "characters requires coreference/NER, not a deterministic "
                                                 "identity check",
                               params={"n": _to_int(cc.group(1))}, matched_text=cc.group(0)))

    return out


def _classify_op(op_word: Optional[str], full_match: str) -> str:
    if op_word:
        op_word = op_word.lower()
        if op_word == "exactly":
            return "exact"
        if op_word in ("under", "at most", "no more than", "fewer than"):
            return "max"
        if op_word == "at least":
            return "min"
    low = full_match.lower()
    if "or less" in low or "or fewer" in low:
        return "max"
    if re.search(r"story\s*$", low):
        # bare "six-word story" style -> exact by convention (Hemingway form)
        return "exact"
    # bare "in N words"/"word limit of N" with no operator keyword:
    # documented default (see module docstring / notes file) -- treated as
    # a ceiling, the common WritingPrompts-community reading of an
    # unqualified word/sentence/paragraph count.
    return "max"


def _extract_acrostic_target(prompt: str) -> Optional[str]:
    m = re.search(r"acrostic\s+(?:for|of|spelling|on)\s+(?:the\s+word\s+)?[\"']?([A-Za-z][A-Za-z '-]{0,30})[\"']?",
                  prompt, re.I)
    if m:
        return m.group(1).strip()
    quoted = _extract_quoted_tokens(prompt[max(0, prompt.lower().find("acrostic") - 10):])
    return quoted[0] if quoted else None


# ------------------------------------------------------------------ checking
def check_constraint(c: Constraint, story: str) -> Optional[bool]:
    """Returns True/False (satisfied?) for a checkable constraint, or None
    if it is not checkable (caller should not count it in the satisfied/
    violated tallies)."""
    if not c.checkable:
        return None
    story = story or ""

    if c.ctype == "word_limit":
        n_words = count_words(story)
        return _compare(n_words, c.params["op"], c.params["n"])
    if c.ctype == "sentence_limit":
        n_sent = count_sentences(story)
        return _compare(n_sent, c.params["op"], c.params["n"])
    if c.ctype == "paragraph_limit":
        n_para = count_paragraphs(story)
        return _compare(n_para, c.params["op"], c.params["n"])
    if c.ctype == "must_include_token":
        return all(_contains_token(story, t) for t in c.params["tokens"])
    if c.ctype == "forbidden_word":
        return all(not _contains_token(story, t) for t in c.params["tokens"])
    if c.ctype == "forbidden_letter":
        letter = c.params["letter"]
        return letter not in story.lower()
    if c.ctype == "forbidden_dialogue":
        return not _has_dialogue_markers(story)
    if c.ctype == "form_letter":
        return _has_salutation(story) and _has_signoff(story)
    if c.ctype == "form_list":
        return _bullet_line_count(story) >= 2
    if c.ctype == "second_person":
        return _second_person_dominant(story)
    if c.ctype == "acrostic_named":
        return _acrostic_matches(story, c.params["target"])
    raise ValueError(f"no checker for checkable ctype={c.ctype!r}")


def _compare(actual: int, op: str, n: int) -> bool:
    if op == "exact":
        return actual == n
    if op == "max":
        return actual <= n
    if op == "min":
        return actual >= n
    raise ValueError(op)


def _contains_token(text: str, token: str) -> bool:
    token = token.strip()
    if not token:
        return False
    pat = re.compile(r"\b" + re.escape(token) + r"\b", re.I)
    return bool(pat.search(text))


_DIALOGUE_QUOTE_RE = re.compile(r'["“][^"”]{2,}["”]')


def _has_dialogue_markers(text: str) -> bool:
    return bool(_DIALOGUE_QUOTE_RE.search(text))


_SALUTATION_RE = re.compile(r"^\s*(dear|to|hi|hello)\b[^\n]{0,60}[,:]?\s*$", re.I | re.M)
_SIGNOFF_RE = re.compile(r"^\s*(sincerely|love|yours|regards|best|cheers|warmly)[,.]?\s*$", re.I | re.M)


def _has_salutation(text: str) -> bool:
    first_lines = "\n".join(text.strip().split("\n")[:2])
    return bool(_SALUTATION_RE.search(first_lines))


def _has_signoff(text: str) -> bool:
    last_lines = "\n".join(text.strip().split("\n")[-4:])
    return bool(_SIGNOFF_RE.search(last_lines))


_BULLET_LINE_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+\S", re.M)


def _bullet_line_count(text: str) -> int:
    return len(_BULLET_LINE_RE.findall(text or ""))


_SECOND_PERSON_TOK_RE = re.compile(r"\b(you|your|yours|you're|youre)\b", re.I)
_OTHER_PERSON_TOK_RE = re.compile(
    r"\b(i|me|my|mine|i'm|im|he|him|his|she|her|hers|they|them|their|theirs)\b", re.I
)


def _second_person_dominant(text: str) -> bool:
    n2 = len(_SECOND_PERSON_TOK_RE.findall(text))
    nother = len(_OTHER_PERSON_TOK_RE.findall(text))
    return n2 > nother


def _acrostic_matches(text: str, target: str) -> bool:
    target = re.sub(r"[^A-Za-z]", "", target).lower()
    if not target:
        return False
    lines = [l.strip() for l in text.strip().split("\n") if l.strip()]
    first_letters = "".join(l[0].lower() for l in lines if l[:1].isalpha())
    return first_letters.startswith(target) or target in first_letters
