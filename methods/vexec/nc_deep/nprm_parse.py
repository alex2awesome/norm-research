#!/usr/bin/env python3
"""Text normalization + NPRM (Notice of Proposed Rulemaking) full-text parsing
for the "deep" N&C V-exec checks (1: quoted-rule-text verbatim, 2: requested-
change-in-scope).

Federal Register raw_text_url content is a plain-text mirror wrapped in an
<html><pre>...</pre></html> shell (unwrapped by fr_client.fetch_text /
_unwrap_raw_text) whose interior itself uses ASCII pseudo-markup ("<bullet>"
for bullet points, "--" for em-dashes, "Sec." / "Section" spelled out instead
of "§" in most agencies' amendatory-instruction language) -- verified directly
against fetched documents on 2026-09-09 (e.g. document 2016-00843, a 7 CFR
Part 996 proposed rule: "PART 996--MINIMUM QUALITY...", "2. Section 996.3 is
revised to read as follows:", no "§" character anywhere in the document).
"""
from __future__ import annotations

import html as _html
import re

# --------------------------------------------------------------- normalize --
_TAG_RE = re.compile(r"<[^>]{1,120}>")
_DASH_RUN_RE = re.compile(r"-{2,}")
_WS_RE = re.compile(r"\s+")
_CURLY = {"‘": "'", "’": "'", "“": '"', "”": '"',
          "–": "-", "—": "-"}


def normalize_for_match(text: str) -> str:
    """whitespace / quotes / dashes / section-symbol normalization, per the
    task's own spec for check 1's comparison. Lowercased (comparison is
    case-insensitive; a comment paraphrasing "The Proposed Rule" vs the FR
    text's "the proposed rule" should not count as a mismatch)."""
    if not text:
        return ""
    t = _html.unescape(text)
    t = _TAG_RE.sub(" ", t)
    for k, v in _CURLY.items():
        t = t.replace(k, v)
    t = _DASH_RUN_RE.sub("-", t)
    t = t.replace("§§", "§")
    t = re.sub(r"\bSec\.\s+(\d)", r"§ \1", t)  # "Sec.  996.3" -> "§ 996.3" (same identity)
    t = _WS_RE.sub(" ", t)
    return t.strip().lower()


def tokenize(normalized_text: str) -> list[str]:
    return normalized_text.split() if normalized_text else []


# ---------------------------------------------------- amendment-scope parse --
_LIST_OF_SUBJECTS_RE = re.compile(r"List of Subjects\b", re.I)
_LOS_TITLE_PART_RE = re.compile(
    r"(\d{1,3})\s*C\.?\s*F\.?\s*R\.?\s*Parts?\s*([\d][\w,\s]*?)(?=\n|\.|$|\s{2,})",
    re.I,
)
_PART_HEADING_RE = re.compile(r"\bPART\s+(\d{1,5}[A-Z]?)\s*-", re.I)
_CFR_AMEND_ANCHOR_RE = re.compile(
    r"\b(\d{1,3})\s*C\.?\s*F\.?\s*R\.?\s*(?:pt\.?|part)?\s*(\d{1,5}[A-Za-z]?)\b", re.I
)
_SECTION_INSTR_RE = re.compile(
    r"\b(?:§\s*|Sec(?:tion)?\.?\s+)(\d{1,5}[A-Za-z]?)\.(\d{1,5}[a-zA-Z]?)\b"
)


def _split_parts_field(chunk: str) -> list[str]:
    return re.findall(r"\d{1,5}[A-Za-z]?", chunk)


def find_list_of_subjects_scope(text: str) -> set[tuple[int, str]]:
    """'List of Subjects in <T> CFR Part(s) <P>[, <Q> and <R>]' -- the FR's
    own standardized boilerplate declaring which CFR parts a document affects.
    Scans EVERY occurrence (a document with a table of contents will repeat
    this heading; both occurrences name the same part(s), so scanning all is
    safe, not double-counting distinct scope)."""
    out = set()
    for m in _LIST_OF_SUBJECTS_RE.finditer(text):
        window = text[m.end(): m.end() + 60]
        tm = _LOS_TITLE_PART_RE.match(window.lstrip())
        if not tm:
            # allow a short gap ("List of Subjects\n\n40 CFR Part 63")
            tm = _LOS_TITLE_PART_RE.search(text[m.end(): m.end() + 200])
        if tm:
            title = int(tm.group(1))
            for p in _split_parts_field(tm.group(2)):
                out.add((title, p.upper()))
    return out


def amendment_zone(text: str) -> str:
    """Text from the LAST 'List of Subjects' occurrence onward -- empirically
    where the actual codified amendatory instructions ('PART N--...', 'N.
    Section X.Y is revised...') live, after the discursive preamble. Falls
    back to the full text if no such heading exists (some short notices
    have no formal List of Subjects but still carry inline amendments)."""
    idxs = [m.start() for m in _LIST_OF_SUBJECTS_RE.finditer(text)]
    return text[idxs[-1]:] if idxs else text


def extract_amended_scope(nprm_text: str, cfr_references: list[dict] | None = None):
    """Returns (amended_parts: set[(title:int, part:str)],
    amended_sections: set[(title:int, part:str, section:str)]).

    Sources, unioned:
      (a) the FR API's own `cfr_references` field (title/part pairs the
          Federal Register itself classifies this document under) -- the
          single most reliable source, always available when present;
      (b) 'List of Subjects in <T> CFR Part <P>' boilerplate (find_list_of_
          subjects_scope);
      (c) 'PART <P>-<NAME>' ALL-CAPS amendment headings in the amendment
          zone, title resolved from (a)/(b) when exactly one distinct title
          is already known (ambiguous multi-title documents are skipped
          here rather than guessed);
      (d) explicit '<T> CFR part <P>' anchors anywhere in the amendment zone;
      (e) 'Section <P>.<S> is amended/revised/added/removed' /
          '§ <P>.<S>' instructions in the amendment zone -> SECTION-level
          hits, title taken from the part's own already-established title
          when unambiguous.
    """
    amended_parts: set[tuple[int, str]] = set()
    amended_sections: set[tuple[int, str, str]] = set()

    for ref in (cfr_references or []):
        t, p = ref.get("title"), ref.get("part")
        if t is not None and p is not None:
            amended_parts.add((int(t), str(p).upper()))

    amended_parts |= find_list_of_subjects_scope(nprm_text)

    zone = amendment_zone(nprm_text)
    known_titles = {t for t, _ in amended_parts}

    for m in _PART_HEADING_RE.finditer(zone):
        part = m.group(1).upper()
        if len(known_titles) == 1:
            amended_parts.add((next(iter(known_titles)), part))
        elif len(known_titles) == 0:
            pass  # cannot safely assign a title -- drop

    for m in _CFR_AMEND_ANCHOR_RE.finditer(zone):
        title = int(m.group(1))
        part = m.group(2).upper()
        amended_parts.add((title, part))
        known_titles.add(title)

    part_by_number: dict[str, set[int]] = {}
    for t, p in amended_parts:
        part_by_number.setdefault(p, set()).add(t)

    for m in _SECTION_INSTR_RE.finditer(zone):
        part, section = m.group(1).upper(), m.group(2).upper()
        titles_for_part = part_by_number.get(part)
        if titles_for_part and len(titles_for_part) == 1:
            amended_sections.add((next(iter(titles_for_part)), part, section))
        elif len(known_titles) == 1:
            amended_sections.add((next(iter(known_titles)), part, section))
            amended_parts.add((next(iter(known_titles)), part))

    return amended_parts, amended_sections
