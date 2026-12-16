#!/usr/bin/env python3
"""Deterministic candidate-title extraction + Wikidata resolution for
#HashtagWars check #32 (referenced-entity existence).

extract_candidate(): pulls the quoted tweet content out of the
`CONTEST HASHTAG: #X\\n\\nTWEET: "..."` wrapper and strips submission
plumbing (URLs, @mentions, the contest #hashtag itself) -- the same
plumbing datasets/humor/hashtagwars/va/v_features.py's `content_text`
strips for the SURFACE V columns, so "the tweet's authored content" means
the same thing here. No pun-reversal is attempted: the cleaned tweet text
IS the candidate string sent to Wikidata as-is. This is a weak property by
construction (the whole point of the contest is that most candidates will
NOT resolve) -- see notes/2026-09-11__vexec_fiction_humor.md.

resolve_entity(): queries Wikidata wbsearchentities with the candidate
string and calls it resolved iff some result in the top K has BOTH (a) a
label similar enough to the candidate (difflib SequenceMatcher ratio on
lowercased, punctuation-stripped strings >= SIMILARITY_THRESHOLD) and (b)
a description containing one of the category's hint keywords. A candidate
whose top-K hits are all class-unconfirmed (similar label, no matching
description keyword) is reported separately, not counted as resolved.
"""
from __future__ import annotations

import difflib
import re

from wikidata_client import search_entities

URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.I)
MENTION_RE = re.compile(r"(?<!\w)@[A-Za-z0-9_]+")
HASHTAG_RE = re.compile(r"(?<!\w)#[A-Za-z0-9_]+")
TWEET_WRAPPER_RE = re.compile(r"TWEET:\s*[\"“](.*)[\"”]\s*$", re.S)
PUNCT_RE = re.compile(r"[^a-z0-9 ]+")

SIMILARITY_THRESHOLD = 0.6
TOP_K = 8


_TRAILING_PAREN_RE = re.compile(r"\s*\([^)]*\)\s*$")


def extract_candidate(text: str) -> str | None:
    """Returns the cleaned candidate title string, or None if nothing
    usable remains after stripping plumbing."""
    m = TWEET_WRAPPER_RE.search(text or "")
    raw = m.group(1) if m else (text or "")
    cleaned = URL_RE.sub(" ", raw)
    cleaned = MENTION_RE.sub(" ", cleaned)
    cleaned = HASHTAG_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" \"'.,;:!?")
    return cleaned or None


def candidate_variants(text: str) -> list[str]:
    """The primary candidate, plus (purely syntactic, not pun-reversing) a
    second variant with a trailing parenthetical stripped -- e.g. "Failure
    to Launch (starring Jeb)" -> "Failure to Launch". Wikidata's
    wbsearchentities does substring-anchored matching and a trailing
    parenthetical reliably breaks it (verified interactively,
    2026-09-11): "Failure to Launch (starring Jeb)" -> 0 hits, "Failure to
    Launch" -> 4 hits including the real film. Order matters: primary
    (unmodified) candidate is always tried first."""
    primary = extract_candidate(text)
    if not primary:
        return []
    variants = [primary]
    stripped = _TRAILING_PAREN_RE.sub("", primary).strip()
    if stripped and stripped != primary:
        variants.append(stripped)
    return variants


def _norm(s: str) -> str:
    return PUNCT_RE.sub("", s.lower()).strip()


def _similarity(a: str, b: str) -> float:
    na, nb = _norm(a), _norm(b)
    if not na or not nb:
        return 0.0
    return difflib.SequenceMatcher(None, na, nb).ratio()


def resolve_entity(candidate: str, hint_keywords: list[str]) -> dict:
    """Returns {entity_resolves, class_confirmed_similar_found, best_qid,
    best_label, best_description, best_similarity, n_hits}."""
    hits = search_entities(candidate, limit=TOP_K)
    best = {"entity_resolves": False, "class_confirmed_similar_found": False,
            "best_qid": None, "best_label": None, "best_description": None,
            "best_similarity": 0.0, "n_hits": len(hits)}
    for hit in hits:
        label = hit.get("label", "") or ""
        desc = (hit.get("description", "") or "").lower()
        sim = _similarity(candidate, label)
        if sim < SIMILARITY_THRESHOLD:
            continue
        class_ok = any(kw in desc for kw in hint_keywords)
        if sim > best["best_similarity"]:
            best.update({"best_qid": hit.get("id"), "best_label": label,
                         "best_description": hit.get("description", ""), "best_similarity": sim})
        if class_ok:
            best["class_confirmed_similar_found"] = True
            best["entity_resolves"] = True
            best.update({"best_qid": hit.get("id"), "best_label": label,
                         "best_description": hit.get("description", ""), "best_similarity": sim})
            break  # first class-confirmed, similarity-passing hit wins
    return best
