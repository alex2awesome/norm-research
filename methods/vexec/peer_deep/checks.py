#!/usr/bin/env python3
"""Deterministic, label-blind checks over a parsed paper (STEP 2-3).

Every function reads ONLY the paper's own text/rows and (for check 6) the abstract that
the existing pipeline scored.  Nothing here touches decisions, reviews, scores,
citation counts or labels.

Check grammar (each returns per-paper counts + per-instance audit rows):
  1. statcheck            t(df)=x / F(df1,df2)=x / chi2(df)=x / z=x / r(df)=x  ... p OP v
                          -> recompute p (two-tailed; one-tailed accepted with a flag)
                          -> consistent / gross (decision error at .05 or >=10x off)
  2. GRIM                 "M = 3.45 ... n = 20" (integer-item means) and "X% of N <items>"
                          -> is the mean/percentage attainable for some integer count?
                          Only INFORMATIVE instances are counted (n < 10^decimals).
  3a. table identities    geometric rows: an "Avg/Average/Mean/Total/Sum/Overall" header
                          column or row -> the cell equals the mean/sum of its parts
                          within the rounding of the printed digits.
  3b. improvement claims  "... from A to B ... by/of X (%|points|x)" in one sentence
                          -> |B-A|, 100|B-A|/A or B/A equals X within rounding.
  3c. percent identities  "X% (k/N)", "k/N (X%)", "k of N (X%)", "k out of N (X%)"
                          -> 100k/N == X within rounding.
  4. references           reference-list segmentation; DOI / arXiv id extraction with the
                          cited year (resolution happens in resolve_external.py).
  5. repo links           github.com/<owner>/<repo> (checked later), anonymous links (SURFACE)
  6. abstract numbers     numeric claims in the scored abstract reappear in the body.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np
from scipy import stats

# ----------------------------------------------------------------------------- helpers
NUM_RE = re.compile(r"(?<![\w.])[-−+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![\w.])")
YEAR_RE = re.compile(r"\b(19[5-9]\d|20[0-3]\d)[a-z]?\b")
RUNNING_HDR = re.compile(r"^(?:(?:Under review|Published|Accepted) as a (?:conference|workshop) paper at ICLR \d{4}"
                         r"|Preprint\.?(?: Under review\.?)?|Workshop track - ICLR \d{4}|\d{1,3})\s*$")


def to_float(tok: str) -> float | None:
    """Numeric cell parser: strips %, ±-suffix, footnote marks, bold markers, thousands commas."""
    if tok is None:
        return None
    s = str(tok).strip()
    s = s.split("±")[0].strip()
    s = re.sub(r"[*†‡§∗]+$", "", s)
    s = s.strip("()[]{}").rstrip("%").replace(",", "").replace("−", "-").replace("–", "-")
    if not re.fullmatch(r"[-+]?\d+(?:\.\d+)?", s):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def n_decimals(tok: str) -> int:
    s = str(tok).split("±")[0].strip().rstrip("%").replace(",", "")
    m = re.search(r"\.(\d+)$", s)
    return len(m.group(1)) if m else 0


def parse_p(txt: str) -> tuple[float | None, int]:
    """'.03' -> (0.03, 2); '1e-4' -> (1e-4, 4); '2.3 × 10−5' -> (2.3e-5, 5)."""
    s = txt.strip().replace("−", "-").replace(" ", "")
    m = re.fullmatch(r"(\d(?:\.\d+)?)[×x\*]10\^?\(?(-?\d+)\)?", s)
    if m:
        v = float(m.group(1)) * 10 ** int(m.group(2))
        return v, max(0, -int(m.group(2)) + (len(m.group(1)) - 2 if "." in m.group(1) else 0))
    m = re.fullmatch(r"(\d(?:\.\d+)?)e(-?\d+)", s, re.I)
    if m:
        return float(m.group(1)) * 10 ** int(m.group(2)), max(0, -int(m.group(2)))
    m = re.fullmatch(r"(0?\.\d+|1(?:\.0+)?|0)", s)
    if m:
        d = len(s.split(".")[1]) if "." in s else 0
        return float(s), d
    return None, 0


# ----------------------------------------------------------------------------- sections
def full_text(pages: list[str]) -> str:
    return "\n".join(pages)


def strip_running_headers(text: str) -> str:
    return "\n".join(l for l in text.split("\n") if not RUNNING_HDR.match(l.strip()))


REF_HDR = re.compile(r"(?im)^\s*(?:\d+\.?\s*)?(references|bibliography)\s*$")
APPX_HDR = re.compile(r"(?im)^\s*(?:appendix|appendices|supplementary material|supplement|supplementary)\b.*$"
                      r"|^\s*A\s*$|^\s*A(?:\.|\s+)[A-Z][A-Z0-9 ,:\-]{3,}\s*$")


def find_references(full: str) -> tuple[str | None, int]:
    ms = list(REF_HDR.finditer(full))
    if not ms:
        return None, -1
    start = ms[-1].end()
    tail = full[start:]
    lines = tail.split("\n")
    end_line = len(lines)
    for i, l in enumerate(lines):
        if i < 12:
            continue
        if APPX_HDR.match(l):
            end_line = i
            break
    refs = "\n".join(lines[:end_line])
    return strip_running_headers(refs), start


ENTRY_END = re.compile(r"(?:(?:19|20)\d{2}[a-z]?\.?|\d{4}[a-z]?\)\.?)\s*$|^(?:URL\s+)?(?:https?://|doi:)\S+\.?\s*$|^\s*doi:\s*\S+\s*$", re.I)
NUMBERED = re.compile(r"^\s*\[\d+\]")
CONTINUATION = re.compile(r"^\s*(?:ISSN|ISBN|doi:|DOI:|URL\s|https?://|www\.|arXiv:|\d{4}\.\d{4,5}\b|[a-z0-9\-]+/\S+\.(?:html|pdf)\b"
                          r"|\d{4}-\d{3}[\dXx]\b|\d{4,}\.?\s*(?:URL|https?://|$))", re.I)
PAGE_RANGE = re.compile(r"(?:pp?\.\s*)?\b\d{1,5}\s*[–\-]\s*\d{1,5}\b|\bpp?\.\s*\d{1,5}\b|\b\d{5,}\b")


def split_entry_lines(refs: str) -> list[list[str]]:
    """Reference list -> entries, each a list of its source lines."""
    lines = [l.rstrip() for l in refs.split("\n") if l.strip()]
    if not lines:
        return []
    numbered = sum(1 for l in lines if NUMBERED.match(l)) >= 3
    entries, cur = [], []
    if numbered:
        for l in lines:
            if NUMBERED.match(l) and cur:
                entries.append(cur)
                cur = []
            cur.append(l)
        if cur:
            entries.append(cur)
    else:
        prev_cont = False
        for l in lines:
            cur.append(l)
            ls = l.strip()
            # a single-token line that completes a wrapped identifier ("tacl_a_00306.") ends the
            # entry too, provided the previous line was an identifier line or ended mid-token
            wrapped_tail = prev_cont and " " not in ls and len(ls) < 60
            if ENTRY_END.search(l) or wrapped_tail:
                entries.append(cur)
                cur = []
            prev_cont = (bool(CONTINUATION.match(l)) or ls.endswith(("/", "-", "_"))
                         or (("doi.org/" in ls or "doi:" in ls.lower()) and ls.endswith(".")))
        if cur:
            entries.append(cur)
    # trailing identifier lines ("ISSN ...", "doi: ...", "URL http...") that follow the
    # year-terminated line belong to the PREVIOUS entry, not the next one
    merged: list[list[str]] = []
    for ent in entries:
        if merged and CONTINUATION.match(ent[0]):
            k = 0
            while k < len(ent) and CONTINUATION.match(ent[k]):
                merged[-1].append(ent[k]); k += 1
            if k < len(ent):
                merged.append(ent[k:])
        else:
            merged.append(ent)
    return merged


def join_entry(lines: list[str]) -> str:
    e = " ".join(lines)
    # de-hyphenate line-wrapped WORDS only ("dif- ficult"); never digits/upper (DOIs, ids)
    return re.sub(r"([a-z])- ([a-z])", r"\1\2", e)


def split_entries(refs: str) -> list[str]:
    return [join_entry(ls) for ls in split_entry_lines(refs)]


DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s\"'<>]+)")
ARXIV_NEW = re.compile(r"(?i)arxiv(?:\s*preprint)?[:\s]*(?:arxiv[:\s]*)?(\d{4}\.\d{4,5})(?:v\d+)?")
ARXIV_URL = re.compile(r"arxiv\.org/(?:abs|pdf)/((?:[a-z\-]+(?:\.[A-Z]{2})?/)?\d{4}\.\d{4,5}|[a-z\-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?", re.I)
ARXIV_OLD = re.compile(r"(?i)arxiv[:\s]+([a-z\-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?")


def clean_doi(d: str) -> str | None:
    d = d.rstrip(".,;:)]}>\"'").strip()
    d = re.sub(r"\.$", "", d)
    if len(d) < 10 or d.endswith(("/", "-", "_", "(")):
        return None  # line-wrapped / truncated
    return d.lower()


def cited_year(entry: str) -> int | None:
    """Year of the cited work: '(2014)' in the author block, else the year that terminates the
    entry (', 2016.'), else the last 4-digit year outside page ranges / long numbers."""
    head = entry[:160]
    m = re.search(r"\(((?:19|20)\d{2})[a-z]?\)", head)
    if m:
        return int(m.group(1))
    # identifier tails (doi/URL/ISSN) are dropped before looking at the terminating year
    core = re.split(r"\b(?:doi:|DOI:|URL\s|https?://|ISSN|ISBN)", entry)[0]
    m = re.search(r"[,.\s]((?:19|20)\d{2})[a-z]?\.?\s*$", core.strip())
    if m:
        return int(m.group(1))
    scrub = PAGE_RANGE.sub(" ", core)
    ys = YEAR_RE.findall(scrub)
    return int(ys[-1]) if ys else None


def extract_references(full: str) -> dict:
    refs, start = find_references(full)
    if refs is None:
        return {"found": False, "n_entries": 0, "entries": []}
    entry_lines = split_entry_lines(refs)
    out = []
    for ls in entry_lines:
        e = join_entry(ls)
        dois, alts = set(), set()
        # DOIs are extracted line by line so a DOI wrapped at a line end gets a second
        # candidate (this line's fragment + the next line's first token).
        for i, l in enumerate(ls):
            for m in DOI_RE.finditer(l):
                raw = m.group(1)
                d = clean_doi(raw)
                joined = None
                if m.end() >= len(l.rstrip()) and i + 1 < len(ls):
                    nxt = ls[i + 1].split()[0] if ls[i + 1].split() else ""
                    joined = clean_doi(raw.rstrip(",;") + nxt)
                if d:
                    dois.add(d)
                    if joined and joined != d:
                        alts.add(joined)
                    # pymupdf drops underscores in some fonts: "10.1162/tacl a 00288." is
                    # 10.1162/tacl_a_00288; "978-3-319-48768-7 12." is ..._12.  Re-join up
                    # to two short trailing tokens with "_" as alternates.
                    tail = l[m.end():]
                    tm = re.match(r" ([A-Za-z0-9]{1,6})(?: ([A-Za-z0-9]{1,6}))?(?=[.,;]?(?:\s|$))", tail)
                    if tm:
                        a1 = clean_doi(raw.rstrip(".,;") + "_" + tm.group(1))
                        if a1:
                            alts.add(a1)
                        if tm.group(2):
                            a2 = clean_doi(raw.rstrip(".,;") + "_" + tm.group(1) + "_" + tm.group(2))
                            if a2:
                                alts.add(a2)
                elif joined:  # fragment was truncated at the line end ('10.1051/0004-6361/'): use the joined form
                    dois.add(joined)
        arx = set(ARXIV_NEW.findall(e)) | set(ARXIV_URL.findall(e)) | set(ARXIV_OLD.findall(e))
        arx = {a.lower() for a in arx}
        # arXiv DOIs are arXiv ids in disguise
        for d in list(dois | alts):
            m = re.match(r"10\.48550/arxiv\.(.+)$", d)
            if m:
                arx.add(m.group(1))
                dois.discard(d); alts.discard(d)
        out.append({"text": e[:400], "dois": sorted(dois), "dois_alt": sorted(alts), "arxiv": sorted(arx),
                    "cited_year": cited_year(e)})
    return {"found": True, "n_entries": len(entry_lines), "entries": out}


# ----------------------------------------------------------------------------- repos
GH_RE = re.compile(r"github\.com/([A-Za-z0-9_.\-]+)/([A-Za-z0-9_.\-]+)")
GH_BAD_OWNERS = {"settings", "features", "topics", "orgs", "apps", "marketplace", "sponsors", "about", "site",
                 "collections", "trending", "events", "login", "join", "pricing", "search", "explore", "issues",
                 "pulls", "notifications", "new", "organizations", "enterprise", "security", "customer-stories"}
ANON_RE = re.compile(r"anonymous\.4open\.science/\S+|github\.com/anonymous[\w\-]*/\S+|github\.com/anon-[\w\-]*/\S+", re.I)
URL_RE = re.compile(r"https?://\S+")


def extract_repos(full: str) -> dict:
    repos, anon = [], 0
    for m in GH_RE.finditer(full):
        o, r = m.group(1), m.group(2).rstrip(".,;:)]}'\"")
        r = re.sub(r"\.git$", "", r)
        if o.lower() in GH_BAD_OWNERS or not r or r.lower() in ("blob", "tree", "issues", "pull", "wiki", "releases"):
            continue
        if re.match(r"(?i)anon", o):
            anon += 1
            continue
        repos.append(f"{o}/{r}")
    anon += len(ANON_RE.findall(full))
    uniq = sorted(set(repos))
    return {"repos": uniq, "n_repo_links": len(uniq), "n_anon_links": anon,
            "n_urls": len(set(u.rstrip(".,;)") for u in URL_RE.findall(full)))}


# ----------------------------------------------------------------------------- statcheck
P_RE = r"p\s*(<=|>=|[=<>≤≥])\s*(\d(?:\.\d+)?\s*[×x\*]\s*10\s*\^?\s*[-−]?\s*\d+|\d(?:\.\d+)?e[-−]\d+|0?\.\d+|1(?:\.0+)?|0)"
GAP = r"[^.;\n]{0,40}?"
STAT_PATTERNS = {
    "t": re.compile(r"\bt\s*\(\s*(\d+(?:\.\d+)?)\s*\)\s*=\s*([-−]?\d+(?:\.\d+)?)" + GAP + P_RE),
    "F": re.compile(r"\bF\s*\(\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\)\s*=\s*(\d+(?:\.\d+)?)" + GAP + P_RE),
    "chi2": re.compile(r"(?:χ\s*2|χ²|chi[-\s]?squared?|Χ2|X\s*2)\s*\(\s*(\d+(?:\.\d+)?)(?:\s*,\s*N\s*=\s*[\d,]+)?\s*\)\s*=\s*(\d+(?:\.\d+)?)" + GAP + P_RE, re.I),
    "z": re.compile(r"(?<![A-Za-z])z\s*=\s*([-−]?\d+(?:\.\d+)?)" + GAP + P_RE),
    "r": re.compile(r"(?<![A-Za-z])r\s*\(\s*(\d+)\s*\)\s*=\s*([-−]?0?\.\d+)" + GAP + P_RE),
}


def _p_range(kind: str, vals: list[str]) -> tuple[float, float, float, float]:
    """(p_two_lo, p_two_hi, p_one_lo, p_one_hi) allowing for rounding of the printed statistic."""
    def rng(tok):
        v = float(tok.replace("−", "-"))
        d = n_decimals(tok)
        h = 0.5 * 10 ** (-d)
        return v - h, v + h
    if kind == "t":
        df = float(vals[0]); lo, hi = rng(vals[1])
        a = [abs(lo), abs(hi)]
        ps = [2 * stats.t.sf(x, df) for x in a]
        return min(ps), max(ps), min(ps) / 2, max(ps) / 2
    if kind == "F":
        d1, d2 = float(vals[0]), float(vals[1]); lo, hi = rng(vals[2])
        ps = [stats.f.sf(max(x, 0), d1, d2) for x in (lo, hi)]
        return min(ps), max(ps), min(ps), max(ps)
    if kind == "chi2":
        df = float(vals[0]); lo, hi = rng(vals[1])
        ps = [stats.chi2.sf(max(x, 0), df) for x in (lo, hi)]
        return min(ps), max(ps), min(ps), max(ps)
    if kind == "z":
        lo, hi = rng(vals[0])
        ps = [2 * stats.norm.sf(abs(x)) for x in (lo, hi)]
        return min(ps), max(ps), min(ps) / 2, max(ps) / 2
    if kind == "r":
        df = float(vals[0]); lo, hi = rng(vals[1])
        ps = []
        for x in (lo, hi):
            x = min(max(x, -0.999999), 0.999999)
            t = abs(x) * math.sqrt(df / (1 - x * x))
            ps.append(2 * stats.t.sf(t, df))
        return min(ps), max(ps), min(ps) / 2, max(ps) / 2
    raise ValueError(kind)


def statcheck(full: str) -> list[dict]:
    out = []
    for kind, rx in STAT_PATTERNS.items():
        for m in rx.finditer(full):
            g = list(m.groups())
            op, ptxt = g[-2], g[-1]
            vals = g[:-2]
            op = {"<=": "≤", ">=": "≥"}.get(op, op)
            p_rep, d = parse_p(ptxt)
            if p_rep is None:
                continue
            try:
                if kind in ("t", "chi2", "r") and float(vals[0]) <= 0:
                    continue
                if kind == "F" and (float(vals[0]) <= 0 or float(vals[1]) <= 0):
                    continue
                lo2, hi2, lo1, hi1 = _p_range(kind, vals)
            except Exception:
                continue
            tol = 0.5 * 10 ** (-d) if op == "=" else 0.0
            def overlaps(lo, hi):
                return (lo <= p_rep + tol + 1e-12) and (hi >= p_rep - tol - 1e-12)
            if op == "=":
                consistent = overlaps(lo2, hi2)
                one_tailed = (not consistent) and overlaps(lo1, hi1)
            elif op in ("<", "≤"):
                consistent = lo2 < p_rep + 1e-12
                one_tailed = (not consistent) and lo1 < p_rep + 1e-12
            else:  # > or ≥
                consistent = hi2 > p_rep - 1e-12
                one_tailed = (not consistent) and hi1 > p_rep - 1e-12
            ok = consistent or one_tailed
            # gross: decision error at .05 (two-tailed) or >=10x off for '='
            claims_sig = (op in ("<", "≤") and p_rep <= 0.05) or (op == "=" and p_rep < 0.05)
            claims_ns = (op in (">", "≥") and p_rep >= 0.05) or (op == "=" and p_rep >= 0.05)
            gross = False
            if not ok:
                if claims_sig and lo2 > 0.05:
                    gross = True
                if claims_ns and hi2 < 0.05:
                    gross = True
                if op == "=" and p_rep > 0 and (lo2 / p_rep >= 10 or (hi2 > 0 and p_rep / hi2 >= 10)):
                    gross = True
            out.append({"kind": kind, "vals": vals, "op": op, "p_reported": p_rep, "p_lo": lo2, "p_hi": hi2,
                        "consistent": bool(ok), "one_tailed": bool(one_tailed), "gross": bool(gross),
                        "snippet": full[max(0, m.start() - 30): m.end() + 20].replace("\n", " ")})
    return out


# ----------------------------------------------------------------------------- GRIM
MEAN_RE = re.compile(r"(?i)(?:\bM\b|\bmean(?:\s+(?:score|rating|value))?|\baverage(?:\s+(?:score|rating))?)\s*(?:=|:|of|was|is)\s*(\d+\.\d+)")
N_RE = re.compile(r"(?<![A-Za-z])[nN]\s*=\s*(\d{1,6})\b")
PCT_OF_N = re.compile(r"(?i)(\d+(?:\.\d+)?)\s*%\s+of\s+(?:the\s+|all\s+|our\s+|these\s+)?(\d[\d,]*)\s+(?:[a-z\-]+\s+){0,2}?"
                      r"(samples?|examples?|instances?|cases?|papers?|participants?|users?|queries|questions?|images?|prompts?|"
                      r"documents?|sentences?|items?|responses?|annotators?|models?|tasks?|runs?|trials?|pairs?|problems?|"
                      r"subjects?|workers?|raters?|videos?|graphs?|molecules?|nodes?|episodes?|steps?|tokens?|words?)\b")


def grim_possible(mean: float, n: int, d: int) -> bool:
    """Is `mean` (printed with d decimals) attainable as k/n for an integer k?"""
    k = round(mean * n)
    for kk in (k - 1, k, k + 1):
        if 0 <= kk and abs(round(kk / n, d) - mean) < 1e-9:
            return True
    return False


def grim(full: str) -> list[dict]:
    out = []
    for m in MEAN_RE.finditer(full):
        mean_tok = m.group(1)
        d = n_decimals(mean_tok)
        win_after = full[m.end(): m.end() + 120]
        win_before = full[max(0, m.start() - 80): m.start()]
        win = win_before + full[m.start(): m.end()] + win_after
        ns = N_RE.findall(win_after) or N_RE.findall(win_before)[-1:]
        if not ns or d < 1:
            continue
        n = int(ns[0])
        if n < 2 or n >= 10 ** d:  # uninformative
            continue
        ok = grim_possible(float(mean_tok), n, d)
        out.append({"kind": "mean", "value": float(mean_tok), "n": n, "decimals": d, "consistent": ok,
                    "snippet": win.replace("\n", " ")[:200]})
    for m in PCT_OF_N.finditer(full):
        pct_tok, n_tok = m.group(1), m.group(2)
        d = n_decimals(pct_tok)
        n = int(n_tok.replace(",", ""))
        if n < 10 or n >= 10 ** (d + 2):  # uninformative (percent granularity 100/n)
            continue
        ok = grim_possible(float(pct_tok) / 100.0, n, d + 2)
        out.append({"kind": "pct_of_n", "value": float(pct_tok), "n": n, "decimals": d, "consistent": ok,
                    "snippet": full[max(0, m.start() - 40): m.end() + 20].replace("\n", " ")})
    return out


# ----------------------------------------------------------------------------- percent identities
PCT_ID_A = re.compile(r"(\d+(?:\.\d+)?)\s*%\s*\(\s*(\d[\d,]*)\s*(?:/|of|out of)\s*(\d[\d,]*)\s*\)")
PCT_ID_B = re.compile(r"(?<![\d.])(\d[\d,]*)\s*(?:/|\s+of\s+|\s+out of\s+)\s*(\d[\d,]*)\s*(?:\(|,\s*(?:i\.e\.,?\s*|or\s+|≈\s*|=\s*)?)\s*(?:≈|~)?\s*(\d+(?:\.\d+)?)\s*%")


def pct_identities(full: str) -> list[dict]:
    out = []
    seen = set()
    for rx, order in ((PCT_ID_A, (0, 1, 2)), (PCT_ID_B, (2, 0, 1))):
        for m in rx.finditer(full):
            g = m.groups()
            x_tok, k_tok, n_tok = g[order[0]], g[order[1]], g[order[2]]
            try:
                k = int(k_tok.replace(",", "")); n = int(n_tok.replace(",", "")); x = float(x_tok)
            except ValueError:
                continue
            if n <= 0 or k > n or n < 2 or (m.start() in seen):
                continue
            seen.add(m.start())
            d = n_decimals(x_tok)
            holds = abs(100.0 * k / n - x) <= 0.5 * 10 ** (-d) + 1e-9
            out.append({"k": k, "n": n, "pct": x, "holds": holds,
                        "snippet": full[max(0, m.start() - 30): m.end() + 10].replace("\n", " ")})
    return out


# ----------------------------------------------------------------------------- improvement claims
IMPROVE_RE = re.compile(r"(?i)\bfrom\s+(\d+(?:\.\d+)?)\s*(%?)\s+to\s+(\d+(?:\.\d+)?)\s*(%?)")
CHANGE_CUE = re.compile(r"(?i)\b(improv|increas|boost|rais|reduc|decreas|drop|gain|outperform|jump|climb|fall|grow|ris|lift|cut|"
                        r"lower|higher|better|worse|shrink|speed|accelerat|slow|enhanc|degrad|up|down)")
DELTA_RE = re.compile(r"(?i)(?:\bby|\bof|\(|,|\+|gain(?:s|ing)?\s+of|improvement\s+of|reduction\s+of|increase\s+of|decrease\s+of)\s*(?:an?\s+)?"
                      r"(?:absolute\s+|relative\s+|about\s+|over\s+|roughly\s+|around\s+|nearly\s+|almost\s+|~\s*)?"
                      r"(\d+(?:\.\d+)?)\s*(%|percent|percentage points?|points?|pp|pts?|×|x\b|times)")


def improvement_claims(full: str) -> list[dict]:
    out = []
    text = full.replace("\n", " ")
    for m in IMPROVE_RE.finditer(text):
        a_tok, b_tok = m.group(1), m.group(3)
        a, b = float(a_tok), float(b_tok)
        # a change cue must sit within 70 chars before "from"
        pre = text[max(0, m.start() - 70): m.start()]
        if not CHANGE_CUE.search(pre):
            continue
        # the stated delta must be adjacent: within 90 chars before "from" or after "to B"
        before = text[max(0, m.start() - 90): m.start()]
        after = text[m.end(): m.end() + 90]
        after = after.split(". ")[0]
        deltas = [(dm.group(1), dm.group(2).lower(), "after") for dm in DELTA_RE.finditer(after)]
        deltas += [(dm.group(1), dm.group(2).lower(), "before") for dm in DELTA_RE.finditer(before)]
        deltas = [(x, u, w) for x, u, w in deltas if x not in (a_tok, b_tok)]
        if not deltas or a == 0:
            continue
        sent = text[max(0, m.start() - 90): m.end() + 90]
        x_tok, unit, _where = deltas[0]
        x = float(x_tok)
        d = n_decimals(x_tok)
        tol = 0.5 * 10 ** (-d) + 0.5 * 10 ** (-max(n_decimals(a_tok), n_decimals(b_tok))) + 1e-9
        abs_ok = abs(abs(b - a) - x) <= tol
        rel_ok = abs(100.0 * abs(b - a) / a - x) <= tol
        ratio_ok = abs(b / a - x) <= tol if a else False
        if unit in ("×", "x", "times"):
            holds, how = ratio_ok, "ratio"
        elif unit in ("points", "point", "pp", "pts", "pt", "percentage points", "percentage point"):
            holds, how = abs_ok, "absolute"
        else:  # % / percent: ambiguous between absolute and relative -> accept either
            holds, how = (abs_ok or rel_ok), ("absolute" if abs_ok else ("relative" if rel_ok else "none"))
        out.append({"a": a, "b": b, "x": x, "unit": unit, "holds": bool(holds), "how": how,
                    "snippet": sent[:240]})
    return out


# ----------------------------------------------------------------------------- table identities
AGG_WORDS = {"avg": "mean", "avg.": "mean", "average": "mean", "mean": "mean", "overall": "mean",
             "total": "sum", "sum": "sum"}
NONMETRIC_HDR = re.compile(r"(?i)^(#|n|no\.?|size|params?|parameters|year|epochs?|steps?|lr|dim|layers?|seed|time|cost|"
                           r"flops|tokens|batch|k|depth|width|rank|iter|iterations?|len|length|hours?|gpus?|\$|price|id|idx)$")


def _blocks(rows: list[dict], gap: float = 18.0) -> list[list[dict]]:
    """Runs of consecutive rows on the same page closer than `gap` points."""
    blocks, cur = [], []
    for r in rows:
        if cur and (r["p"] != cur[-1]["p"] or r["y"] - cur[-1]["y"] > gap):
            blocks.append(cur); cur = []
        cur.append(r)
    if cur:
        blocks.append(cur)
    return blocks


def _numeric_tokens(row: dict) -> list[tuple[float, float, float, str]]:
    """(x0, x1, value, tok) for numeric tokens, skipping the number right after a ± sign."""
    out, skip = [], False
    toks = row["t"]
    for i, (x0, x1, w) in enumerate(toks):
        if skip:
            skip = False
            continue
        if w in ("±", "+-", "+/-"):
            skip = True
            continue
        if w.startswith("±") or w.startswith("(±"):
            continue
        v = to_float(w)
        if v is not None:
            # a bare 4-digit year-like integer in a label position is not a metric
            out.append((x0, x1, v, w))
    return out


def _overlap(a0, a1, b0, b1) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


OTHER_AGG_HDR = re.compile(r"(?i)^(std|sd|var|rank|δ|∆|delta|diff\.?|gain|improv\.?|imp\.?|change|wins?|win-rate|"
                           r"med\.?|median|min|max|best|worst|#wins?)$")


def _centre(t):
    return (t[0] + t[1]) / 2.0


def _is_table_row(row: dict) -> bool:
    """A table row: not prose -- at most 16 tokens and at least half of them numeric."""
    toks = row["t"]
    if not toks or len(toks) > 16:
        return False
    n_num = sum(1 for _, _, w in toks if to_float(w) is not None)
    return n_num >= 2 and n_num * 2 >= len(toks)


def _aligned(nums, x0, x1, max_dist=12.0):
    """Nearest numeric token (by centre) to the x-interval [x0,x1]; None if too far."""
    best, bd = None, 1e9
    c = (x0 + x1) / 2.0
    for t in nums:
        d = abs(_centre(t) - c)
        if _overlap(t[0], t[1], x0, x1) > 0:
            d = min(d, 0.0)
        if d < bd:
            best, bd = t, d
    return best if best is not None and bd <= max_dist else None


def table_identities(rows: list[dict]) -> list[dict]:
    out = []
    for blk in _blocks(rows):
        if len(blk) < 3:
            continue
        # ---- column-wise: an Avg/Total HEADER token; cells below it aligned by x
        for hi, hrow in enumerate(blk):
            toks = hrow["t"]
            if len(toks) < 3 or len(toks) > 14:
                continue
            n_words = sum(1 for _, _, w in toks if to_float(w) is None)
            if n_words < 2:
                continue
            hdr_toks = [(j, x0, x1, w) for j, (x0, x1, w) in enumerate(toks) if w.lower().strip("()[]:") in AGG_WORDS]
            hdr_toks = [h for h in hdr_toks if h[0] >= 1]  # first-position Avg = row label, handled below

            def standalone(j):
                """'Avg.' must be its own column name: not glued (<10 pt) to a neighbouring word
                ('MEAN ABS.', 'mean return', 'Avg. Rank')."""
                x0, x1, _ = toks[j]
                if j + 1 < len(toks) and to_float(toks[j + 1][2]) is None and toks[j + 1][0] - x1 < 10:
                    return False
                if j - 1 >= 0 and to_float(toks[j - 1][2]) is None and x0 - toks[j - 1][1] < 10 and j - 1 > 0:
                    return False
                return True
            def not_run_statistic(j):
                """'Avg. Max. Min.' / 'Mean Std' describe a distribution over runs, not a row aggregate."""
                for k in range(max(0, j - 2), min(len(toks), j + 3)):
                    if k != j and OTHER_AGG_HDR.match(toks[k][2].strip("()[]:.")):
                        return False
                return True
            hdr_toks = [h for h in hdr_toks if standalone(h[0]) and not_run_statistic(h[0])]
            if not hdr_toks:
                continue
            nonmetric_cols = [(x0, x1) for x0, x1, w in toks if NONMETRIC_HDR.match(w.strip("()[]:."))]
            other_agg_cols = [(x0, x1) for x0, x1, w in toks if OTHER_AGG_HDR.match(w.strip("()[]:."))]
            for _, hx0, hx1, hw in hdr_toks:
                agg = AGG_WORDS[hw.lower().strip("()[]:")]
                other_avg_cols = [(x0, x1) for x0, x1, w in toks if w.lower().strip("()[]:") in AGG_WORDS and (x0, x1) != (hx0, hx1)]
                excl = nonmetric_cols + other_agg_cols + other_avg_cols
                for r in blk[hi + 1: hi + 40]:
                    if not _is_table_row(r):
                        if not r["t"] or len(r["t"]) > 16:
                            break  # prose / figure text ends the table
                        continue
                    nums = _numeric_tokens(r)
                    if len(nums) < 4 or len(nums) > len(toks) + 2:
                        continue
                    tgt = _aligned(nums, hx0, hx1)
                    if tgt is None:
                        continue
                    parts = [t for t in nums if t is not tgt
                             and not any(_overlap(t[0], t[1], c0, c1) > 0 or abs(_centre(t) - (c0 + c1) / 2) < 6 for c0, c1 in excl)]
                    if parts and parts[0][3].isdigit() and len(parts[0][3]) >= 4:
                        parts = parts[1:]  # leading row index / year
                    if len(parts) < 3:
                        continue
                    vals = [p[2] for p in parts]
                    est = float(np.mean(vals)) if agg == "mean" else float(np.sum(vals))
                    d_t = n_decimals(tgt[3]); d_p = min(n_decimals(p[3]) for p in parts)
                    tol = 0.5 * 10 ** (-d_t) + 0.5 * 10 ** (-d_p) + 1e-9
                    holds = abs(est - tgt[2]) <= tol
                    out.append({"orient": "column", "agg": agg, "target": tgt[2], "estimate": round(est, 6),
                                "n_parts": len(parts), "holds": bool(holds), "page": r["p"],
                                "header": " ".join(w for _, _, w in toks)[:120],
                                "row": " ".join(w for _, _, w in r["t"])[:200]})
        # ---- row-wise: a row whose first token is Avg/Total; parts = contiguous table rows above
        for ri, r in enumerate(blk):
            if not r["t"] or ri < 3:
                continue
            lab = r["t"][0][2].lower().strip("()[]:")
            if lab not in AGG_WORDS or not _is_table_row(r):
                continue
            agg = AGG_WORDS[lab]
            nums = _numeric_tokens(r)
            if len(nums) < 2:
                continue
            # parts = the contiguous well-formed table rows directly above: same number of
            # numeric tokens as the aggregate row, every column aligned, no other aggregate row.
            part_rows = []
            for rr in reversed(blk[:ri]):
                if not _is_table_row(rr):
                    break
                if rr["t"] and rr["t"][0][2].lower().strip("()[]:") in AGG_WORDS:
                    break
                rn = _numeric_tokens(rr)
                if len(rn) != len(nums):
                    break
                al = [_aligned(rn, t[0], t[1]) for t in nums]
                if any(a is None for a in al) or len({id(a) for a in al}) != len(al):
                    break
                part_rows.append(al)
                if len(part_rows) >= 30:
                    break
            if len(part_rows) < 3:
                continue
            for ci, tgt in enumerate(nums):
                col_vals = [pr[ci][2] for pr in part_rows]
                col_d = [n_decimals(pr[ci][3]) for pr in part_rows]
                est = float(np.mean(col_vals)) if agg == "mean" else float(np.sum(col_vals))
                tol = 0.5 * 10 ** (-n_decimals(tgt[3])) + 0.5 * 10 ** (-min(col_d)) + 1e-9
                holds = abs(est - tgt[2]) <= tol
                out.append({"orient": "row", "agg": agg, "target": tgt[2], "estimate": round(est, 6),
                            "n_parts": len(col_vals), "holds": bool(holds), "page": r["p"], "header": "",
                            "row": " ".join(w for _, _, w in r["t"])[:200]})
    return out


# ----------------------------------------------------------------------------- abstract numbers
ABS_NUM_RE = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+\.\d+|\d+)\s*(%|×|x(?![a-z]))?(?![\w.])")


def abstract_numbers(abstract: str, full: str) -> dict:
    if not abstract:
        return {"n": 0, "found": 0, "items": []}
    a_norm = re.sub(r"\s+", " ", abstract).strip()
    f_norm = re.sub(r"\s+", " ", full)
    f_low = f_norm.lower()
    # locate abstract region in the pdf text (first 40 chars), to exclude it from the body
    probe = a_norm[:40].lower()
    idx = f_low.find(probe)
    if idx >= 0:
        end = f_low.find("introduction", idx)
        end = end if 0 < end - idx < 6000 else idx + int(1.3 * len(a_norm))
        body = f_norm[:idx] + " " + f_norm[end:]
        need = 1
    else:
        body = f_norm
        need = 2
    items = []
    for m in ABS_NUM_RE.finditer(a_norm):
        tok, suf = m.group(1), m.group(2)
        raw = tok.replace(",", "")
        is_dec = "." in raw
        try:
            v = float(raw)
        except ValueError:
            continue
        if not is_dec and not suf and (v < 10 or 1900 <= v <= 2030):
            continue  # small counts / years are not claims
        if suf in ("×", "x") and v < 1.5 and not is_dec:
            continue
        pat = re.compile(r"(?<![\w.])" + re.escape(raw) + r"(?![\w.])") if not is_dec else re.compile(r"(?<![\w.])" + re.escape(raw) + r"(?![\d])")
        hits = len(pat.findall(body))
        if tok != raw:
            hits += len(re.findall(r"(?<![\w.])" + re.escape(tok) + r"(?![\w.])", body))
        if suf:  # "5x", "91.4%" may reappear glued to their suffix
            hits += len(re.findall(r"(?<![\w.])" + re.escape(raw) + r"\s*" + re.escape(suf), body, re.I))
        items.append({"token": tok + (suf or ""), "found": hits >= need})
    return {"n": len(items), "found": sum(i["found"] for i in items), "items": items}


# ----------------------------------------------------------------------------- driver
def run_all(pages: list[str], rows: list[dict], abstract: str | None) -> dict:
    full = full_text(pages)
    clean = strip_running_headers(full)
    res = {"full_chars": len(full)}
    res["statcheck"] = statcheck(clean)
    res["grim"] = grim(clean)
    res["pct_identities"] = pct_identities(clean)
    res["improvement_claims"] = improvement_claims(clean)
    res["table_identities"] = table_identities(rows)
    res["references"] = extract_references(full)
    res["repos"] = extract_repos(full)
    res["abstract_numbers"] = abstract_numbers(abstract or "", clean)
    res["header_says_published"] = bool(re.search(r"Published as a conference paper at ICLR", full[:3000]))
    res["header_under_review"] = bool(re.search(r"Under review as a conference paper at ICLR", full[:3000]))
    res["n_numeric_tokens"] = len(NUM_RE.findall(clean))
    # p-values that are inferential (a test / significance cue within 120 chars), not the
    # dropout-p / top-p / probability-p hyper-parameters that dominate ML papers
    npv = 0
    for m in re.finditer(r"(?<![A-Za-z\-])p\s*[<>=≤≥]\s*0?\.\d+", clean):
        w = clean[max(0, m.start() - 120): m.end() + 40].lower()
        if re.search(r"significan|t-test|t test|wilcoxon|mann|anova|bonferroni|chi|χ|permutation test|hypothesis|two-tailed|one-tailed|\bp-value", w):
            npv += 1
    res["n_pvalue_mentions"] = npv
    return res
