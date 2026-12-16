#!/usr/bin/env python3
"""CHECK 1 -- within-issuer consistency (EXEC, internal to the corpus).

For each release, extract 6 fact types from the release's OWN text:
  founding_year, hq_city, employee_headcount, store_location_count
  (stores/locations/restaurants/... AND customers/subscribers/... as two
  subtypes), revenue_period (a revenue figure tied to an explicit fiscal
  period), product_launch (a product name tied to a launch date).
Then, WITHIN each single-issuer `group` (see `is_single_issuer_group`
below), compare a release's fact against the SAME fact key stated in any
OTHER release from the same issuer. Agreement tolerance is documented per
fact type. Nothing here reads any other release's text when extracting a
release's OWN facts -- cross-release comparison happens only in
build_features.py, after every release's facts have been extracted
independently from its own text.

`group_column` note: `group` is mostly a single corporate issuer
(corporate_walmart, tesla, ir_tesla, ...) but a handful of tags are wire
distributors / analyst or ratings firms / trade media whose releases are
each about a DIFFERENT third-party subject (prnewswire carries Domino's,
Spring Health, FTX releases side by side; sec carries SEC enforcement
actions against many different companies; gartner/spglobal/moodys are
analyst notes about the market, not about Gartner/S&P/Moody's themselves).
Comparing "founding year" across two prnewswire releases would silently
compare two UNRELATED companies and call it "inconsistent" -- this is
excluded below (see EXCLUDE_GROUPS), verified by hand-reading samples from
every excluded group before writing the list.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "press"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "press_edgar"))
import figure_grammar  # noqa: E402 -- reuse the amount/period grammar built for press_edgar

from dateutil import parser as dtparser  # noqa: E402

# --------------------------------------------------------------------------
# issuer-identity gate
# --------------------------------------------------------------------------

# Wire distributors, analyst/ratings firms, trade media, and government
# enforcement/regulatory bodies whose OWN group tag does NOT correspond to a
# single fact-bearing corporate subject -- verified by reading >=2 sample
# releases from each tag (see notes/2026-09-11__vexec_press_deep.md).
EXCLUDE_GROUPS = {
    "prnewswire", "prnewswire.com", "businesswire.com", "globenewswire.com",
    "pcmag.com", "businessnewsdaily.com",
    "gartner", "spglobal", "moodys", "nasdaq",
    "sec", "sec.gov",
    "thecarconnection.com", "autonews.com", "motorauthority.com", "greencarreports.com",
    "wrestlinginc.com", "insurancejournal.com", "investmentnews.com", "benzinga.com",
    "seekingalpha.com", "zacks.com", "fool.com", "usmagazine.com", "eonline.com",
    "mobihealthnews.com", "npd.com", "creditcards.com", "nrf.com", "brewbound.com",
    "news.crunchbase.com",
}


def is_single_issuer_group(group):
    return group.lower() not in EXCLUDE_GROUPS


# --------------------------------------------------------------------------
# per-fact self-reference gate: "founded in 1995" / "headquartered in X" /
# a revenue figure are only meaningful restatement targets when the
# sentence is actually ABOUT the issuer itself, not some third party the
# issuer's release happens to mention (a partner, an acquisition target, an
# unrelated nonprofit). A single-issuer `group` tag does not guarantee
# every SENTENCE in its releases is self-referential -- verified against
# real false positives (a Microsoft release's "Founded in June 1995"
# referred to a different, unnamed-in-window organization, not Microsoft)
# during development; this gate is what fixes that class of error.
# --------------------------------------------------------------------------

_PREFIX_RE = re.compile(r"^(about_|corporate_|news_|ir_|media_|stories_|newsroom_|nvidianews_|abbott_|"
                        r"newscenter_|mediacenter_|press_|investor_|investors_|pressroom_|presscenter_|"
                        r"corporate_|biz_|adsknews_|entergy)")
_SUFFIX_RE = re.compile(r"(_mediaroom|\.com$|\.gov$|_press.*$|_investor.*$|_corp$)")
_ALIAS_OVERRIDES = {
    "about_fb": ["facebook", "meta"],
    "ge": ["general electric", "ge "],
    "att": ["at&t", "atandt", "at & t"],
    "news_aa": ["american airlines"],
    "up": ["union pacific"],
    "53": ["fifth third"],
    "wtwco": ["willis towers watson"],
    "pmi": ["philip morris"],
    "rtx": ["raytheon"],
    "cvshealth": ["cvs health", "cvs "],
    "swamedia": ["southwest airlines", "southwest "],
}


def _norm_alnum(s):
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def _group_alias_norms(group):
    g = group.lower()
    if g in _ALIAS_OVERRIDES:
        return [_norm_alnum(a) for a in _ALIAS_OVERRIDES[g]]
    g2 = _PREFIX_RE.sub("", g)
    g2 = _SUFFIX_RE.sub("", g2)
    norm = _norm_alnum(g2)
    return [norm] if len(norm) >= 3 else []


_SELF_REF_WORDS = re.compile(r"\b(we|our|us)\b", re.I)
# "the Company"/"the Corporation" deliberately excluded -- verified during
# development that this phrase very often refers to whichever THIRD-PARTY
# entity (an acquisition target, a portfolio company) is the sentence's own
# subject, not the issuer, e.g. an acquired company's boilerplate
# "...through the company's end-to-end suite of technologies" inside a
# Microsoft acquisition-announcement release.
_ALIAS_CACHE = {}
_SENT_BOUNDARY_RE = re.compile(r"[.!?][\"'”’]?\s*(?=[A-Z0-9])|\n+")


def sentence_window(text, start, end, pad=0):
    """Returns the SENTENCE containing text[start:end] (bounded by the
    nearest sentence-terminating punctuation on each side, +/- a small pad
    for cases like 'Founded in 2007, Flipkart has led...' where the fact is
    the sentence's leading clause). Deliberately tighter than a fixed
    character window -- see the module docstring: a fixed +/-120-char
    window let an ADJACENT sentence's "We're excited to announce..." leak
    into the self-reference check for a fact that was actually about an
    acquisition target's own history, not the issuer's."""
    left = 0
    for m in _SENT_BOUNDARY_RE.finditer(text, 0, start):
        left = m.end()
    right = len(text)
    m2 = _SENT_BOUNDARY_RE.search(text, end)
    if m2:
        right = m2.start()
    return text[max(0, left - pad):min(len(text), right + pad)]


def mentions_self(window, group):
    """True if `window` (a short text span around a fact) plausibly refers
    to `group`'s own issuer, via either the group's derived name alias or a
    first-person self-reference word.

    Short aliases (<=6 chars) are also real English words for several of
    our biggest single-issuer groups ("target", "delta", "ford", "up") --
    a bare alnum-normalized substring match on those false-positived on
    "the world's largest volume FORD dealership" (a Ford-BRAND dealer, not
    Ford Motor Company) during development. For short aliases we instead
    require a case-SENSITIVE, capitalized (or all-caps) whole-word match in
    the window's ORIGINAL casing -- press-release prose reliably capitalizes
    a company name ("Target", "Delta", "Ford", "GE") while the common-word
    usage that collides with it is reliably lowercase ("target audience",
    "afford", "on target"). Longer glued aliases (e.g. "cocacolacompany",
    "jpmorganchase") keep the alnum-normalized substring match, where
    accidental collision with an unrelated word is far less likely."""
    if _SELF_REF_WORDS.search(window):
        return True
    if group not in _ALIAS_CACHE:
        _ALIAS_CACHE[group] = _group_alias_norms(group)
    aliases = _ALIAS_CACHE[group]
    if not aliases:
        return False
    wn = _norm_alnum(window)
    for a in aliases:
        if len(a) <= 6:
            if re.search(rf"\b{re.escape(a.capitalize())}\b", window) or \
               re.search(rf"\b{re.escape(a.upper())}\b", window):
                return True
        elif a in wn:
            return True
    return False


# --------------------------------------------------------------------------
# shared helpers
# --------------------------------------------------------------------------

_MONTHS = figure_grammar._MONTHS  # noqa: SLF001 -- reuse the same month-name table
UNIT_MULT = {"thousand": 1e3, "million": 1e6, "billion": 1e9}


def _num(s):
    return float(s.replace(",", ""))


def _norm_city(raw):
    s = raw.strip().rstrip(",.").lower()
    s = re.sub(r"\s+", " ", s)
    return s


# --------------------------------------------------------------------------
# fact type 1: founding_year
# --------------------------------------------------------------------------

_FOUND_RE = re.compile(
    r"\b(?:founded|established|incorporated|was\s+formed|originally\s+founded)\b[^.;]{0,40}?"
    r"\b((?:19|20)\d{2})\b",
    re.I,
)


def extract_founding_year(text, group):
    out = []
    for m in _FOUND_RE.finditer(text):
        year = int(m.group(1))
        if not (1600 <= year <= 2026):
            continue
        window = sentence_window(text, m.start(), m.end())
        if not mentions_self(window, group):
            continue
        out.append({"fact_type": "founding_year", "key": ("founding_year",),
                    "value": year, "raw": m.group(0), "span": m.span()})
    return out


# --------------------------------------------------------------------------
# fact type 2: hq_city
# --------------------------------------------------------------------------

_HQ_RE = re.compile(
    r"(?:is\s+headquartered\s+in|headquartered\s+in|world\s+headquarters\s+(?:is\s+|are\s+)?in|"
    r"headquarters\s+(?:is|are)\s+(?:located\s+)?in|is\s+based\s+in)\s+"
    r"([A-Z][A-Za-z\'\-]+(?:\s+[A-Z][A-Za-z\'\-]+){0,2})",
)


def extract_hq_city(text, group):
    out = []
    for m in _HQ_RE.finditer(text):
        city_raw = m.group(1).rstrip(",.")
        # drop obviously-not-a-place trailing generic words a title-case run can pick up
        if city_raw.lower().split()[0] in {"the", "a", "an"}:
            continue
        window = sentence_window(text, m.start(), m.end())
        if not mentions_self(window, group):
            continue
        out.append({"fact_type": "hq_city", "key": ("hq_city",),
                    "value": _norm_city(city_raw), "raw": m.group(0), "span": m.span()})
    return out


# --------------------------------------------------------------------------
# fact type 3: employee_headcount
# --------------------------------------------------------------------------

_HEADCOUNT_RE = re.compile(
    r"(?:employs\s+(?:approximately|about|more\s+than|over|nearly)?\s*([\d][\d,]{2,})\s+"
    r"(?:people|employees|associates|workers|team\s+members)"
    r"|(?:approximately|about|more\s+than|over|nearly)?\s*([\d][\d,]{2,})\s+"
    r"(?:employees|associates)\b(?:\s+(?:worldwide|globally|around\s+the\s+world))?)",
    re.I,
)


def extract_employee_headcount(text, release_year):
    out = []
    for m in _HEADCOUNT_RE.finditer(text):
        raw_num = m.group(1) or m.group(2)
        val = _num(raw_num)
        if not (10 <= val <= 5_000_000):
            continue
        out.append({"fact_type": "employee_headcount",
                    "key": ("employee_headcount", release_year),
                    "value": val, "raw": m.group(0), "span": m.span()})
    return out


# --------------------------------------------------------------------------
# fact type 4: store / location / customer counts
# --------------------------------------------------------------------------

_PHYSICAL_NOUNS = "stores|locations|restaurants|branches|outlets|dealerships|offices|distribution\\s+centers|hotels|warehouses"
_SCALE_NOUNS = "customers|subscribers|members|users"
# Deliberately excludes nouns that are usually per-study/per-event/per-
# region counts rather than a stable company-wide total (patients,
# accounts, riders, passengers, hospitals, clinics, shareholders) -- these
# were tried during development and produced spurious "inconsistencies"
# comparing genuinely different referents (a clinical-trial cohort vs
# another trial's cohort; a holiday-weekend passenger count vs an annual
# figure). Kept close to the task's own examples: stores/locations/customers.

_SCALE_QUALIFIER_RE = re.compile(
    r"(?:approximately|about|more\s+than|over|nearly|roughly|worldwide|globally|"
    r"around\s+the\s+world|total\s+of|has\s+grown\s+to|now\s+has|serves)\s*$", re.I)
# subset-signaling verbs immediately before the number -- these describe an
# ACTION on a subset (stores opened/closed this period, customers restored
# after an outage), not the company-wide total, and are excluded even when
# a scale qualifier is also present ("close approximately 300 stores" is
# still a closure count, not the store total).
_SUBSET_VERB_RE = re.compile(
    r"\b(?:close|closing|closed|clos(?:e|ing)?|open(?:ing|ed)?|add(?:ing|ed)?|new|"
    r"restor(?:e|ing|ed)|impact(?:ing|ed)?|affect(?:ing|ed)?|lost|gained?|left|"
    r"onboard(?:ing|ed)?|sign(?:ing|ed)?\s+up)\s+(?:approximately|about|more\s+than|over|nearly|roughly|)?\s*$",
    re.I,
)

_COUNT_RE = re.compile(
    rf"\b([\d][\d,]*(?:\.\d+)?)\s*(million|billion|thousand)?\s+"
    rf"(?:{_PHYSICAL_NOUNS}|{_SCALE_NOUNS})\b",
    re.I,
)
_PHYSICAL_SET = {n.replace("\\s+", " ") for n in _PHYSICAL_NOUNS.split("|")}


def extract_store_customer_counts(text, release_year):
    out = []
    for m in _COUNT_RE.finditer(text):
        num_raw, unit = m.group(1), m.group(2)
        mult = UNIT_MULT.get((unit or "").lower(), 1.0)
        val = _num(num_raw) * mult
        noun_match = re.search(rf"({_PHYSICAL_NOUNS}|{_SCALE_NOUNS})\b", m.group(0), re.I)
        if not noun_match:
            continue
        noun = re.sub(r"\s+", " ", noun_match.group(1).lower())
        subtype = "physical" if noun.rstrip("s") in {n.rstrip("s") for n in _PHYSICAL_SET} else "scale"
        # require a scale-signaling qualifier immediately before the number
        # (approximately/more than/worldwide/...) OR a large-enough bare
        # value, so a per-region/per-quarter subset ("11 stores opened in
        # China this quarter") is not treated as a company-wide total.
        pre = text[max(0, m.start() - 25):m.start()]
        pre_wide = text[max(0, m.start() - 45):m.start()]
        if _SUBSET_VERB_RE.search(pre_wide):
            continue
        has_qualifier = bool(_SCALE_QUALIFIER_RE.search(pre))
        min_bare = 100 if subtype == "physical" else 10_000
        if not has_qualifier and val < min_bare:
            continue
        if val < 2:
            continue
        out.append({"fact_type": f"count_{subtype}_{noun.replace(' ', '_')}",
                    "key": ("count", noun, release_year),
                    "value": val, "raw": text[max(0, m.start() - 25):m.end()], "span": m.span()})
    return out


# --------------------------------------------------------------------------
# fact type 5: revenue tied to an explicit fiscal period (reuses the
# press_edgar figure grammar's amount/period parsers)
# --------------------------------------------------------------------------

_REVENUE_WORD_RE = re.compile(r"\b(?:revenue|net\s+sales)\b", re.I)
_NONGAAP_RE = re.compile(r"non-gaap|adjusted|pro\s*forma", re.I)


def extract_revenue_period(text, group):
    out = []
    for m in _REVENUE_WORD_RE.finditer(text):
        window_start = max(0, m.start() - 40)
        window_end = min(len(text), m.end() + 160)
        window = text[window_start:window_end]
        if _NONGAAP_RE.search(text[max(0, m.start() - 40):m.start()]):
            continue  # excluded, not a like-for-like GAAP figure -- see press_edgar precedent
        amt = figure_grammar.find_first_amount(window[m.start() - window_start:], require_unit=True)
        if amt is None:
            continue
        period = figure_grammar.parse_period(window)
        if period is None or period.get("year") is None:
            continue
        self_ref_window = sentence_window(text, m.start(), m.end())
        if not mentions_self(self_ref_window, group):
            continue  # avoid crediting a THIRD PARTY's revenue (e.g. an acquisition target
            # mentioned in the release) to this issuer's own restatement record
        key = ("revenue", period["type"], period["year"], period.get("quarter"))
        out.append({"fact_type": "revenue_period", "key": key,
                    "value": amt["value"], "raw": m.group(0) + " ... " + amt["raw"] + " ... " + period["raw"],
                    "span": m.span()})
    return out


# --------------------------------------------------------------------------
# fact type 6: product launch date
# --------------------------------------------------------------------------

_PRODUCT_TOKEN = r"[A-Z][A-Za-z0-9&\.\-]*(?:\s+[A-Z0-9][A-Za-z0-9&\.\-]*){0,3}"
_MONTH_NAME_RE = r"(January|February|March|April|May|June|July|August|September|October|November|December)"
_LAUNCH_DATE_RE = rf"(?:{_MONTH_NAME_RE}\s+\d{{1,2}},?\s+(\d{{4}})|{_MONTH_NAME_RE}\s+(\d{{4}})|(\d{{4}}))"

_LAUNCH_PATTERNS = [
    re.compile(rf"(?P<product>{_PRODUCT_TOKEN})\s+(?:was\s+)?(?:officially\s+)?launch(?:ed|es)\s+in\s+{_LAUNCH_DATE_RE}"),
    re.compile(rf"launch(?:ed|es|ing)\s+(?:of\s+)?(?:the\s+)?(?P<product>{_PRODUCT_TOKEN})\s+in\s+{_LAUNCH_DATE_RE}"),
    re.compile(rf"(?:introduced|unveiled|debuted)\s+(?:the\s+)?(?P<product>{_PRODUCT_TOKEN})\s+in\s+{_LAUNCH_DATE_RE}"),
]


def _parse_launch_date(m):
    groups = m.groups()
    # groups after 'product': month/day/year OR month/year OR bare year, 3 alternatives x components
    month_a, year_a, month_b, year_b, year_c = groups[-5:]
    if month_a and year_a:
        return {"year": int(year_a), "month": _MONTHS.get(month_a.lower())}
    if month_b and year_b:
        return {"year": int(year_b), "month": _MONTHS.get(month_b.lower())}
    if year_c:
        return {"year": int(year_c), "month": None}
    return None


def extract_product_launch(text):
    out = []
    for pat in _LAUNCH_PATTERNS:
        for m in pat.finditer(text):
            product_raw = m.group("product")
            date = _parse_launch_date(m)
            if date is None:
                continue
            prod_norm = re.sub(r"[^a-z0-9]+", " ", product_raw.lower()).strip()
            if len(prod_norm) < 3 or prod_norm in {"the", "our", "new", "this"}:
                continue
            out.append({"fact_type": "product_launch", "key": ("product_launch", prod_norm),
                        "value": date, "raw": m.group(0), "span": m.span()})
    return out


# --------------------------------------------------------------------------
# top-level extraction + agreement check
# --------------------------------------------------------------------------

def extract_all_facts(text, release_year, group):
    facts = []
    facts += extract_founding_year(text, group)
    facts += extract_hq_city(text, group)
    if release_year is not None:
        # time-gated fact types (a headcount/store-count legitimately grows
        # over the years) -- only extracted when we know which calendar
        # year to gate the cross-release comparison on; see values_agree().
        facts += extract_employee_headcount(text, release_year)
        facts += extract_store_customer_counts(text, release_year)
    facts += extract_revenue_period(text, group)
    facts += extract_product_launch(text)
    return facts


def values_agree(fact_type, v1, v2):
    """Deterministic agreement test per fact type, with a documented
    rounding/measurement tolerance. Returns True/False."""
    if fact_type == "founding_year":
        return v1 == v2
    if fact_type == "hq_city":
        return v1 == v2
    if fact_type == "employee_headcount":
        lo, hi = sorted((v1, v2))
        return (hi - lo) <= max(0.10 * hi, 250)
    if fact_type.startswith("count_physical_"):
        lo, hi = sorted((v1, v2))
        return (hi - lo) <= max(0.07 * hi, 5)
    if fact_type.startswith("count_scale_"):
        lo, hi = sorted((v1, v2))
        return (hi - lo) <= max(0.15 * hi, 5)
    if fact_type == "revenue_period":
        lo, hi = sorted((v1, v2))
        if hi == 0:
            return lo == hi
        return (hi - lo) <= max(0.02 * hi, 1e6)
    if fact_type == "product_launch":
        if v1["year"] != v2["year"]:
            return False
        if v1["month"] is not None and v2["month"] is not None:
            return v1["month"] == v2["month"]
        return True  # only one side has month precision -- year agreement is all we can check
    raise ValueError(fact_type)


def _dedup_key_value(fact):
    v = fact["value"]
    if fact["fact_type"] == "product_launch":
        return (v["year"], v["month"])
    if isinstance(v, float):
        return round(v, 2)
    return v


def compute_features(pop, date_map):
    """pop: DataFrame with id/text/group columns. date_map: id -> ISO date
    string (may be missing). Returns (features_df, audit_rows) where
    features_df has one row per release (id, group, is_single_issuer_group,
    n_restated_facts, share_restated_consistent, any_restated_inconsistent,
    checked_fact_types) and audit_rows is a list of dicts, one per
    inconsistent restatement pair found."""
    release_facts = {}
    release_year = {}
    for _, r in pop.iterrows():
        rid, text, grp = r["id"], r["text"], r["group"]
        dstr = date_map.get(rid)
        ry = None
        if dstr:
            try:
                ry = int(str(dstr)[:4])
            except ValueError:
                ry = None
        release_year[rid] = ry
        facts = extract_all_facts(text if isinstance(text, str) else "", ry, grp)
        seen, deduped = set(), []
        for f in facts:
            dk = (f["fact_type"], f["key"], _dedup_key_value(f))
            if dk in seen:
                continue
            seen.add(dk)
            deduped.append(f)
        release_facts[rid] = deduped

    key_index = {}  # (group, key) -> list of (release_id, fact)
    for _, r in pop.iterrows():
        rid, grp = r["id"], r["group"]
        if not is_single_issuer_group(grp):
            continue
        for f in release_facts[rid]:
            key_index.setdefault((grp, f["key"]), []).append((rid, f))

    rows, audit_rows = [], []
    for _, r in pop.iterrows():
        rid, grp = r["id"], r["group"]
        eligible = is_single_issuer_group(grp)
        n_restated = n_consistent = 0
        any_inconsistent = False
        checked_types = set()
        if eligible:
            for f in release_facts[rid]:
                others = [(orid, of) for orid, of in key_index.get((grp, f["key"]), []) if orid != rid]
                if not others:
                    continue
                n_restated += 1
                checked_types.add(f["fact_type"])
                agree_flags = []
                for orid, of in others:
                    agree = values_agree(f["fact_type"], f["value"], of["value"])
                    agree_flags.append(agree)
                    if not agree:
                        audit_rows.append({
                            "release_id": rid, "group": grp, "fact_type": f["fact_type"],
                            "key": str(f["key"]), "this_value": str(f["value"]), "this_raw": f["raw"],
                            "other_release_id": orid, "other_value": str(of["value"]), "other_raw": of["raw"],
                            "verdict": "inconsistent",
                        })
                if all(agree_flags):
                    n_consistent += 1
                else:
                    any_inconsistent = True
        rows.append({
            "id": rid, "group": grp, "is_single_issuer_group": eligible,
            "n_restated_facts": n_restated if eligible else 0,
            "share_restated_consistent": (n_consistent / n_restated) if n_restated > 0 else float("nan"),
            "any_restated_inconsistent": (float(any_inconsistent) if n_restated > 0 else float("nan")),
            "checked_fact_types": ",".join(sorted(checked_types)),
        })
    import pandas as pd  # local import -- keeps this module dependency-light for pure-extraction use
    return pd.DataFrame(rows), audit_rows
