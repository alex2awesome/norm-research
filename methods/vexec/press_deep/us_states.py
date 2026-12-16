#!/usr/bin/env python3
"""US state name / USPS code / FIPS code table -- hand-built from general
knowledge (all 50 states + DC), used by check2_gov_stats.py to (a) detect
when an "unemployment rate" claim is state-scoped rather than national, and
(b) build BLS LAUS state series ids (LASST<FIPS2><...>3) if state-level
coverage in the corpus justifies querying them.
"""

STATE_FIPS = {
    "alabama": "01", "alaska": "02", "arizona": "04", "arkansas": "05",
    "california": "06", "colorado": "08", "connecticut": "09", "delaware": "10",
    "district of columbia": "11", "florida": "12", "georgia": "13", "hawaii": "15",
    "idaho": "16", "illinois": "17", "indiana": "18", "iowa": "19", "kansas": "20",
    "kentucky": "21", "louisiana": "22", "maine": "23", "maryland": "24",
    "massachusetts": "25", "michigan": "26", "minnesota": "27", "mississippi": "28",
    "missouri": "29", "montana": "30", "nebraska": "31", "nevada": "32",
    "new hampshire": "33", "new jersey": "34", "new mexico": "35", "new york": "36",
    "north carolina": "37", "north dakota": "38", "ohio": "39", "oklahoma": "40",
    "oregon": "41", "pennsylvania": "42", "rhode island": "44", "south carolina": "45",
    "south dakota": "46", "tennessee": "47", "texas": "48", "utah": "49",
    "vermont": "50", "virginia": "51", "washington": "53", "west virginia": "54",
    "wisconsin": "55", "wyoming": "56",
}

STATE_NAMES = sorted(STATE_FIPS.keys(), key=len, reverse=True)  # longest-first for regex alternation
