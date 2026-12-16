#!/usr/bin/env python3
"""V-exec patents claim-level ("patents_verdict (claim-fell)") feature builder.

Population / anchors (see notes/2026-09-10__vexec_patents.md and the audit at
notes/2026-09-10__vexec_audit.md sec 3.2/5.8/A.7/"4. Per-cell data anchors"):
  - methods/taste_decomposition/data_cache/patents_option3_claims_slim.jsonl
    (59,937 rows; app_id, claim_num, element, label, rejection_type, n_refs,
    n_disclose, gold_disclose). ONE ROW = one claim. `app_id` = the group key
    (a patent application can contribute several claim rows).
  - This file is row-order-aligned (verified by datasets/patents/audit_regroup_va.py
    and methods/taste_decomposition/patents_verdict_layer1.py: 0/59,937
    alignment mismatches on shared fields) with notebooks/data/patents_va_features.csv,
    which carries the existing (inadmissible) 7-column lexical-overlap V bank.
    Neither file has an explicit row-id column; row identity in every consumer
    script in this repo IS the 0-based file position. We use that same
    convention here: `row_id` = 0-based line index into patents_option3_claims_slim.jsonl.

Only `app_id`, `claim_num` (used to key lookups / test precedence, NEVER
emitted as a model feature -- see checks.py docstring landmine note), and
`element` (the claim's own text) are read. `label`, `rejection_type`,
`n_refs`, `n_disclose`, `gold_disclose` are never touched by this script.

Writes:
  - outputs/vexec/patents/features.parquet
  - outputs/vexec/patents/manifest.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import checks  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[3]
CLAIMS_PATH = REPO_ROOT / "methods/taste_decomposition/data_cache/patents_option3_claims_slim.jsonl"
LABELS_CSV_PATH = REPO_ROOT / "notebooks/data/patents_va_features.csv"  # for readout.py only
OUT_DIR = REPO_ROOT / "outputs/vexec/patents"
FEATURES_PATH = OUT_DIR / "features.parquet"
MANIFEST_PATH = OUT_DIR / "manifest.json"

_NAN = float("nan")


def b2f(x):
    """bool/None -> 1.0/0.0/NaN float, for a parquet-friendly numeric column."""
    if x is None:
        return _NAN
    return 1.0 if x else 0.0


def main():
    rows = []
    with open(CLAIMS_PATH) as fh:
        for line in fh:
            rows.append(json.loads(line))
    n = len(rows)
    print(f"loaded {n} claim rows from {CLAIMS_PATH.relative_to(REPO_ROOT)}")

    # ---- pass 1: per-application indices over the CORPUS AS SAMPLED --------
    # app_text[app][claim_num]  = element text (first occurrence; verified
    #                             0 conflicting-text duplicates in this file)
    # app_dep[app][claim_num]   = checks.extract_dependency(...) on that text
    app_text = {}
    app_dep = {}
    n_dup_pairs = 0
    n_dup_conflict = 0
    seen_pairs = {}
    for r in rows:
        app_id, cn, el = r["app_id"], r["claim_num"], r["element"]
        key = (app_id, cn)
        if key in seen_pairs:
            n_dup_pairs += 1
            if seen_pairs[key] != el:
                n_dup_conflict += 1
            continue
        seen_pairs[key] = el
        app_text.setdefault(app_id, {})[cn] = el
        app_dep.setdefault(app_id, {})[cn] = checks.extract_dependency(el, cn)

    app_claimnums = {app: sorted(d.keys()) for app, d in app_text.items()}

    # per-application claim_numbering_contiguous (1..max, no gaps) computed
    # over the CLAIM NUMBERS PRESENT IN THIS CORPUS SAMPLE -- see the coverage
    # caveat in checks.py / notes: with a sampled subset (mean 2.79 claims per
    # app here) this is dominated by sampling density, not real numbering
    # defects, and is reported as such.
    app_contig = {}
    app_nclaims = {}
    for app, nums in app_claimnums.items():
        uniq = sorted(set(nums))
        app_nclaims[app] = len(uniq)
        app_contig[app] = bool(uniq) and uniq == list(range(1, uniq[-1] + 1))

    print(f"applications: {len(app_text)}; duplicate (app_id,claim_num) pairs: {n_dup_pairs} "
          f"(text-conflicting: {n_dup_conflict})")

    # ---- memoized ancestor walks (indefinite-antecedent windows, depth) ----
    indef_cache = {}

    def ancestor_indefinite_windows(app_id, cn, visited=None):
        key = (app_id, cn)
        if key in indef_cache:
            return indef_cache[key]
        if visited is None:
            visited = set()
        if key in visited:
            return set()
        visited = visited | {key}
        info = app_dep.get(app_id, {}).get(cn)
        windows = set()
        if info is not None:
            for t in info["dep_targets"]:
                t_text = app_text.get(app_id, {}).get(t)
                if t_text is None:
                    continue
                windows |= checks.extract_indefinite_windows(t_text)
                windows |= ancestor_indefinite_windows(app_id, t, visited)
        indef_cache[key] = windows
        return windows

    depth_cache = {}

    def claim_depth(app_id, cn, visited=None):
        """Returns (depth, censored). depth=0 for independent claims.
        For a dependent claim, 1 + depth(representative parent), where the
        representative parent is the SMALLEST referenced claim number
        (documented simplification for the rare multiply-dependent case --
        290/59,937 rows). `censored`=True means the chain was cut short by a
        target missing from the sampled corpus (lower bound only)."""
        key = (app_id, cn)
        if key in depth_cache:
            return depth_cache[key]
        if visited is None:
            visited = set()
        if key in visited:
            depth_cache[key] = (0, True)
            return depth_cache[key]
        visited = visited | {key}
        info = app_dep.get(app_id, {}).get(cn)
        if info is None or not info["is_dependent"]:
            depth_cache[key] = (0, False)
            return depth_cache[key]
        targets = info["dep_targets"]
        if not targets:
            depth_cache[key] = (1, True)
            return depth_cache[key]
        rep = min(targets)
        if rep not in app_text.get(app_id, {}):
            depth_cache[key] = (1, True)
            return depth_cache[key]
        d, censored = claim_depth(app_id, rep, visited)
        depth_cache[key] = (d + 1, censored)
        return depth_cache[key]

    # ---- pass 2: per-row feature computation --------------------------------
    _TRANSITION_RE = __import__("re").compile(
        r"\b(?:comprising|consisting\s+essentially\s+of|consisting\s+of|wherein)\b", __import__("re").I
    )

    out_rows = []
    for row_id, r in enumerate(rows):
        app_id, cn, el = r["app_id"], r["claim_num"], r["element"]
        info = checks.extract_dependency(el, cn)
        is_dependent = info["is_dependent"]
        is_multiple = info["is_multiple"]
        is_omnibus = info["is_omnibus"]
        targets = info["dep_targets"]
        n_dependent_refs = len(targets)

        own_head = checks.preamble_head_noun(el)
        own_cat = checks.preamble_category(own_head)

        if not is_dependent:
            dep_precedes = None
            dep_target_present = None
            dep_category_compatible = None
            dependency_resolves = None
        elif not targets:
            # pathological omnibus on claim_num<=1: nothing to resolve
            dep_precedes = None
            dep_target_present = None
            dep_category_compatible = None
            dependency_resolves = None
        else:
            dep_precedes = all(t < cn for t in targets)
            present_targets = [t for t in targets if t in app_text.get(app_id, {})]
            dep_target_present = len(present_targets) == len(targets)
            if present_targets:
                cats = [checks.preamble_category(checks.preamble_head_noun(app_text[app_id][t]))
                        for t in present_targets]
                resolvable = (own_cat is not None) and all(c is not None for c in cats)
                dep_category_compatible = (all(c == own_cat for c in cats) if resolvable else None)
            else:
                dep_category_compatible = None

            if not dep_precedes:
                dependency_resolves = False
            elif not dep_target_present:
                dependency_resolves = None
            elif dep_category_compatible is None:
                dependency_resolves = None
            else:
                dependency_resolves = dep_category_compatible

        if not is_multiple:
            no_multi_on_multi = None
        else:
            present_targets = [t for t in targets if t in app_text.get(app_id, {})]
            checked_any = False
            any_target_multiple = False
            for t in present_targets:
                t_info = app_dep.get(app_id, {}).get(t)
                if t_info is None:
                    continue
                checked_any = True
                if t_info["is_multiple"]:
                    any_target_multiple = True
            no_multi_on_multi = (not any_target_multiple) if checked_any else None

        prior_windows = ancestor_indefinite_windows(app_id, cn)
        matches = checks.definite_phrase_matches(el, prior_windows)
        n_definite = len(matches)
        if n_definite == 0:
            antecedent_share = None
            any_missing_antecedent = None
        else:
            n_ok = sum(1 for m in matches if m["has_antecedent"])
            antecedent_share = n_ok / n_definite
            any_missing_antecedent = (n_ok < n_definite)

        depth, depth_censored = claim_depth(app_id, cn)

        indep_transition = None if is_dependent else bool(_TRANSITION_RE.search(el))

        out_rows.append({
            "row_id": row_id,
            "app_id": app_id,
            "claim_num_DEBUG_ONLY": cn,  # never a model feature -- see checks.py docstring
            "is_dependent": b2f(is_dependent),
            "is_multiple_dependent": b2f(is_multiple),
            "is_omnibus_reference": b2f(is_omnibus),
            "n_dependent_refs": float(n_dependent_refs),
            "dep_precedes": b2f(dep_precedes),
            "dep_target_present_in_corpus": b2f(dep_target_present),
            "dep_category_compatible": b2f(dep_category_compatible),
            "dependency_resolves": b2f(dependency_resolves),
            "no_multiple_dependency_on_multiple": b2f(no_multi_on_multi),
            "n_definite_phrases": float(n_definite),
            "antecedent_basis_share": antecedent_share if antecedent_share is not None else _NAN,
            "any_missing_antecedent": b2f(any_missing_antecedent),
            "claim_depth": float(depth),
            "claim_depth_censored": b2f(depth_censored),
            "independent_claim_has_transition": b2f(indep_transition),
            "own_preamble_category": own_cat if own_cat is not None else "unresolved",
            "app_n_claims_in_corpus": float(app_nclaims[app_id]),
            "app_claim_numbering_contiguous_in_corpus": b2f(app_contig[app_id]),
        })

    feat = pd.DataFrame(out_rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    feat.to_parquet(FEATURES_PATH, index=False)
    print(f"wrote {FEATURES_PATH} ({len(feat)} rows, {len(feat.columns)} cols)")

    # ---------------------------------------------------------------- manifest
    def cov(col):
        """share of rows with a non-null / non-NaN value in `col`."""
        s = feat[col]
        if s.dtype == object:
            return float((s != "unresolved").mean())
        return float(s.notna().mean())

    def pos_share(col):
        return float((feat[col] > 0).mean())

    manifest = {
        "population_file": str(CLAIMS_PATH.relative_to(REPO_ROOT)),
        "row_id_column": "row_id",
        "group_column": "app_id",
        "label_source": "label field of the SAME population file (pos=claim fell/rejected, "
                         "neg=did not); read ONLY by readout.py to compute AUC, never here",
        "n_claims": n,
        "n_applications": len(app_text),
        "duplicate_app_claimnum_pairs_in_corpus": n_dup_pairs,
        "duplicate_pairs_with_conflicting_text": n_dup_conflict,
        "data_completeness_caveat": (
            "patents_option3_claims_slim.jsonl contains a SAMPLED subset of each "
            "application's claims (mean {:.2f} claims/app over {} apps; the modal app "
            "has exactly 1 claim in this corpus), not the complete filed claim set. "
            "Every cross-claim check below is corpus-coverage-limited: a referenced "
            "claim number 'missing from corpus' usually means 'not sampled into this "
            "file', not 'does not exist in the real application'. Checks report NaN "
            "(not False) when a needed lookup is unavailable."
        ).format(n / len(app_text), len(app_text)),
        "columns": {
            "row_id": {"class": "ID", "procedure": "0-based line index into patents_option3_claims_slim.jsonl (this population has no on-disk id column; every consumer script in this repo keys rows by file position -- verified identical row order against notebooks/data/patents_va_features.csv, 0/59,937 mismatches per audit_regroup_va.py).", "inputs": "file position", "coverage": 1.0},
            "app_id": {"class": "METADATA", "procedure": "patent application id, verbatim from the population file. Used ONLY as the GroupKFold split key, never as a model feature.", "inputs": "population file", "coverage": 1.0},
            "claim_num_DEBUG_ONLY": {"class": "METADATA (forbidden as a feature)", "procedure": "the claim's own printed ordinal number. Carried for debugging/provenance ONLY -- patents_verdict_layer1.py's own special_rule flags this exact cell's dense-model AUC (.7965) as driven 70-85% by the printed claim ordinal number, a known construction artifact unrelated to claim quality. NEVER fed to any model in readout.py.", "inputs": "population file", "coverage": 1.0},
            "is_dependent": {"class": "SURFACE", "procedure": "1.0 if a dependency connector ('of'/'according to'/'as in'/'as claimed in'/'as set forth in'/'as recited in'/'as defined in'/'as described in'/'in accordance with'/'claimed in'/'per') immediately followed by '[any [one] of] [the] claim(s)' (explicit numbers or an omnibus 'preceding claims' reference) is found anywhere in the claim's own text; else 0.0. Detection only -- SURFACE.", "inputs": "element", "coverage": 1.0},
            "is_multiple_dependent": {"class": "SURFACE", "procedure": "1.0 if the dependency reference names (or, for an omnibus 'preceding claims' reference, implies) more than one target claim number; else 0.0 (independent claims and single-dependent claims both 0.0).", "inputs": "element", "coverage": 1.0},
            "is_omnibus_reference": {"class": "SURFACE", "procedure": "1.0 if the dependency is an omnibus reference to 'any of the preceding claims' with no explicit claim numbers (expanded by convention to range(1, claim_num)); else 0.0.", "inputs": "element", "coverage": 1.0},
            "n_dependent_refs": {"class": "SURFACE", "procedure": "count of distinct referenced target claim numbers (0 for independent claims; 1 for an ordinary single dependency; >1 for an explicit or omnibus multiple-dependent claim).", "inputs": "element", "coverage": 1.0},
            "dep_precedes": {"class": "EXEC", "procedure": "37 CFR 1.75(c)/35 U.S.C. 112(d) precedence rule: for a dependent claim, TRUE iff every referenced target claim number is strictly less than this claim's own claim_num. Computable from claim numbers alone (does NOT require the target's text to be present in corpus) -- 100% coverage among dependent claims with a resolvable target list. NaN for independent claims (n/a) and for the rare omnibus-on-claim<=1 pathological case (no targets to check).", "inputs": "element + own claim_num", "coverage": cov("dep_precedes")},
            "dep_target_present_in_corpus": {"class": "SURFACE (corpus-availability diagnostic, not a legal fact)", "procedure": "TRUE iff EVERY referenced target claim number exists as a claim_num of the SAME app_id elsewhere in this SAMPLED corpus. This is a data-availability indicator, not a certification that the claim does/doesn't exist in the real filed application (see data_completeness_caveat above) -- gates whether dep_category_compatible / dependency_resolves can be fully certified.", "inputs": "element + corpus claim_num index for app_id", "coverage": cov("dep_target_present_in_corpus")},
            "dep_category_compatible": {"class": "EXEC", "procedure": "TRUE iff this claim's own preamble head-noun category (process vs. other; see checks.preamble_category) matches the preamble category of EVERY present referenced target. Defined only when >=1 target is present in corpus AND both this claim's and the target's preamble head nouns resolve (leading article + noun phrase pattern found).", "inputs": "element + target element(s)", "coverage": cov("dep_category_compatible")},
            "dependency_resolves": {"class": "EXEC", "procedure": "STEP 1a combined check: NaN if not dependent (n/a); FALSE if dep_precedes is FALSE (formal violation, certifiable regardless of corpus completeness); NaN if dep_precedes holds but >=1 referenced target is missing from corpus (existence/category cannot be certified); else = dep_category_compatible. A TRUE here certifies: the referenced claim number precedes this claim, is present in the sampled corpus, and shares this claim's broad statutory-category bucket.", "inputs": "element + corpus", "coverage": cov("dependency_resolves")},
            "no_multiple_dependency_on_multiple": {"class": "EXEC", "procedure": "37 CFR 1.75(c) prohibition check: for a multiple-dependent claim, TRUE iff NONE of its referenced targets that are present in corpus is ITSELF a multiple-dependent claim. NaN if this claim is not multiply dependent (n/a), or if none of its targets are present in corpus (cannot check).", "inputs": "element + target element(s)", "coverage": cov("no_multiple_dependency_on_multiple")},
            "n_definite_phrases": {"class": "SURFACE", "procedure": "count of 'the X'/'said X' definite noun-phrase occurrences in the claim's own text (regex: (the|said) + up to 3 following word tokens). Phrase SEGMENTATION is a heuristic (see checks.py); the count itself is a deterministic regex count -- SURFACE.", "inputs": "element", "coverage": 1.0},
            "antecedent_basis_share": {"class": "EXEC-lite", "procedure": "share of this claim's definite ('the X'/'said X') phrases for which a normalized-matching indefinite antecedent ('a X'/'an X'/'at least one X', same 1-3-token trailing window after lowercase+hyphen-removal+naive plural-stripping) is found EARLIER -- either earlier in this same claim's own text, or anywhere in the text of ancestor claims that are present in the sampled corpus (walking the dependency chain via dep_targets, recursively, memoized). NaN when n_definite_phrases==0. The MATCHING itself is deterministic; phrase BOUNDARY detection is a documented regex heuristic (task spec: 'EXEC-lite; document carefully'). Corpus-coverage-limited: a missing ancestor claim can only understate this share (an antecedent introduced in a claim we don't have is invisible to the check) -- see notes for the immediate-parent-presence rate.", "inputs": "element + ancestor element(s) present in corpus", "coverage": cov("antecedent_basis_share")},
            "any_missing_antecedent": {"class": "EXEC-lite", "procedure": "1.0 if at least one definite phrase on this claim has NO antecedent found (own text + available ancestor chain); else 0.0. NaN when n_definite_phrases==0.", "inputs": "element + ancestor element(s)", "coverage": cov("any_missing_antecedent")},
            "claim_depth": {"class": "SURFACE", "procedure": "dependency-chain depth as resolvable within the sampled corpus: 0 for an independent claim; else 1 + claim_depth(representative parent), where the representative parent is the SMALLEST referenced claim number (documented simplification for the 290/59,937 multiply-dependent rows). Chain walk stops (censored, see claim_depth_censored) when the representative parent's text is not present in corpus -- in that case claim_depth is a LOWER BOUND on the true depth, not the exact value.", "inputs": "element + ancestor element(s) present in corpus", "coverage": 1.0},
            "claim_depth_censored": {"class": "SURFACE (diagnostic)", "procedure": "1.0 if the claim_depth chain walk was cut short by a representative-parent claim missing from the sampled corpus (i.e. claim_depth above is a lower bound, not exact); 0.0 if the chain resolved all the way to an independent-claim root within corpus.", "inputs": "element + ancestor element(s)", "coverage": 1.0},
            "independent_claim_has_transition": {"class": "EXEC-formal", "procedure": "for an INDEPENDENT claim only: TRUE iff the claim's own text contains one of the standard transitional phrases ('comprising', 'consisting of', 'consisting essentially of', 'wherein') anywhere in its body -- a basic MPEP 2111.03 claim-drafting formality. NaN for dependent claims (out of scope for this check per the task spec).", "inputs": "element", "coverage": cov("independent_claim_has_transition")},
            "own_preamble_category": {"class": "SURFACE (debug)", "procedure": "this claim's own preamble head-noun bucket ('process' or 'other'), or 'unresolved' if no leading article/noun-phrase pattern was found. Kept for inspection; not itself fed to the readout as a numeric column (categorical; the EXEC comparison already consumes it via dep_category_compatible).", "inputs": "element", "coverage": cov("own_preamble_category")},
            "app_n_claims_in_corpus": {"class": "METADATA (coverage diagnostic)", "procedure": "count of distinct claim_num values present for this app_id in the SAMPLED corpus (NOT the true filed claim count -- see data_completeness_caveat). Reported so app_claim_numbering_contiguous_in_corpus can be read in context.", "inputs": "corpus claim_num index for app_id", "coverage": 1.0},
            "app_claim_numbering_contiguous_in_corpus": {"class": "EXEC (validity heavily corpus-limited -- see caveat)", "procedure": (
                "STEP 1d, computed per application and broadcast to every claim row of that application: "
                "TRUE iff the set of claim_num values present for this app_id in the SAMPLED CORPUS equals "
                "exactly the range 1..max(claim_num) with no gaps (duplicates within the corpus never "
                "conflict in text here -- 0/{} duplicate pairs have differing element text -- so are not "
                "treated as a numbering defect). CAVEAT: because the corpus samples a subset of each "
                "application's real filed claims (mean {:.2f}/app), this is dominated by SAMPLING DENSITY, "
                "not genuine claim-numbering defects, and should be read as a corpus-completeness indicator "
                "rather than a drafting-quality signal -- see notes/2026-09-10__vexec_patents.md."
            ).format(n_dup_pairs, n / len(app_text)), "inputs": "corpus claim_num index for app_id", "coverage": 1.0},
        },
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))
    print(f"wrote {MANIFEST_PATH}")
    print(feat.describe(include="all").T[["count"]])


if __name__ == "__main__":
    main()
