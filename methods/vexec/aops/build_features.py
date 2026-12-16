#!/usr/bin/env python3
"""STEPS 1-3: build the AoPS 'editorial approach' V-exec feature table.

Population: datasets/math/aops/va/population.csv.gz (5,202 rows / 606
problems; id=row_id, group=problem, label=judgement -- same-approach-as-
editorial curation flag). Reference answers: datasets/math/aops/wiki/
answer_keys.parquet (4,085 problems; AIME keys are a value, AMC10/12/8 keys
are a multiple-choice LETTER -- resolved to a value via the answer-choice
list embedded in the problem's OWN `statement`, see answer_match.parse_amc_choices).

Every feature reads ONLY `body` (the forum post) and, for the AMC choice map,
`statement` (the problem, not the label) plus the external answer_keys.parquet
reference. `judgement`, `is_correct`/`has_answer` (old LLM-judge proxies) and
`p_ed` (old learned register score) are NEVER read here -- Step 4's readout
script re-derives them ONLY for the (iv) reference/reproduction arm, from a
separate file, and still never feeds them into this feature table.

Outputs:
  - outputs/vexec/aops/features.parquet
  - outputs/vexec/aops/manifest.json  (column -> {class, procedure, inputs, coverage})
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import answer_match as am  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[3]
POP_PATH = REPO_ROOT / "datasets/math/aops/va/population.csv.gz"
KEYS_PATH = REPO_ROOT / "datasets/math/aops/wiki/answer_keys.parquet"
OUT_DIR = REPO_ROOT / "outputs/vexec/aops"
FEATURES_PATH = OUT_DIR / "features.parquet"
MANIFEST_PATH = OUT_DIR / "manifest.json"


def main():
    pop = pd.read_csv(POP_PATH, dtype={"row_id": str})
    keys = pd.read_parquet(KEYS_PATH)
    key_idx = am.build_problem_key_index(keys, pop)

    rows = []
    for _, r in pop.iterrows():
        problem = r["problem"]
        body = r["body"] if isinstance(r["body"], str) else ""
        pk = key_idx.get(problem)
        contest = pk.contest if pk else None
        key_available = bool(pk and pk.key_available)
        amc_choice_available = bool(pk and pk.amc_choice_map_available)

        ext = am.extract_final_answer(body, contest=contest)
        has_extract = ext.raw is not None

        matches_key = float("nan")
        matches_key_strict = float("nan")
        normalizer_used = None
        if key_available and has_extract:
            mr = am.compare_to_targets(ext.raw, pk.key_targets)
            matches_key = float(mr.loose) if mr.loose is not None else float("nan")
            matches_key_strict = float(mr.strict) if mr.strict is not None else float("nan")
            normalizer_used = mr.normalizer_used

        share, n_frag, n_frag_ok = am.latex_compiles_share(body)
        unbalanced = am.unbalanced_braces_or_envs(body)

        rows.append({
            "row_id": r["row_id"],
            "problem": problem,
            "group": r["group"],
            "judgement": r["judgement"],
            "contest": contest,
            "key_available": key_available,
            "amc_choice_map_available": amc_choice_available,
            "n_boxed": ext.n_boxed,
            "has_extractable_answer": has_extract,
            "extraction_method": ext.method,
            "extracted_answer_raw": ext.raw,
            "answer_matches_key": matches_key,
            "answer_matches_key_strict": matches_key_strict,
            "answer_norm_method": normalizer_used,
            "n_math_fragments": n_frag,
            "n_math_fragments_parsed": n_frag_ok,
            "latex_compiles_share": share,
            "unbalanced_braces_or_envs": float(unbalanced),
        })

    feat = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    feat.to_parquet(FEATURES_PATH, index=False)

    n = len(feat)

    def cov(col):
        return float(feat[col].notna().mean())

    def rate(col):
        return float(feat[col].astype(float).mean())

    manifest = {
        "population_file": str(POP_PATH.relative_to(REPO_ROOT)),
        "answer_keys_file": str(KEYS_PATH.relative_to(REPO_ROOT)),
        "row_id_column": "row_id",
        "group_column": "group",
        "label_column": "judgement",
        "n_rows": n,
        "n_problems": int(feat["problem"].nunique()),
        "key_join": "answer_keys.variant + '#' + answer_keys.problem_n == population.problem; "
                    "AIME key = a value (compared directly); AMC10/12/8 key is the multiple-"
                    "choice LETTER, resolved to a value via an answer-choice map parsed from "
                    "the problem's own `statement` (answer_match.parse_amc_choices) -- both the "
                    "letter and (if parsed) its mapped value are accepted targets. "
                    "answer_keys rows with is_valid==False (4/4085, ambiguous/voided problems) "
                    "are excluded from key_available.",
        "coverage_summary": {
            "key_available_rate": rate("key_available"),
            "n_problems_with_key": int(sum(1 for p in pop["problem"].unique() if key_idx.get(p) and key_idx[p].key_available)),
            "amc_choice_map_available_rate_among_amc_keyed": (
                float(feat.loc[feat["contest"].isin(["AMC10", "AMC12", "AMC8"]) & feat["key_available"], "amc_choice_map_available"].mean())
                if (feat["contest"].isin(["AMC10", "AMC12", "AMC8"]) & feat["key_available"]).any() else None
            ),
            "has_extractable_answer_rate": rate("has_extractable_answer"),
            "has_extractable_answer_rate_among_keyed": (
                float(feat.loc[feat["key_available"], "has_extractable_answer"].mean())
                if feat["key_available"].any() else None
            ),
            "checkable_rate": float((feat["key_available"] & feat["has_extractable_answer"]).mean()),
            "answer_matches_key_rate_among_checkable": (
                float(feat["answer_matches_key"].mean(skipna=True))
            ),
            "answer_matches_key_strict_rate_among_checkable": (
                float(feat["answer_matches_key_strict"].mean(skipna=True))
            ),
            "extraction_method_counts": feat["extraction_method"].fillna("none").value_counts().to_dict(),
            "answer_norm_method_counts": feat["answer_norm_method"].fillna("none").value_counts().to_dict(),
            "latex_compiles_share_coverage": cov("latex_compiles_share"),
            "unbalanced_braces_or_envs_rate": rate("unbalanced_braces_or_envs"),
        },
        "columns": {
            "row_id": {"class": "ID", "procedure": "row identifier, verbatim from population.csv `row_id`.", "inputs": "population.csv.gz", "coverage": 1.0},
            "problem": {"class": "METADATA", "procedure": "AoPS problem key (e.g. '1983_AIME#10'); joined against answer_keys.parquet.", "inputs": "population.csv.gz", "coverage": 1.0},
            "group": {"class": "METADATA", "procedure": "GroupKFold split key (== problem). Never a feature.", "inputs": "population.csv.gz", "coverage": 1.0},
            "judgement": {"class": "LABEL", "procedure": "the cell's same-approach-as-editorial curation label. Carried through ONLY for readout.py's AUC computation; never used as a feature input.", "inputs": "population.csv.gz", "coverage": 1.0},
            "contest": {"class": "DIAGNOSTIC", "procedure": "contest family (AIME/AMC10/AMC12/AMC8/None) resolved from answer_keys.parquet; audit field only, not a model feature (it is entirely a function of `problem`, itself in the population, so this is input-side, but it is excluded from every model arm to avoid a free proxy for contest era/difficulty).", "inputs": "answer_keys.parquet", "coverage": 1.0},
            "key_available": {"class": "COVERAGE", "procedure": "True iff `problem` joins to a valid (is_valid==True) row of answer_keys.parquet (AIME: has a value; AMC: has >=1 valid choice letter). Coverage indicator, not itself a certification of anything about the post.", "inputs": "answer_keys.parquet", "coverage": 1.0},
            "amc_choice_map_available": {"class": "DIAGNOSTIC", "procedure": "for AMC-family problems only: whether >=4 clean (LETTER, value) markers were parsed from the problem `statement` (answer_match.parse_amc_choices). Determines whether an AMC row's target set includes a numeric/expression value in addition to the bare key letter.", "inputs": "population.csv.gz `statement`", "coverage": 1.0},
            "n_boxed": {"class": "SURFACE", "procedure": "count of balanced \\boxed{...} occurrences in `body` (brace-depth walk, ported from _ref_aops_instruct/tools/export_hf.py:extract_last_boxed, generalized to count all occurrences). A count of a text feature, not itself a certification.", "inputs": "population.csv.gz `body`", "coverage": 1.0},
            "has_extractable_answer": {"class": "SURFACE", "procedure": "True iff a final-answer candidate was found by ANY of the priority-ordered deterministic extractors: \\boxed, \\fbox, an 'answer is ...' phrase, the RHS of the last '=' in the last displayed/inline math fragment, a bold (\\textbf/\\mathbf/**) number, or (AIME only, lowest priority) a bare 1-3 digit integer in the last 200 chars. Coverage indicator for whether the EXEC check below is even attempted on this row.", "inputs": "population.csv.gz `body`", "coverage": 1.0},
            "extraction_method": {"class": "DIAGNOSTIC", "procedure": "which extractor above fired (boxed/fbox/answer_phrase/trailing_equals/bold/bare_integer_aime_fallback/None).", "inputs": "population.csv.gz `body`", "coverage": 1.0},
            "extracted_answer_raw": {"class": "DIAGNOSTIC", "procedure": "the raw (un-normalized) extracted text; audit-only.", "inputs": "population.csv.gz `body`", "coverage": cov("extracted_answer_raw")},
            "answer_matches_key": {"class": "EXEC", "procedure": "deterministic certification that the extracted final answer equals the reference answer_keys.parquet target, escalating on a normalized-string mismatch to (a) numeric equivalence (int/decimal/fraction parse, tolerance 1e-9) and (b) sympy symbolic equivalence (sympy.parsing.latex.parse_latex_lark on both sides, simplify(lhs-rhs)==0) when both sides parse. Normalization: strip $/\\(\\)/\\[\\] wrappers, \\left/\\right, \\dfrac/\\tfrac->\\frac, \\equal{}/\\plus{}/\\minus{} (legacy AoPS forum macros for =/+/-), unwrap \\text{}/\\mathrm{}/\\textbf{}, spacing macros, degree markers (^\\circ, deg sign), thousands separators, leading zeros on pure integers, and trailing unit letters on the candidate when the target is a bare number. AMC-family targets additionally accept the raw multiple-choice letter. NaN when key_available is False or has_extractable_answer is False.", "inputs": "population.csv.gz `body`; answer_keys.parquet; (AMC) `statement`", "coverage": cov("answer_matches_key")},
            "answer_matches_key_strict": {"class": "EXEC", "procedure": "same normalization pipeline as answer_matches_key but STRING-NORMALIZED EXACT MATCH ONLY -- no numeric or symbolic escalation. NaN under the same conditions as answer_matches_key.", "inputs": "population.csv.gz `body`; answer_keys.parquet; (AMC) `statement`", "coverage": cov("answer_matches_key_strict")},
            "answer_norm_method": {"class": "DIAGNOSTIC", "procedure": "which tier decided answer_matches_key: string/numeric/symbolic/None.", "inputs": "derived", "coverage": cov("answer_norm_method")},
            "n_math_fragments": {"class": "DIAGNOSTIC", "procedure": "count of display/inline math fragments extracted from `body` ($$..$$, \\[..\\], align/equation/eqnarray envs, \\(..\\), $..$).", "inputs": "population.csv.gz `body`", "coverage": 1.0},
            "n_math_fragments_parsed": {"class": "DIAGNOSTIC", "procedure": "of those, how many parse with pylatexenc's LatexWalker.", "inputs": "population.csv.gz `body`", "coverage": 1.0},
            "latex_compiles_share": {"class": "EXEC", "procedure": "share of the body's own math fragments that parse as structurally well-formed LaTeX under pylatexenc's LatexWalker (a deterministic parser; output is a parse-rate, not a text statistic like length/lexicon counts). NaN when the body has zero math fragments (no coverage, not a failure).", "inputs": "population.csv.gz `body`", "coverage": cov("latex_compiles_share")},
            "unbalanced_braces_or_envs": {"class": "EXEC", "procedure": "brace-balance identity (excluding literal \\{ \\}) AND \\begin{env}/\\end{env} stack-matching over the raw body text; 1.0 = an imbalance/mismatch was found, 0.0 = clean. A pure structural identity check.", "inputs": "population.csv.gz `body`", "coverage": 1.0},
        },
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest["coverage_summary"], indent=2))
    print(f"\n[saved] {FEATURES_PATH}")
    print(f"[saved] {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
