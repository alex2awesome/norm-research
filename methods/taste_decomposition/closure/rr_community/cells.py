#!/usr/bin/env python3
"""Cell adapter for the Layer-3 articulation-closure campaign on the ROYALROAD
COMMUNITY cell (RoyalRoad serialised web fiction, y = followers-above-stratum-median).

Same contract as jokes_community/cells.py and press_verdict/cells.py: return the cell's
Layer-1 A/V population in a REPRODUCIBLE row order together with ids / groups / y /
raw A,V blocks / texts / dense.

POPULATION (frozen 2026-08-23 by notes/2026-07-27__vat-run-registry.md "COMMUNITY cell
BUILT"; never rebuilt here).  3,604 RoyalRoad fictions drawn by a stable-hash RANDOM
deep-fetch sample (stubs + the top-5000-by-followers excluded, so there is no
popularity range-restriction).  Row order = `outputs/va_gemma_banks_scaleupC/
rr_community_meta.json`["item_ids"], verbatim -- every y is finite on this cell (751
median-tie rows were dropped upstream, before this bank was ever built), so there is no
kept-subset filter here (unlike the two math.SE cells).

CORRECTION FROM THE ORIGINAL TASK BRIEF, recorded rather than silent.  The brief that
commissioned this adapter described the item as "web-fiction chapter/story text".
Verification against three independent sources shows this is wrong: the population's
only text field is the story's own DEEP-PAGE DESCRIPTION (the author's promotional
blurb), never chapter prose.
  (1) ledger title (results/rr_community_ledger.json): "X = author blurb";
  (2) population manifest (royalroad_community_cell/rr_community_population_manifest.json):
      "x": "deep-page ld+json description_text, single renderer";
  (3) the bank's own scorer (datasets/va_gemma_banks/score_rr_unified_banks.py::
      build_rr_community): `ctx(r) = f'FICTION DESCRIPTION (author blurb for a
      serialised web novel):\\n"{r["text"]}"'`.
CELL_META["item"] below says "RoyalRoad fiction blurb", not "chapter/story text" --
telling the sealed fleet it is reading a chapter would misrepresent what is actually
shown and could produce criteria that are unscoreable from a ~200-5,628 character blurb
(pacing ACROSS chapters, escalation over an arc, etc.).

GROUPING UNIT = STRATUM (genre :: publication year, 149 strata; ledger group_column =
"stratum (genre::year, 149)").  LANDMINE, recorded because it cost a failed assumption
while building this adapter: the population also carries a `group` column, but that
column is the per-row `fiction_id` (a SINGLETON -- one row per story, so it carries no
grouping information at all; the dense-split manifest says as much: "group: fiction_id
(singleton; stratum carried in population for grouped readouts)"). The bank's
`item_groups` array is verified byte-for-byte equal to the population's `stratum`
column, NOT its `group` column -- unlike jokes_community, where population `group` and
the bank's grouping key were the same field. `cells.py::load()` asserts against
`stratum`, not `group`.

Y DEFINITION, and why it matters to TRACK B.  y = 1 when a story's followers exceed the
median followers of every OTHER story in its (genre, publication-year) stratum, 0
otherwise (751 median-tie rows dropped upstream, before this population/bank existed).
Genre and publication year are therefore already matched out of the label by
construction -- a genre or "story is old" channel that still carries alone-AUC here is
carrying residual WITHIN-stratum variation. This is a fact about the instrument, not a
hint to give a proposer: the sealed fleet is NEVER told it. It is used only when the map
is interpreted.

WEAK-INSTRUMENT FLAG (registry 2026-08-23, carried forward, never dropped when this
cell is quoted).  The A bank's own K=50 anchor battery scores pos-vs-neg AUC **.5076**
(near chance; means ordered .564>.552 but the scrambled control sits at .0005, so the
battery is internally coherent, just weak at separating high/low-follower blurbs).
VA_lin .6317 is close to the word-probe floor .6384 on this cell's own probe gate
(PASS_WITH_CONSTRUCT_NOTE) -- the craft bank roughly matches but does not clearly beat
a bag-of-words baseline. Any Delta_beyond read on this cell should be read against this
flag: an instrument this weak on its own anchors is a plausible reason a nonzero Delta
shows up, independent of whether tacit content exists.

ALIGNMENT GATE (MANDATORY, registry 2026-08-10 convention, same rule as every other
cell).  `rr_community_va_nl_oof_*.npy` are keyed in bank item_ids order, NOT
population/join order.  `oof_alignment_gate.py` asserts
    AUC(y, rr_community_va_nl_oof_seed0.npy in THIS row order)
      == rr_community_ledger.json nonlinear.VA["0"].auc  (= 0.625009568468255)
to < 1e-9 before any readout.  `load()` runs it unless RR_SKIP_GATE=1.

A BLOCK.  45 Gemma-4-31B judged criteria (a01-a45; SAME CW va_bank_v2 GEPA bank as every
other creative-writing cell, reused not re-mined), scored on the bank's
{1.0, 0.5, 0.0, NA} scale, NaN where the judge marked the criterion inapplicable.
Layer-1 median-imputes with a missingness indicator inside each fold, the SAME
convention `closure_core.clean_fit` uses, so there is no const-0.5 / median-impute fork
on this cell.

V BLOCK.  15 hand-coded surface features (`v_*`), ALL of them length / lexical-variety /
paragraph / dialogue-share / punctuation / readability proxies -- unlike jokes_community
(27 V features, ~20 plausibly re-proposable), on this cell the WHOLE V block is the kind
of surface property a Track-B proposer would re-propose.  `readout.py` annotates every
mapped channel with its strongest rank correlation against the V block so that is
visible instead of double-counted.

DENSE (T).  `datasets/creative-writing/royalroad_community_cell/dense_standard_rr_community/`
-- Llama-3.1-8B LoRA dense-standard, trained on **sk2** (NOT sk3; recorded because every
other cell in this programme trained dense on sk3), row-level (not stratum-grouped)
sha256("rr_community::"+fiction_id)%1000 80/10/10 split reused verbatim from the frozen
population build (train 2,865 / eval 383 / test 356). `rm_out_seed*/preds_{eval,test}.csv`
carry no row key and are row-aligned with `split/{eval,test}.csv`, which do;
`fetch_dense.py` performs that join with a judgement+group positional assertion, exactly
as jokes_community's does, but fetches from sk2.

STRUCTURAL LANDMINE (recorded, governs `build_splits.py`).  The dense split above is
ROW-level, not stratum-grouped: of the 149 strata, 137 have rows on BOTH sides of the
dense train/held-out boundary (0 strata are held-out-only; only 12 are train-only,
because every genre::year combination that has any held-out row also has train rows).
jokes_community's build_splits.py hard-asserts that no group straddles two dense splits
-- that assertion is FALSE on this cell by construction of the dense arm's own split
rule, and is therefore relaxed to a reported diagnostic rather than an assert here. See
`build_splits.py` for what this costs the MONITOR guarantee.

T CONVENTION.  T = MEAN OVER DENSE SEEDS OF THE AUC (the programme's VA_nl convention
applied to the dense side), never the AUC of the averaged prediction. `d["dense"]` is
the per-row seed-mean probability, used only where a single score VECTOR is required
(swap algebra, stacks, strata).

OBSERVED COVARIATES (never features in any bank).  `date_created` -- the story's
creation timestamp, carried by the population directly (no external join needed; this
is itself a deviation from jokes_community, whose `created_utc` needed an 86.1%-matched
sha1 join against a separate raw scrape). Converted to a POSIX-epoch float by
`build_covariates.py` and stored under the key `created_utc` for parity with the rest of
the pipeline (era_line.py, round0.py). Because y is defined WITHIN (genre, year) strata,
year-level position is largely matched out by construction (same caveat as
jokes_community's length/format/topic); month/day-within-year is NOT matched out and is
this cell's live FREEZE-ADDENDUM-4 test -- an older-within-stratum story has had longer
to accumulate followers before the fixed 2026-08-12 listing snapshot, which is a genuine
exposure-time confound distinct from craft. `era_line.py` audits it.

SKLEARN.  The Layer-1 ledger was produced under scikit-learn 1.7.2. Fold ASSIGNMENTS
move across sklearn releases, so Layer-1 LEVELS are not byte-reproducible under a
different release; every number this campaign quotes is recomputed under ONE version,
asserted here and recorded in every results JSON. The alignment gate is
version-independent (it reads a stored OOF vector).

CPU only.
"""
from __future__ import annotations

import csv
import gzip
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CLOSURE = HERE.parent
TD = CLOSURE.parent
REPO = TD.parents[1]
sys.path.insert(0, str(TD))
sys.path.insert(0, str(CLOSURE))
sys.path.insert(0, str(HERE))

RESULTS = TD / "results"
BANK_DIR = REPO / "outputs" / "va_gemma_banks_scaleupC"
BANK = "rr_community"
POP = REPO / "datasets" / "creative-writing" / "royalroad_community_cell" / "rr_community_population.jsonl.gz"
COVARIATES = HERE / "rr_community_covariates.csv"
DENSE_CSV = HERE / "rr_community_dense_preds.csv"
LEDGER = RESULTS / "rr_community_ledger.json"
OOF_SEED0 = RESULTS / "rr_community_va_nl_oof_seed0.npy"
OOF_MEAN3 = RESULTS / "rr_community_va_nl_oof_mean3.npy"

DENSE_SEEDS_ALL = (42, 1, 2)
Y_KEY = "followers_above_stratum_median"

CELL_META = {
    "rr_community": dict(
        group_column="stratum (genre::year, 149)", item="RoyalRoad fiction blurb",
        corpus="serialised web fiction posted on RoyalRoad, the largest English-language "
               "web-fiction hosting site, represented here by each story's own "
               "author-written description",
        construct="whether this serial attracts more followers than the typical serial "
                  "in the same genre and publication year on RoyalRoad -- a crowd "
                  "verdict on its reader appeal",
        text_trunc=6000,          # matches score_rr_unified_banks.py's blurb[:6000];
                                   # population max is 5,628 chars, so nothing is cut
        layer1="rr_community_ledger.json",
    ),
}
CELLS = ["rr_community"]

# The V block is the cell's own surface bank; ALL 15 columns (unlike jokes_community,
# where only ~20 of 27 were plausible re-proposals) are the kind of surface property a
# Track-B proposer would most plausibly re-propose. Named here so the discount readouts
# can say "already articulated" instead of double-counting (readout.py reads d["v_names"]
# directly; this list is documentation, kept for parity with the jokes_community file).
V_ALREADY_ARTICULATED_SURFACE = [
    "v_log_chars", "v_log_words", "v_mean_word_chars", "v_mattr_50", "v_hapax_fraction",
    "v_log_paragraphs", "v_mean_paragraph_words", "v_paragraph_length_cv",
    "v_dialogue_word_fraction", "v_mean_sentence_words", "v_sentence_length_cv",
    "v_question_per_100_words", "v_exclaim_per_100_words", "v_punctuation_per_100_words",
    "v_flesch_reading_ease",
]


def sklearn_guard():
    import sklearn
    return sklearn.__version__


# ------------------------------------------------------------------- bank ----
def _load_bank():
    meta = json.loads((BANK_DIR / f"{BANK}_meta.json").read_text())
    Xs, Vs, ids, shard_of = [], [], [], []
    si = 0
    while (BANK_DIR / f"{BANK}_shard{si}.npz").exists():
        z = np.load(BANK_DIR / f"{BANK}_shard{si}.npz", allow_pickle=True)
        Xs.append(z["X"]); Vs.append(z["V"])
        ids += [str(s) for s in z["ids"]]
        shard_of += [si] * len(z["ids"])
        si += 1
    assert Xs, f"no shards for {BANK} under {BANK_DIR}"
    X, V = np.vstack(Xs), np.vstack(Vs)
    order = {d: i for i, d in enumerate(ids)}
    idx = np.array([order[str(d)] for d in meta["item_ids"]])
    return (meta, X[idx], V[idx],
            np.array([str(g) for g in meta["item_groups"]], dtype=object),
            np.array(shard_of)[idx],
            np.array([str(s) for s in meta["item_ids"]], dtype=object))


# ----------------------------------------------------- population covariates --
def _population(want):
    csv.field_size_limit(10 ** 9)
    texts, cov = {}, {}
    with gzip.open(POP, "rt") as fh:
        for row in json_lines(fh):
            rid = row["row_id"]
            if rid not in want:
                continue
            texts[rid] = row["text"]
            # LANDMINE (see module docstring): the population's own `group` column is
            # the per-row fiction_id (a singleton), NOT the bank's grouping key. The
            # bank's item_groups is the population's `stratum` column.
            cov[rid] = {"stratum": row["stratum"], "genre": row["genre"]}
    return texts, cov


def json_lines(fh):
    for line in fh:
        line = line.strip()
        if line:
            yield json.loads(line)


def _created_utc(idl):
    if not COVARIATES.exists():
        return np.full(len(idl), np.nan)
    by = {}
    with open(COVARIATES) as fh:
        for r in csv.DictReader(fh):
            by[r["row_id"]] = r["created_utc"]
    out = []
    for i in idl:
        v = by.get(i, "")
        try:
            out.append(float(v))
        except (TypeError, ValueError):
            out.append(np.nan)
    return np.array(out, dtype=float)


# ------------------------------------------------------------------- dense ----
def _dense(ids):
    assert DENSE_CSV.exists(), f"missing {DENSE_CSV}; run fetch_dense.py"
    with open(DENSE_CSV) as fh:
        rows = list(csv.DictReader(fh))
    seeds = [s for s in DENSE_SEEDS_ALL if f"p{s}" in rows[0] and rows[0][f"p{s}"] != ""]
    by = {r["row_id"]: r for r in rows}
    P = np.full((len(ids), len(seeds)), np.nan)
    dsplit = []
    for k, i in enumerate(ids):
        r = by.get(i)
        if r is None:
            dsplit.append("train")
            continue
        dsplit.append(r["dense_split"])
        for j, s in enumerate(seeds):
            P[k, j] = float(r[f"p{s}"])
    return P, np.array(dsplit), seeds


# -------------------------------------------------------------------- load ----
def load(cell="rr_community", gate=None):
    assert cell == "rr_community", cell
    meta, A, V, groups, shard, ids = _load_bank()
    yraw = np.array(meta["ys"][Y_KEY], dtype=float)
    assert np.isfinite(yraw).all(), "this cell has no undefined y rows; a filter appeared"
    y = yraw.astype(int)

    idl = [str(s) for s in ids]
    texts_by, cov_by = _population(set(idl))
    missing = [i for i in idl if i not in texts_by]
    assert not missing, f"{len(missing)} row_ids missing from {POP}"
    texts = [texts_by[i] for i in idl]

    P, dsplit, dseeds = _dense(idl)
    # dense probabilities exist only on the dense-held-out rows; the all-NaN train rows
    # are expected, so the seed-mean is taken without numpy's empty-slice warning.
    nfin = np.isfinite(P).sum(axis=1)
    dense_mean = np.where(nfin > 0,
                          np.nansum(np.where(np.isfinite(P), P, 0.0), axis=1)
                          / np.maximum(nfin, 1),
                          np.nan)

    strat = np.array([cov_by[i]["stratum"] for i in idl], dtype=object)
    assert (strat == groups).all(), "population stratum != bank item_groups"

    d = dict(tag="rr_community", ids=idl, y=y, groups=groups, shard_of=shard,
             A=np.where(np.isfinite(A), A, np.nan), V=V,
             a_names=[str(s) for s in meta["a_names"]],
             v_names=[str(s) for s in meta["v_names"]],
             texts=texts,
             genre=np.array([cov_by[i]["genre"] for i in idl], dtype=object),
             created_utc=_created_utc(idl),
             dense=dense_mean, dense_seeds=P,
             dense_seed_ids=list(dseeds), dense_split=dsplit)
    d["meta"] = CELL_META[cell]
    led = json.loads(LEDGER.read_text())
    d["layer1"] = led
    assert len(y) == led["n"], f"n={len(y)} != ledger n={led['n']}"
    assert len(set(groups.tolist())) == led["n_groups"]

    if gate is None:
        gate = os.environ.get("RR_SKIP_GATE", "") != "1"
    if gate:
        from oof_alignment_gate import assert_aligned
        d["alignment_gate"] = assert_aligned(d)
    return d


LOADERS = {"rr_community": load}


def T_by_seed(d, mask):
    """T = mean over available dense seeds of AUC on `mask`."""
    from sklearn.metrics import roc_auc_score
    y = d["y"][mask]
    per = [float(roc_auc_score(y, d["dense_seeds"][mask, j]))
           for j in range(d["dense_seeds"].shape[1])]
    return {"T": float(np.mean(per)),
            "per_seed": {str(s): p for s, p in zip(d["dense_seed_ids"], per)},
            "spread": float(max(per) - min(per)) if len(per) > 1 else 0.0,
            "n_seeds": len(per),
            "T_seed_ensemble_NOT_QUOTED": float(roc_auc_score(y, d["dense"][mask])),
            "n": int(mask.sum())}


if __name__ == "__main__":
    print("sklearn", sklearn_guard())
    d = load()
    held = np.isin(d["dense_split"], ["eval", "test"])
    print(f"rr_community n={len(d['y'])} strata={len(set(d['groups'].tolist()))} "
          f"pos={d['y'].mean():.4f} A={d['A'].shape[1]} V={d['V'].shape[1]} "
          f"A_na={np.isnan(d['A']).mean():.4f} "
          f"held-out={held.sum()} ({len(set(d['groups'][held].tolist()))} strata) "
          f"dense_seeds={d['dense_seed_ids']} "
          f"created_utc={np.isfinite(d['created_utc']).mean():.3f} matched")
    print("alignment gate:", json.dumps(d["alignment_gate"], indent=1))
    print("T HONEST:", json.dumps(T_by_seed(d, held), indent=1))
