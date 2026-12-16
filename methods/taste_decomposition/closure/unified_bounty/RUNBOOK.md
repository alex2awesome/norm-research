# unified_bounty round-completion runbook

Cells: **mathse_bounty**, **so_bounty** (CURATED: manual bounty award), **so_accepted**
(VERDICT: asker accepted) -- the three `harness_unified.py` cells. Pipeline shape ported
from `../jokes_community/` (see that dir's own RUNBOOK.md/DISPATCH.md for the frozen
protocol this campaign inherits); this file only documents what is DIFFERENT for the
unified-X cell family and how to drive ROUND 1 to completion.

Round 1's sealed proposal collection (slice/build/collect) already ran (sk3 + laptop) and
is FROZEN here as `<cell>_r1_slice.json`, `<cell>_r1_proposals.json`,
`<cell>_fleet_manifest_r1.json`, `fleet_codex.log`, `fleet_glm.log` -- **never overwrite
these**. Everything below is the REST of round 1: species -> merge -> audit -> score ->
readout.

## Conventions carried over from jokes_community, unchanged

* CPU only for every step in this file except `unified_score_gemma_maps.py` (GPU,
  offline batch vLLM, never an HTTP server).
* Species clustering: bge-large-en-v1.5, CPU, tau = 0.79 single linkage, via
  `../robust_mm/embed_lib.py` (imported, NOT copied -- its on-disk cache
  `../robust_mm/emb_cache.npz` is a SHARED, gitignored, append-only cache every closure
  campaign writes into; running `unified_species.py` / `unified_species_merge.py` adds
  this round's proposal-text embeddings to it, exactly as every other campaign does).
* Two-tier rule: only TIER S (sealed fleet) proposals feed Good-Turing / Chao1. This
  round has no TIER-D directed sweep, so `n_directed_excluded` is 0 everywhere.
* STRICT blind pairwise merge on BOTH tracks (A and B), matching jokes_community's
  deviation from the older mathse_vote reference (this campaign reports missing mass on
  both sides too).
* `unified_species.py`'s overwrite guard is IDENTICAL to jokes_community/species.py's: it
  refuses to rebuild a `<cell>_r<round>_species.json` that already carries a `b_merge`
  block or already has scores/routing. Never pass `--force` on a live round.

## What is genuinely new for this cell family (not in jokes_community)

* **`unified_cells.py`** replaces `cells.py`. These three cells ship ONE self-consistent
  `results/<cell>_va_oof.npz` (ids/y/groups/V_nl/A_nl/VA_nl together), so there is no
  bank-item_ids join to get wrong the way jokes_community's `*_va_nl_oof_*.npy` has. The
  alignment gate is adapted accordingly (see that file's docstring) and PASSES exactly
  (diff 0.0) for all three cells against `ledger.ladder.VA.nl_mean3`.
* **Availability, checked 2026-09-22, never invented**: so_bounty and mathse_bounty's A/V
  banks and all three population.csv.gz files are LOCAL; so_accepted's bank (it reuses the
  shared so_votes bank verbatim) and ALL THREE cells' dense preds
  (`dense_standard_*/rm_out_seed*/preds_{eval,test}.csv`) are sk3-only. `unified_cells.load()`
  reports `bank_available` / `dense_available` flags and the sk3 path rather than
  fabricating data. `unified_readout.py` refuses to run (loud `SystemExit`, not a silent
  NaN) when `dense_available` is False.
* **Proposal schema adapter** (`unified_species._normalize`): `harness_unified.py`'s
  `collect()` writes `description`/`parent`/`mixed`(str) instead of jokes'
  `instruction`/`upstream_parent`/`mixed`(bool), and has no `pid`. `_normalize()` maps
  these deterministically; the on-disk `<cell>_r1_proposals.json` files are NEVER
  rewritten. `unified_species_merge.py` imports the same `_normalize()` so the two files
  can't drift.
* **Genre-matched planted probes/anchors** replace the jokes-corpus ones:
  `unified_audit.py`'s four probe pairs (two genres: Stack Overflow answers for
  so_bounty/so_accepted, Math.SE answers for mathse_bounty) and
  `unified_species_merge.py`'s two merge-judge calibration anchors (same two genres).
* **Population split convention**: `unified_readout.py` uses `d["dense_split"] ==
  "eval"/"test"` in place of jokes' salted FIT+MINE/MONITOR split file, per
  `harness_unified.py`'s own docstring ("EVAL-split rows only; test split reserved for the
  gain readout"). See that file's docstring for the exact FIT+MINE<->EVAL,
  MONITOR<->TEST mapping.
* **No era_line.py / within_topic_auc**: this cell family groups on question_id, already
  the outer CV unit; there is no jokes-style secondary topic grouping, so
  `unified_readout.py` omits every `*_within_topic` key rather than fabricate one.

## Round 1, remaining steps

```bash
cd methods/taste_decomposition/closure/unified_bounty

# already done, frozen -- do not re-run:
#   harness_unified.py slice/build/collect  (r1_slice.json / r1_proposals.json / fleet_manifest_r1.json)

python3 unified_species.py --cell mathse_bounty --round 1   # DONE, see ROUND1_STATUS.md
python3 unified_species.py --cell so_bounty     --round 1   # DONE
python3 unified_species.py --cell so_accepted   --round 1   # DONE

python3 unified_species_merge.py build --cell mathse_bounty --round 1 --tracks A,B   # DONE
python3 unified_species_merge.py build --cell so_bounty     --round 1 --tracks A,B   # DONE
python3 unified_species_merge.py build --cell so_accepted   --round 1 --tracks A,B   # DONE
#   -> <cell>_r1_bmerge_packet.json ; dispatch to TWO sealed blind judges (DISPATCH.md)
python3 unified_species_merge.py apply --cell <cell> --round 1 --tracks A,B \
        --verdicts <judgeA>.json,<judgeB>.json          # SEALED, not run this pass

python3 unified_audit.py build --cell mathse_bounty --round 1   # DONE (on PREMERGE species;
python3 unified_audit.py build --cell so_bounty     --round 1   #  see unified_audit.py's
python3 unified_audit.py build --cell so_accepted   --round 1   #  docstring on timing)
#   -> <cell>_r1_audit_prompt.txt ; dispatch to a FRESH blind Sonnet-class auditor
python3 unified_audit.py finalize --cell <cell> --round 1        # SEALED, not run this pass
python3 unified_arbiter.py build --tags <cell>_r1 --out <cell>_r1   # only if disputes
python3 unified_arbiter.py apply --raw <tag>_arbiter_raw.json --default-round 1
python3 unified_audit.py finalize --cell <cell> --round 1        # re-run after arbiter

bash launch_score_sk2.sh                                # SEALED/GPU, not run this pass
OMP_NUM_THREADS=6 python3 unified_readout.py --cell <cell> --round 1   # needs the above
```

## LANDMINE, carried over verbatim from jokes_community/DISPATCH.md

Wait on PARSEABILITY, not existence, for every sealed-agent output file:

```bash
until [ -f "$F" ] && python3 -c "import json;json.load(open('$F'))" 2>/dev/null; do sleep 15; done
```

## Fleet, round 1 (realized; see ROUND1_STATUS.md for the full per-cell breakdown)

Planned P = 10 across 3 families (codex gpt-5.6-luna x4, GLM-5.2 x4, Claude x2 sealed CLI
sessions). REALIZED P = 6 across 2 families for all three cells: GLM was rate-limited at
launch (`fleet_glm.log`: `1302/429` on every attempt, `GLM_RATE_LIMIT_STOP`, 0/8 slots on
every cell) and never retried; codex_luna (4 slots) and the two claude legs completed in
full. Recorded per the two-tier / degradation discipline; not re-launched by this porting
pass (would call an LLM, out of scope here).
