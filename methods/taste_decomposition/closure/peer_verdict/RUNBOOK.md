# peer_verdict Layer-3 closure campaign — runbook

Cell: **ICLR accept/reject VERDICT**, y = the venue's own decision (accepted vs
rejected), one abstract per row. group_column = `ntitle` (normalised paper title,
identical to `datasets/peer-review/vat_3y/aggregate_3y.py`'s grouping unit).
n = 6,030 rows / 5,999 groups / pos-rate .498 (5 duplicate ntitle keys, all joins
positional -- see `cells.py` and `build_splits.py`).

This is a NEW sealed metric-mining campaign, built 2026-09-22. Round 0 ONLY has been
run (adapter + splits + gate + round-0 readout); no proposer prompts have been built and
no LLM/proposer has been called. See `ROUND0_REPORT.md` for the full readout, every
wired file path, and every deviation from the template this campaign was copied from
(`../peer_revealed/`, plus round-0 infrastructure from `../mathse_vote/` and
`../jokes_community/`, since `peer_revealed/` itself predates the round-0 script set).

Construct: `whether the paper will be accepted at the conference it was submitted to`
(derived mechanically from `methods/taste_decomposition/fusion/t0_templates.json` ->
`cells.peer_verdict.question`; see `cells.py`'s `VERDICT_CONSTRUCT` for the exact
provenance note).

## Conventions

* sk3 home must be pinned: `export HOME=/lfs/skampere3/0/alexspan` in every remote shell.
* GPU ledger `/lfs/skampere3/0/alexspan/norm-research/gpu_ledger.txt` — CLAIM before
  launching, RELEASE after. Never touch a co-tenant's process; kill only your own PIDs.
* All GPU scoring is **offline batch vLLM**, never an HTTP server.
* `latex/`, the strict list, the registry and the frozen notes are untouched by this
  campaign, as are every OTHER cell's files (`../peer_revealed/`, `../peer_curation_ext/`,
  the loose top-level `closure/peer_verdict_*` files from the earlier, superseded
  campaign, and `results/peer_verdict_layer1.json` / `results/peer_verdict_va_nl_oof_seed0.npy`).
* GLM (z.ai) is DEAD. This campaign's fleet is Claude x3 sealed subagents + Codex x3
  (gpt-5.6-luna via `codex exec`), P=6 across 2 families — no GLM slot exists here.

## The alignment gate (mandatory, runs inside every `cells.load("peer_verdict")`)

`AUC(y, peer_verdict_va_nl_oof_seed0.npy in assembled row order)` must equal
`peer_verdict_layer1.json`'s `nonlinear.VA.auc` = **.6876125399665395** to < 1e-9. Row
order is `datasets/peer-review/vat_3y/verdict.jsonl` FILE ORDER filtered to rows whose
`ntitle` is bank-covered (`union_scores.npz`) and whose `judgement` is a valid 0/1 --
NOT the bank's own `item_ids` order (that is the scaleupC-bank convention, e.g.
mathse_vote; this cell's bank is the "peer" family's `union_scores.npz`, keyed by
`ntitle` dict, not an ordered array). Set `PEER_VERDICT_SKIP_GATE=1` only for a
deliberate diagnostic, never for a readout. **Verified 2026-09-22: PASSES, abs diff
0.0** (see `oof_alignment_gate.json`).

## The dense model has ONE seed, not three

Unlike jokes_community / mathse_vote, the ICLR-verdict Llama-3.1-8B LoRA dense model
(`datasets/peer-review/vat_3y/dense_llama/verdict/rm_out/best_model`) has exactly ONE
trained checkpoint on disk — checked locally AND on sk3 (2026-09-22, read-only): no
`rm_out_seed{1,2}` rerun exists anywhere, and even the one checkpoint has no
`preds_{eval,test}.csv` sitting next to it (only aggregate `validation_metrics.csv` /
`training_history.json`). Per-row probabilities exist only because an EARLIER
(now-superseded) campaign already ran `../rescore_dense_same_rows.py` (GPU inference,
already committed) over this exact population and left the result at the loose,
top-of-closure/ file `peer_verdict_dense_preds.csv`. `fetch_dense.py` COPIES that
already-computed `dense_prob` column into this campaign's own file (positional join,
re-asserted); it runs no new GPU inference. `T_by_seed` therefore reports `n_seeds=1`,
`dense_seed_ids=["best_model"]`, `spread=0.0` for every population — recorded as a
provisioning fact about this cell, not smoothed over or invented around.

## Round 0

```bash
cd methods/taste_decomposition/closure/peer_verdict

python3 build_covariates.py           # year/venue are NATIVE fields on verdict.jsonl
                                      # (no fuzzy join needed); 100% coverage confirmed
python3 fetch_dense.py                # copies the pre-existing GPU-scored dense_prob
                                      # column (see above); probes sk3 for a 3-seed
                                      # layout first and asserts it is still absent
python3 oof_alignment_gate.py         # -> oof_alignment_gate.json  (must PASS)
python3 build_splits.py               # FIT+MINE / MONITOR by salted ntitle hash
OMP_NUM_THREADS=6 python3 round0.py   # bank state + closure r0 + swap + jackknife +
                                      # epsilon-resolvability power check
```

No round-0 STOP gate applies to the DENSE side of this cell the way mathse_vote's `.02`
gate does (there is no pending multi-seed dense rerun to gate on: one seed is all this
cell will ever have). What DOES gate round 1 is the **epsilon-resolvability power
check** below.

**epsilon-resolvability power check (2026-09-22 result): FAILS.** The paired
closure-fitting-seed SD of VA_nl on MONITOR (`closure_core.SEEDS = (0,1,2)`, the
grouped-OOF GBM refit seeds — NOT the dense model's seed) is **.0120**, against
epsilon=.005. This means a round's stopping-rule gain smaller than roughly .012 cannot
be told apart from bank-refitting noise alone, well before any proposer noise is even
considered — the ε=.005 threshold this programme's other campaigns use for the
round-over-round stopping rule is UNDER-POWERED at this cell's current bank-feature
count (101 kept features on FIT+MINE). This does not structurally block dispatching
round 1 — nothing about the adapter, splits, or gate is broken — but whoever dispatches
it should read every early round's apparent gain against this floor rather than the
raw ε=.005, or consider re-running `round0.py`'s bank fit with more closure-fitting
seeds averaged before trusting a small gain. See `ROUND0_REPORT.md` for the full number
and interpretation.

## Rounds 1..5 (NOT run; written and left ready for whoever dispatches round 1)

```bash
OMP_NUM_THREADS=6 python3 stage1_slice.py --cell peer_verdict --round R
python3 harness_maps.py build --cell peer_verdict --round R
python3 run_fleet.py codex --tags peer_verdict_rR --tracks A,B    # nohup, NOT setsid
#   Claude legs are 3 sealed subagents reading only their own prompt file (DISPATCH.md)
#   GLM is DEAD for this campaign -- no glm leg is dispatched
python3 harness_maps.py collect --cell peer_verdict --round R
python3 species.py --cell peer_verdict --round R            # tau-only species + Good-Turing
python3 species_merge.py build --cell peer_verdict --round R --tracks A,B
#   -> two sealed blind judges write bmerge verdict files
python3 species_merge.py apply --cell peer_verdict --round R --tracks A,B \
        --verdicts <judgeA>.json,<judgeB>.json               # STRICT two-judge merge
python3 audit.py build --cell peer_verdict --round R         # blind routing + 2 planted pairs
#   -> fresh blind Sonnet-class auditor writes <tag>_audit_verdicts.json
python3 audit.py finalize --cell peer_verdict --round R
python3 arbiter.py build --tags peer_verdict_rR --out peer_verdict_rR  # if disputes
python3 arbiter.py apply --raw <tag>_arbiter_raw.json --default-round R
python3 audit.py finalize --cell peer_verdict --round R
bash launch_score.sh R                                       # sk3, offline batch Gemma
#   (or bash launch_score_sk2.sh R on sk2 GPU 2, if sk3 has no room)
OMP_NUM_THREADS=6 python3 readout.py --cell peer_verdict --round R
```

**Stopping rule.** 2 consecutive rounds with MONITOR VA_nl gain < ε = .005 (signed), or
the cap of 5 rounds — read against the epsilon-resolvability power-check caveat above.
A sub-ε round counts toward stopping only if it was a PROPOSING round; a
decomposition-only round never does.

**Two-tier rule.** Only the sealed fleet (TIER S) feeds Good-Turing / missing mass. Any
taxonomy-directed sweep is TIER D, is excluded from every estimator quantity, and any
table quoting mass names the tier it counted.

**species.py overwrite guard.** Once a round is merged, audited or scored, `species.py`
refuses to rebuild it. Never pass `--force` on a live round.

## Cell-specific deviations from the peer_revealed / mathse_vote / jokes_community pipelines, all recorded

| file | deviation |
|---|---|
| `cells.py` | new `_load_peer_verdict()` loader (CELL_META entry `peer_verdict` added alongside the six existing entries, none of which are touched); alignment gate + `dense_seeds`/`T_by_seed` wired ONLY for `peer_verdict` inside `load()`; `year`/`venue` carried as observed covariates, never banked |
| `build_covariates.py` | new; `year`/`venue` are NATIVE verdict.jsonl fields (IDENTITY join, not a fuzzy sha1 recovery like jokes_community's) |
| `fetch_dense.py` | probes sk3 for the standard 3-seed `rm_out_seed{42,1,2}` layout FIRST (absent, asserted); falls back to copying the pre-existing GPU-scored single-checkpoint rescore (`../peer_verdict_dense_preds.csv`), positional join re-asserted, no new GPU work |
| `build_splits.py` | closure cut SALTED (`"peer-verdict-closure\|"`); duplicate-ntitle note carried through (5 duplicate keys, all joins positional) |
| `round0.py` | no within-group (TIER 2) readout: `ntitle` is ~one-to-one with rows for this cell, unlike jokes_community's topics or mathse_vote's questions; NEW epsilon-resolvability power check (paired closure-fitting-seed SD of VA_nl on MONITOR vs ε=.005) |
| `harness_maps.py` | GLM slots REMOVED (dead z.ai), PROPOSERS = Claude x3 + Codex x3; Track-B MODE 3 rewritten as venue/year submission-cycle position-in-container; MODE 4 (corpus priors: ML subfield, author/lab standing, subfield writing convention, resubmission signs) ADDED — peer_revealed's own copy of this file only had 3 modes |
| `audit.py` | four planted probe pairs REWRITTEN for the accept/reject construct (distinct wording from peer_revealed's/peer_curation's set); one leftover humor-corpus phrase ("comic idea") in the shared AUDIT_PROMPT template fixed to abstract-appropriate wording |
| `score_gemma_maps.py` | PERSONA entry added for `peer_verdict`; `GEMMA4` constant now reads `GEMMA4_PATH` env var (falls back to the sk3 default) so `launch_score_sk2.sh` can point it at sk2's own shared_hf_cache copy |
| `run_fleet.py` | `glm` leg's default id list is now empty (was `["glm_a","glm_b"]`) so it cannot silently no-op-dispatch to a dead endpoint; `codex` leg's default id list extended to 3 ids to match the 3 codex PROPOSERS slots |
| `launch_score_sk2.sh` | NEW; sk2 variant of `launch_score.sh` (not run) |

## Fleet

P = 6 across 2 families (Claude x3 sealed subagents, gpt-5.6-luna x3 via the Codex
companion). GLM is DEAD (z.ai) for this campaign and is not part of the fleet.

## Scale note

The population is 6,030 rows; one round's corpus-wide Gemma pass is 6,030 x 25 + a
150-text anchor battery ~= 155k prompts — comfortably under an hour on one B200/H200
with prefix caching, well inside the `--max-model-len 4096` budget for abstracts.
