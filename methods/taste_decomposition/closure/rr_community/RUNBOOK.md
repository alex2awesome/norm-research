# rr_community Layer-3 closure campaign — runbook

Cell: **RoyalRoad serialised web fiction**, y = followers-above-within-(genre,
publication-year)-stratum-median (751 median-tie rows dropped upstream; item text is the
story's own author-written blurb, not chapter prose -- see cells.py for the correction
this required from the original task brief).
3,604 stories / 149 genre::year strata / pos-rate .524.
Pipeline shape inherited from `../jokes_community/` (the modern single-cell scaffold).

STATUS (2026-09-22): **ROUND 0 ONLY.** This adapter build ran the adapter, the splits,
the gate and the round-0 readout. No proposer prompt was ever rendered or sent to a
model, no LLM was called, and nothing ran on a GPU. See `ROUND0_REPORT.md` for the full
readout, every wired path, every deviation from the jokes_community template, and
whether round 1 may be dispatched.

## Conventions

* This cell's A bank and dense arm both live on **sk2** (skampere2), NOT sk3 -- a
  deviation from jokes_community, recorded throughout (`cells.py`, `fetch_dense.py`,
  `gpu_lane_runner.sh`, `launch_score_sk2.sh`). `export HOME=/lfs/skampere2/0/alexspan`
  in every remote shell for this cell.
* GPU ledger `/lfs/skampere2/0/alexspan/norm-research/gpu_ledger.txt` -- CLAIM before
  launching, RELEASE after. Never touch a co-tenant's process; kill only your own PIDs.
  This is a NEW campaign with **no registered lane** yet (unlike jokes_community's LANE
  A = GPU 5) -- `gpu_lane_runner.sh` requires the GPU index as an explicit argument and
  refuses to default it silently for the sk3 fallback path.
* All GPU scoring is **offline batch vLLM**, never an HTTP server.
* `latex/`, the strict list, the registry and the frozen notes are untouched by this
  campaign; no existing campaign directory or result file was modified while building
  this adapter.

## The alignment gate (mandatory, runs inside every `cells.load()`)

`AUC(y, rr_community_va_nl_oof_seed0.npy in assembled row order)` must equal the
ledger's `nonlinear.VA["0"].auc` = **0.625009568468255** to < 1e-9. Row order is the bank
`item_ids` order, unfiltered (all 3,604 y are finite). Set `RR_SKIP_GATE=1` only for a
deliberate diagnostic, never for a readout. **Result: PASS, abs diff 0.0** (see
ROUND0_REPORT.md).

## Two T conventions — never mixed in one figure

| convention | source | where |
|---|---|---|
| mean over dense seeds of the AUC (**campaign T**) | round0.py, `cells.T_by_seed` | this campaign's quoted T |
| AUC of the seed-mean prediction (seed **ensemble**) | `results/rr_community_fused_stack.json` (`dense_T_same_rows` = .7117 at n=739) | the fused-stack reference, era_line.py, readout.py |

## Round 0

```bash
cd methods/taste_decomposition/closure/rr_community

python3 build_covariates.py           # date_created is a NATIVE population column on
                                       # every row (100% coverage) -- no external join,
                                       # unlike jokes_community's 86.1%-matched sha1 join
python3 fetch_dense.py                # per-seed dense probs off sk2 (NOT sk3), positional
                                       # join asserted on judgement AND group
python3 oof_alignment_gate.py         # -> oof_alignment_gate.json  (must PASS)
python3 build_splits.py               # FIT+MINE / MONITOR by salted stratum hash
OMP_NUM_THREADS=6 python3 round0.py   # tiers + closure r0 + swap + stratum jackknife
OMP_NUM_THREADS=6 python3 era_line.py # FREEZE ADDENDUM 4 publication-history audit
```

No round-0 STOP gate applies to this cell (the mathse_vote runbook's `.02` gate was that
cell's dispatch condition). See ROUND0_REPORT.md for the round-0 residual and whether
round 1 may be dispatched.

## Rounds 1..5 (NOT RUN by this adapter build; written so round 1 can be dispatched later)

```bash
OMP_NUM_THREADS=6 python3 stage1_slice.py --cell rr_community --round R
python3 harness_maps.py build --cell rr_community --round R
python3 run_fleet.py codex --tags rr_community_rR --tracks A,B    # nohup, NOT setsid
#   Claude legs are 3 sealed subagents reading only their own prompt file (DISPATCH.md);
#   GLM legs are DROPPED on this campaign (see harness_maps.py PROPOSERS note) -- do NOT
#   run `run_fleet.py glm` for this cell
python3 harness_maps.py collect --cell rr_community --round R
python3 species.py --cell rr_community --round R        # tau-only species + Good-Turing
python3 species_merge.py build --cell rr_community --round R --tracks A,B
#   -> two sealed blind judges write bmerge verdict files
python3 species_merge.py apply --cell rr_community --round R --tracks A,B --inplace \
        --verdicts <judgeA>.json,<judgeB>.json               # STRICT two-judge merge
#   --inplace is REQUIRED on a live round: since 2026-08-11 the default writes a separate
#   <tag>_species_strict.json (for archived rounds) and audit.py / score_gemma_maps.py read
#   <tag>_species.json, so without it the audit and the scoring run on the PREMERGE species.
#   (rr_community r1, 2026-09-22: the first audit was built that way and redone.)
python3 audit.py build --cell rr_community --round R    # blind routing + 2 planted pairs
#   -> fresh blind Sonnet-class auditor writes <tag>_audit_verdicts.json
python3 audit.py finalize --cell rr_community --round R
python3 arbiter.py build --tags rr_community_rR --out rr_community_rR  # if disputes
#   -> frontier arbiter writes <tag>_arbiter_raw.json
python3 arbiter.py apply --raw <tag>_arbiter_raw.json --default-round R
python3 audit.py finalize --cell rr_community --round R
bash launch_score_sk2.sh R                                 # sk2 GPU4 (verify idle first),
                                                            # offline batch Gemma
OMP_NUM_THREADS=6 python3 readout.py --cell rr_community --round R
```

**Stopping rule.** 2 consecutive rounds with MONITOR VA_nl gain < ε = .005 (signed,
TIER 1), or the cap of 5 rounds. A sub-ε round counts toward stopping **only if it was a
PROPOSING round** (registered 2026-08-08); a decomposition-only round never does.

**Two-tier rule.** Only the sealed fleet (TIER S) feeds Good-Turing / missing mass. Any
taxonomy-directed sweep is TIER D, is excluded from every estimator quantity, and any
table quoting mass names the tier it counted.

**species.py overwrite guard.** Once a round is merged, audited or scored, `species.py`
refuses to rebuild it. Never pass `--force` on a live round.

## Cell-specific deviations from the jokes_community template, all recorded

| file | deviation |
|---|---|
| `cells.py` | new loader; item corrected to "RoyalRoad fiction blurb" (task brief said "chapter/story text" -- verified wrong against the ledger title, the population manifest and the bank's own scorer, all of which say the text is the author's blurb); grouping key is the population's `stratum` column, NOT its `group` column (which is a per-row fiction_id singleton -- landmine, recorded); dense arm lives on **sk2**, not sk3 |
| `build_covariates.py` | new, but much simpler than jokes_community's: `date_created` is a native population column on every row (100% coverage), no external raw-scrape join needed |
| `fetch_dense.py` | targets **sk2**, not sk3 (verified live via ssh 2026-09-22: `rm_out_seed{42,1,2}/preds_{eval,test}.csv` all present under `/lfs/skampere2/0/alexspan/norm-research/datasets/creative-writing/royalroad_community_cell/dense_standard_rr_community/`) |
| `build_splits.py` | closure cut SALTED (`"rr-community-closure\|"`); the jokes_community hard-assert "no group straddles two dense splits" is RELAXED to a reported diagnostic here, because this cell's dense split is row-level (fiction_id singleton), not stratum-grouped -- 137 of 149 strata straddle train/held-out. This weakens the MONITOR group-independence guarantee (documented in the module docstring and carried into round0.py); granularity itself is much FINER than jokes_community (~65-70 candidate MONITOR strata vs jokes' ~6) |
| `round0.py` / `era_line.py` | `within_topic_auc` renamed `within_stratum_auc` (grouping unit is a genre::year stratum, not an LDA topic); `jackknife_topics` renamed `jackknife_strata`; master-ledger reference points at `results/rr_community_fused_stack.json` (n=739, T_ENSEMBLE .7117, VA_nl .5931) since this cell has no separate `vat_fullgrid_*` master ledger file the way jokes_community does |
| `harness_maps.py` | PROPOSERS: 3 Claude + 3 Codex (GLM slots DROPPED per the 2026-09-22 campaign-map registration, memory: GLM dead for this batch); K_A=15, K_B=10 (unchanged); Track-B MODE 3 rewritten around a story's own publication arc (chapter count / completion status / series signalling visible in the blurb) since the item has no posting-stream analogue the way a reddit post does; MODE 4 rewritten around RoyalRoad's genre-tag browsing/discovery mechanism |
| `audit.py` | four planted probe pairs rewritten for a story blurb (fresh premise vs genre-tag buzzword recitation; concrete scene-grounding vs a "what to expect" bullet list; a hooking opening line vs a "Synopsis:" label; coherent world-building vs raw blurb length) |
| `score_gemma_maps.py` | PERSONA = ("an expert editor of serialised fiction performing a measurement task", "STORY"); item_block hardcoded to match `score_rr_unified_banks.py::build_rr_community`'s ctx byte-for-byte (`FICTION DESCRIPTION (author blurb for a serialised web novel):\n"<text>"`, plain 6,000-char slice, no truncation marker) rather than derived from the generic `noun` the way jokes_community's item_block was; `--max-model-len` default raised to 8192 (task requirement; blurbs run up to 5,628 chars) |
| `launch_score_sk2.sh` | NEW file (task instruction): rsyncs to `sk2:/lfs/skampere2/0/alexspan/campaigns/rr_community/` and runs the scorer with `GEMMA4_PATH=/lfs/skampere2/0/shared_hf_cache/models--google--gemma-4-31b-it/snapshots/3548789868c5356dbf307c98e6f609007b82b3eb` on `CUDA_VISIBLE_DEVICES=4`, `--gpu-mem 0.60`. Written, NOT run, by this adapter build |
| `launch_score.sh` / `gpu_lane_runner.sh` | kept for parity (both were on the explicit copy list) but corrected: no fabricated "LANE A = GPU 5" claim (this campaign has no registered lane), GPU index is now a required argument, population count fixed to 3,604, `gpu_lane_runner.sh` made box-agnostic (honours the caller's `$HOME` instead of hardcoding sk3) so it works for both the sk2-authoritative and sk3-fallback launch scripts |

## Fleet

P = 6 across 2 families (Claude x3 sealed subagents, gpt-5.6-luna x3 via the Codex
companion). GLM slots dropped (see harness_maps.py PROPOSERS note). Not yet run.

## Scale note

3,604 rows x ~45 criteria + a 150-text anchor battery is roughly 165k prompts per round
-- about 40% of jokes_community's per-round volume, and the items are much shorter on
average (median 689 chars vs jokes' 3,508-char max) even though the context window is
wider (8,192 vs 4,096) to cover the corpus's own 5,628-char maximum. Budget well under an
hour on one idle sk2 card.
