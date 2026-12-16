# rr_community — ROUND 0 REPORT

Scope actually performed: adapter build, splits, gate, round-0 readout. No proposer
prompt was rendered or sent to any model, no LLM was called, nothing ran on a GPU, and
no existing campaign directory or result file was modified (verified against `git
status`/`git diff` below). Everything lives under
`methods/taste_decomposition/closure/rr_community/`, newly created.

## 1. Data prerequisites — verified, exact paths

| prerequisite | path | status |
|---|---|---|
| ledger | `methods/taste_decomposition/results/rr_community_ledger.json` | present; n=3604, n_groups=149, group_column="stratum (genre::year, 149)", `nonlinear.VA["0"].auc`=0.625009568468255 |
| OOF seed0 | `methods/taste_decomposition/results/rr_community_va_nl_oof_seed0.npy` | present |
| OOF mean3 | `methods/taste_decomposition/results/rr_community_va_nl_oof_mean3.npy` | present |
| bank shards | `outputs/va_gemma_banks_scaleupC/rr_community_shard{0..5}.npz` + `rr_community_meta.json` | present; 3,604 items, A=45 (`a_names`), V=15 (`v_names`), `ys.followers_above_stratum_median` |
| population | `datasets/creative-writing/royalroad_community_cell/rr_community_population.jsonl.gz` | present; columns confirmed: fiction_id, text, followers, views, rating_pct, pages, chapters, genre, year, genres_all, title, date_created, judgement, stratum, row_id, group, split |
| dense dir | `datasets/creative-writing/royalroad_community_cell/dense_standard_rr_community/` | **local copy has NO `rm_out_seed*` dirs** (only `data.csv`, `manifest.json`, `split/{train,eval,test}.csv`). The actual per-seed predictions live on **sk2**, not sk3 and not locally — see §2 deviation 3. |
| frozen construct sentence | `methods/taste_decomposition/fusion/t0_templates.json` → `cells.rr_community.question` | present: "Will the following serial attract more followers than the typical serial in the same genre and publication year on RoyalRoad?" |
| E frame (`fusion/t0_rows/rr_community.npz` + `.meta.json`) | `methods/taste_decomposition/fusion/t0_rows/` | **DOES NOT EXIST.** Verified by directory listing and repo-wide grep; no `rr_community` entry in `t0_rows/` at all (2026-09-22 registry notes confirm this independently: "si_v2, rr_community, ... have NO local E frame"). This file is part of a *different*, later pipeline stage (fusion/rung1/rung2), never referenced by any closure-campaign script (grep across every `closure/*/cells.py` returns zero hits for `t0_rows`), so its absence does not block this adapter. `group_column` and population provenance were instead taken directly from the ledger (`"stratum (genre::year, 149)"`) and cross-verified against the bank's own `item_groups` array and the population's `stratum` column (byte-identical on a 5-row spot check and via the `load()`-time assertion, which passed on the full 3,604 rows). |

## 2. Deviations from the jokes_community template, and why

1. **Item is a blurb, not chapter/story text.** The task brief described the item as
   "web-fiction chapter/story text." Verified against three independent sources this is
   wrong: the ledger title ("X = author blurb"), the population manifest ("x": "deep-page
   ld+json description_text"), and the bank's own scorer
   (`datasets/va_gemma_banks/score_rr_unified_banks.py::build_rr_community`, ctx =
   `FICTION DESCRIPTION (author blurb for a serialised web novel):\n"<text>"`). Population
   text length: min 201 / median 689 / p99 2,759 / max 5,628 characters — far too short to
   be chapter prose. `cells.py::CELL_META["item"]` is set to "RoyalRoad fiction blurb".
2. **Grouping key landmine.** The population's own `group` column is the per-row
   `fiction_id` (a singleton — confirmed by the dense-split manifest: `"group": "fiction_id
   (singleton)"`). The bank's `item_groups` (the actual GroupKFold key) is byte-identical to
   the population's `stratum` column, not `group`. `cells.py::load()` asserts against
   `stratum`.
3. **Dense arm lives on sk2, not sk3.** Verified live via `ssh sk2` (2026-09-22):
   `/lfs/skampere2/0/alexspan/norm-research/datasets/creative-writing/
   royalroad_community_cell/dense_standard_rr_community/rm_out_seed{42,1,2}/
   preds_{eval,test}.csv` all present (dense chain landed 2026-08-23 per
   `notes/2026-07-27__vat-run-registry.md`, "U1 rr_community DENSE + VAT LANDED").
   `fetch_dense.py`, `gpu_lane_runner.sh` and `launch_score_sk2.sh` all target sk2.
4. **Structural split mismatch (the single biggest deviation).** jokes_community's
   `build_splits.py` hard-asserts no group straddles the dense train/held-out boundary,
   because that cell's dense split was itself topic-grouped. This cell's dense split is
   **row-level** (`sha256("rr_community::"+fiction_id)`, singleton `group`), not
   stratum-grouped. Verified count: of 149 strata, **137 have rows on both sides** of the
   dense boundary (0 held-out-only, 12 train-only). The jokes_community assertion is
   therefore FALSE here by construction of a decision made before this adapter existed (the
   dense arm's own split rule); it is relaxed to a reported diagnostic
   (`straddling_strata_train_and_heldout` in `rr_community_splits.json`). **Consequence,
   measured, not asserted away:** `group_overlap_fitmine_monitor` = 71/71 — *every* MONITOR
   stratum also has rows inside FIT+MINE (via the dense-train pool). The grouped-OOF V+A fit
   therefore only guarantees no *row* is scored on rows it was fitted on; it does **not**
   guarantee MONITOR's strata are entirely unseen by the bank fit, the way jokes_community's
   topics were. This travels with every Delta_beyond number below.
5. **Granularity runs the opposite direction.** jokes_community had only ~6 MONITOR topics
   (coarse group bootstrap). This cell has 71 MONITOR strata (373 rows) — an order of
   magnitude finer, so the group-cluster bootstrap band below is much less coarse than
   jokes_community's, even though the group-independence guarantee (deviation 4) is weaker.
6. **TIER 2 (within-stratum) is effectively unusable on MONITOR.** 373 MONITOR rows over 71
   strata ≈ 5.25 rows/stratum on average — far below the `within_stratum_auc` function's
   `min_n=25` floor (inherited unchanged from jokes_community, where 50 topics × ~320
   rows/topic made it well-powered). Result, measured: **1 stratum / 35 rows survive, 338
   rows dropped** (see §3). This is flagged here rather than silently reported as a
   round-0 "TIER 2" number; whoever runs round 1's `readout.py` will hit the identical
   collapse and should either lower `min_n` or mark TIER 2 not-available for this cell
   before quoting it.
7. **`build_covariates.py` is simpler, not harder.** `date_created` is a native population
   column on every row (100% coverage, verified), so no external raw-scrape join is needed
   — the opposite of jokes_community's 86.1%-matched sha1 join.
8. **Fleet is P=6, not P=8.** GLM proposer slots dropped per the 2026-09-22 campaign-map
   registration (memory: GLM dead for this batch of new campaigns). 3 Claude + 3 Codex.
9. **`score_gemma_maps.py` item view.** PERSONA = ("an expert editor of serialised fiction
   performing a measurement task", "STORY") as specified. The item_block itself is
   hardcoded to match `score_rr_unified_banks.py::build_rr_community`'s ctx **byte-for-byte**
   (`FICTION DESCRIPTION (author blurb for a serialised web novel):\n"<text>"`, plain
   6,000-char slice, no truncation marker — quoted verbatim from the source file in
   `score_gemma_maps.py`'s own docstring) rather than derived from the generic `noun`
   placeholder the way every other cell's item_block is. `--max-model-len` default raised
   to 8192 per task instruction (population max is 5,628 chars).
10. **`launch_score.sh` / `gpu_lane_runner.sh` corrected, not just renamed.** The
    jokes_community copies contained cell-specific claims that would be actively false for
    rr_community if left unedited (a fabricated "LANE A = GPU 5" registration, and a
    "16,000 rows" population size). Both were fixed rather than silently carried over;
    `gpu_lane_runner.sh` was also made box-agnostic (honours the caller's `$HOME`) since it
    is shared by both the sk2-authoritative and sk3-fallback launch scripts.
11. **`launch_score_sk2.sh` is new** (task instruction): rsyncs to
    `sk2:/lfs/skampere2/0/alexspan/campaigns/rr_community/` (a standalone directory, not the
    norm-research repo clone path `fetch_dense.py` reads from) and runs the scorer with
    `GEMMA4_PATH=/lfs/skampere2/0/shared_hf_cache/models--google--gemma-4-31b-it/snapshots/
    3548789868c5356dbf307c98e6f609007b82b3eb` on `CUDA_VISIBLE_DEVICES=4`, `--gpu-mem 0.60`.
    **Written, not run.**

## 3. Round 0, run in the RUNBOOK's order

```
python3 build_covariates.py     -> rr_community_covariates.csv (3,604/3,604 matched, 100%)
python3 fetch_dense.py          -> rr_community_dense_preds.csv (739 rows, seeds 42/1/2, from sk2)
python3 oof_alignment_gate.py   -> oof_alignment_gate.json
python3 build_splits.py         -> rr_community_splits.json, rr_community_population.csv
OMP_NUM_THREADS=6 python3 round0.py   -> rr_community_r0_context.json, rr_community_r0_preds.npz
OMP_NUM_THREADS=6 python3 era_line.py -> era_line.json, rr_community_era.npz
```

All six commands exited 0. Logs: `round0.log` (21.7 KB), `era_line.log` (8.1 KB).

### 3a. Alignment gate — **PASS**

```
AUC(y, oof_seed0, assembled order) = 0.625009568468255
ledger nonlinear.VA["0"].auc       = 0.625009568468255
abs_diff                           = 0.0            (< 1e-9 required)
GATE_PASS                          = true
shuffled counterfactual AUC        = 0.5022  (sanity: a broken join would read ~.50)
```

### 3b. Round-0 readout, TIER 1 (governing — pooled AUC on MONITOR)

| population | n | n strata | T (mean-of-seed-AUCs) | T per seed [42,1,2] | VA_nl | Delta_beyond (T − VA_nl) |
|---|---|---|---|---|---|---|
| **MONITOR** | 373 | 71 | **0.7074** | .6925 / .6936 / .7360 | **0.5969** | **+0.1104** |
| HONEST (M ∪ MONITOR) | 739 | 137 | 0.6924 | .6920 / .6768 / .7085 | 0.6102 | +0.0822 |
| eval_only | 383 | 117 | 0.6848 | .6890 / .6711 / .6943 | 0.6213 | +0.0635 |
| test_only (selection-free) | 356 | 113 | 0.6986 | .6949 / .6794 / .7214 | 0.5989 | +0.0996 |

State-0 bank fit: VA_lin(MONITOR)=0.6364, VA_nl(MONITOR)=0.5969 (per-seed .5947/.5913/.5972,
seed spread .0059), 58 total features (V=15, A=45, A NA-rate=.1331), grid picked
max_leaf_nodes=15 on all 3 seeds.

**Bootstrap (MONITOR, paired, n=2000 resamples):**
- Group-cluster (71 strata): 95% CI **[0.0640, 0.2000]**, mean .1295, P(Δ>0)=1.0
- Item-level (anticonservative w.r.t. stratum clustering, reported beside the group band
  per convention): 95% CI [0.0707, 0.1908], mean .1294

**Leave-one-stratum-out jackknife (MONITOR, 71 strata):** pooled Δ=.1104, jackknife mean
Δ=.1104, SE=.0344, pseudo-CI95 [.0430, .1778]. Most influential stratum:
`progression::2023` (Δ without it = .0948 — a ~1.6pp shift, not a single-stratum
artifact; the gap stays clearly positive with any one stratum removed).

**TIER 2 (secondary, within-stratum AUC), MONITOR — DEGENERATE, reported as such:**
`n_strata_used=1, n_rows_used=35, n_rows_dropped=338` (min_n=25 floor, inherited
unchanged from jokes_community). **This tier is not usable on MONITOR for this cell** —
see deviation 6 above. On the larger HONEST population it is somewhat better powered but
was not separately re-verified against the min_n floor here; treat any TIER-2 number for
this cell with that caveat until the floor is revisited.

**Swap baseline:** MONITOR w_plus=.7271, C_plus=.6771, C_minus=.3833,
spearman(bank,dense)=.4467; HONEST w_plus=.7117, C_plus=.6930, C_minus=.4058,
spearman=.4466. No swap-signature red flag (C_plus and C_minus both move in the expected
direction, well apart from .5).

### 3c. era_line.py — FREEZE ADDENDUM 4 (position-in-container)

- Coverage 100% (`date_created` native to every population row).
- `post_year` alone-AUC **within-stratum = exactly 0.5000** — confirms the
  (genre,year)-stratum design fully matches year out of the label, as intended.
- `created_utc` / `era_rank_pct` alone-AUC within-stratum = **0.4575** (below chance, in
  the causally expected direction: an older-within-stratum story has had more time to
  accumulate followers before the fixed 2026-08-12 snapshot, so a MORE RECENT story is
  *less* likely to be above its stratum's median — a genuine, if modest, exposure-time
  confound distinct from craft).
- Joint 6-covariate era model: AUC pooled_full=.5562, HONEST=.5745, within-stratum=.5441 —
  real but modest.
- Stacked increment over the era family (HONEST): era_alone=.5682, era+dense=.7113
  (**+.1431**), era+bank=.6231 (**+.0549**) — the dense model captures far more beyond the
  era nuisance than the bank does, consistent with the large Delta_beyond in §3b; the era
  channel does not explain away the gap (adjusting for the joint era model actually raises
  the decile-stratified Delta slightly: pooled .1015 → adjusted .1097 on HONEST).

### 3d. ε-resolvability power check

Task requirement: paired seed SD of VA_nl on MONITOR must be < ε = .005.

```
VA_nl_MONITOR_per_seed = [0.5947192436296553, 0.5913178830854376, 0.5972270264037819]
sample SD  (ddof=1) = 0.0029658108152380855
population SD (ddof=0) = 0.0024215743903203686
```

**Both readings are below ε=.005 — PASS.** Flagged for transparency: the template's own
`VA_nl_MONITOR_seed_spread` diagnostic (max − min, a *different* statistic than SD) =
0.0059091433183442454, which sits marginally *above* .005. The task asked specifically
for the SD, which passes cleanly; the max−min spread is reported here so the near-miss on
that separate statistic is not silently invisible.

## 4. Weak-instrument flag (registry 2026-08-23, carried forward)

The A bank's own K=50 anchor battery scores pos-vs-neg AUC **.5076** (near chance) on this
cell, and VA_lin (.6317, from the ledger) sits close to the word-probe floor (.6384) on
this cell's own probe gate (PASS_WITH_CONSTRUCT_NOTE). The large Delta_beyond measured in
§3b (+.08 to +.11 across populations) should be read against this: on a weak-instrument
cell, part of a large T-vs-bank gap is plausibly explained by instrument weakness rather
than genuine tacit content. This is not new to this adapter build — it is inherited from
the registry — but it is restated here because it directly bears on how round 1's map
should be interpreted.

## 5. May round 1 be dispatched?

**Yes — both mandatory gates pass:**
- OOF alignment gate: **PASS**, abs diff 0.0 (< 1e-9).
- ε-resolvability power check: paired seed SD of VA_nl on MONITOR = 0.0030 (sample) /
  0.0024 (population), both **< ε = .005**.

**Three caveats must travel with round 1+, none of which block dispatch but all of which
change how its output should be read:**
1. The MONITOR/FIT+MINE stratum-overlap (deviation 4): every MONITOR stratum also
   contributes rows to FIT+MINE via the dense-train pool, so the grouped-OOF guarantee is
   row-level, not stratum-level, on this cell.
2. TIER 2 (within-stratum secondary readout) is degenerate on MONITOR at the inherited
   min_n=25 floor (1 stratum survives). Fix or explicitly suppress before round 1's
   `readout.py` quotes it.
3. The weak-instrument flag on this cell's A bank (§4) — read Delta_beyond as
   instrument-limited-or-tacit, not simply as tacit, exactly as the registry's own
   footnote for this cell already requires.

## 6. All wired paths (for the record)

```
LEDGER      = methods/taste_decomposition/results/rr_community_ledger.json
OOF_SEED0   = methods/taste_decomposition/results/rr_community_va_nl_oof_seed0.npy
OOF_MEAN3   = methods/taste_decomposition/results/rr_community_va_nl_oof_mean3.npy
BANK_DIR    = outputs/va_gemma_banks_scaleupC/rr_community_{meta.json,shard0..5.npz}
POP         = datasets/creative-writing/royalroad_community_cell/rr_community_population.jsonl.gz
DENSE (sk2) = /lfs/skampere2/0/alexspan/norm-research/datasets/creative-writing/
              royalroad_community_cell/dense_standard_rr_community/
              rm_out_seed{42,1,2}/preds_{eval,test}.csv
GEMMA4_PATH = /lfs/skampere2/0/shared_hf_cache/models--google--gemma-4-31b-it/
              snapshots/3548789868c5356dbf307c98e6f609007b82b3eb
CAMPAIGN DIR = methods/taste_decomposition/closure/rr_community/  (this directory, new)
```

No file outside `methods/taste_decomposition/closure/rr_community/` was written or
modified by this build (verified: `git status`/`git diff` show the only pre-existing
dirty file in the whole `closure/` tree that touches a *sibling* cell,
`jokes_community/score_gemma_maps.py`, has an mtime of 2026-09-08 — before this session
started — and is unrelated ROB-1e judge-family-sweep work by a prior agent, not a change
made here).
