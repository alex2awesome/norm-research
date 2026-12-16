# Round 1 status -- unified_bounty (mathse_bounty, so_bounty, so_accepted)

Written 2026-09-22. Ports the jokes_community round-completion stack
(`species.py`, `species_merge.py`, `audit.py`, `arbiter.py`,
`score_gemma_maps.py`, `readout.py`, `closure_core.py`, `cells.py`
conventions) into `closure/unified_bounty/` and runs every DETERMINISTIC,
NON-LLM stage of round 1 for all three cells. No LLM/judge/proposer/auditor
was called, no GPU was touched, and nothing was written outside this
directory except a shared, gitignored, cross-campaign embedding cache (see
"Side effects," below). The frozen `<cell>_r1_slice.json`,
`<cell>_r1_proposals.json`, `<cell>_fleet_manifest_r1.json`, `harness_unified.py`,
`run_fleet_unified.py`, `fleet_codex.log`, `fleet_glm.log` were never
overwritten (verified: byte-identical, mtimes unchanged from the Aug 18
collection run).

## 1. Fleet composition actually used in round 1 (per cell -- identical across all three)

`harness_unified.py`'s `FLEET` constant plans P=8 (codex gpt-5.6-luna x4 + GLM-5.2 x4,
2-family floor at launch); the actual manifests (`<cell>_fleet_manifest_r1.json`) record
P=10 with 2 Claude legs appended ("claude legs appended as sealed CLI sessions if cap
allows", 3-family target). What the proposals files (`<cell>_r1_proposals.json`) show
actually happened, identically on all three cells:

| slot family | planned | realized | evidence |
|---|---|---|---|
| codex_luna (a/b/c/d) | 4 | **4** (all cells) | `fleet_codex.log`: `CODEX_LEG_DONE 8/8 slots` x3 (one block per cell) |
| glm (a/b/c/d) | 4 | **0** | `fleet_glm.log`: `[A/glm_a] 1302/429 attempt 0..3`, `GLM_RATE_LIMIT_STOP`, `CHECKPOINT: stopping GLM leg, 0 slots complete` -- repeated 3x (one per cell); `<cell>_r1_proposals.json`'s `missing_slots` lists all 8 GLM track x proposer slots on every cell |
| claude (opus, sonnet) | 2 | **2** (all cells) | present in `by_proposer` with 25 (or 24) proposals each |

**Realized fleet: P = 6, 2 families (codex_luna, claude)**, not the P=10/3-family target.
GLM was never retried after the rate-limit stop (retrying it would call an LLM, out of
scope for this porting pass). `so_bounty`'s `codex_luna_b` also came up short (10 of 25
Track-A slots; `by_proposer` in `so_bounty_r1_proposals.json`), so so_bounty's realized P
for Good-Turing purposes is 5 distinct proposers on Track A (still 6 on Track B).

Raw proposal counts (`n_proposals`, `by_track`), from `<cell>_r1_proposals.json`:

| cell | N total | Track A | Track B |
|---|---|---|---|
| mathse_bounty | 149 | 89 | 60 |
| so_bounty | 135 | 75 | 60 |
| so_accepted | 150 | 90 | 60 |

## 2. `unified_cells.py` -- what loads locally, what doesn't, and the alignment gate

Wrote `unified_cells.py` (the jokes-style `load()` contract) for the three cells. Key
finding, checked directly against the files rather than assumed: unlike jokes_community's
`*_va_nl_oof_*.npy` (which needs a re-derived bank-item_ids join), these three cells ship
ONE self-consistent `results/<cell>_va_oof.npz` (`ids`/`y`/`groups`/`V_nl`/`A_nl`/`VA_nl`
together, already in one row order) -- verified 100% agreement between that npz's `y`/
`groups` and the population.csv.gz's own `judgement`/`y_accepted` + `group` columns,
reindexed to the npz's `ids`, for all three cells.

**Adapted alignment gate** (in place of the jokes seed0-`.npy` rule): `AUC(z["y"],
z["VA_nl"])` in the npz's own order, checked against `ledger["ladder"]["VA"]["nl_mean3"]`
to < 1e-9. **PASSES EXACTLY (diff 0.0) for all three cells**:

| cell | assembled AUC(y, VA_nl) | ledger `ladder.VA.nl_mean3` | diff |
|---|---|---|---|
| mathse_bounty | 0.7225158416060857 | 0.7225158416060857 | 0.0 |
| so_bounty | 0.7785660196154376 | 0.7785660196154376 | 0.0 |
| so_accepted | 0.7166264884747828 | 0.7166264884747828 | 0.0 |

(`A_nl`/`V_nl` reproduce `ladder.A.nl_mean3` / `ladder.V.nl_mean3` the same way, also
exact -- checked as a bonus, not required.) Gate reports written to
`<cell>_oof_alignment_gate.json`.

**What is local vs. sk3-only** (checked via a read-only `ssh sk3 find`, never invented):

| resource | mathse_bounty | so_bounty | so_accepted |
|---|---|---|---|
| population.csv.gz | LOCAL | LOCAL | LOCAL |
| A/V bank shards+meta | LOCAL (`outputs/va_gemma_banks_mathse_bounty`, 32 A / 28 V) | LOCAL (`outputs/va_gemma_banks_so_bounty`, 40 A / 46 V) | **sk3-only**: reuses the shared so_votes bank verbatim (`ys["accepted_verdict"]`) at `sk3:.../outputs/va_gemma_banks_so_votes` |
| ledger + va_oof.npz | LOCAL | LOCAL | LOCAL |
| dense preds (`dense_standard_*/rm_out_seed*/preds_{eval,test}.csv`) | **sk3-only** | **sk3-only** | **sk3-only** |

`load()` reports `bank_available`/`dense_available` booleans and the sk3 remote path
rather than fabricating arrays; confirmed by running `python3 unified_cells.py` (all
three cells load without error; so_accepted correctly comes back with `A.shape[1]=0,
V.shape[1]=0, bank_available=False`; all three come back `dense_available=False`).

## 3. Species clustering + Good-Turing (RAN for all three cells)

Wrote `unified_species.py` (tau=.79 bge-large single-linkage, Good-Turing + LOPO
jackknife, two-tier rule, top-25 selection, identical algorithm to
jokes_community/species.py; field-name adapter documented in that file's docstring:
`description`->`instruction`, `parent`->`upstream_parent`, `mixed` str->bool, synthesized
`pid`). Ran it for all three cells -> `<cell>_r1_species.json`.

| cell | track | N | P (proposers) | families | S_obs | f1 | f2 | Good-Turing missing mass | recapture | LOPO mean (min-max) |
|---|---|---|---|---|---|---|---|---|---|---|
| mathse_bounty | A | 89 | 6 | 2 | 69 | 55 | 10 | **0.6180** | 0.188 | 0.6606 (0.6081-0.7162) |
| mathse_bounty | B | 60 | 6 | 2 | 45 | 37 | 5 | **0.6167** | 0.178 | 0.6500 (0.6000-0.7200) |
| so_bounty | A | 75 | 5 | 2 | 65 | 56 | 8 | **0.7467** | 0.123 | 0.7933 (0.7667-0.8500) |
| so_bounty | B | 60 | 6 | 2 | 43 | 37 | 1 | **0.6167** | 0.140 | 0.6233 (0.5800-0.6800) |
| so_accepted | A | 90 | 6 | 2 | 67 | 49 | 14 | **0.5444** | 0.254 | 0.6044 (0.5867-0.6267) |
| so_accepted | B | 60 | 6 | 2 | 40 | 28 | 6 | **0.4667** | 0.300 | 0.5067 (0.4000-0.6200) |

25 criteria selected per cell (top-k by n_distinct_proposers, n_members, stable sha256),
matching `K_A=15` + `K_B=10` from `harness_unified.py`. `n_directed_excluded=0` everywhere
(no TIER-D directed sweep ran for this campaign). Note: missing mass here is computed on a
P=5-6, 2-family fleet (GLM's 0/8 slots), so it should be read as an UPPER bound on the true
missing-mass estimate a 3-family, P=10 fleet would have produced -- fewer independent
proposers means less cross-recapture, which inflates Good-Turing's f1/n estimate.

A pre-existing data-quality artifact, NOT introduced by this port: some Track-A/B
`instruction` text in `<cell>_r1_proposals.json` still carries the harness's own template
fragments (e.g. `"DESCRIPTION: Scores high..."`, `"<=8 words | DESCRIPTION: ..."`) because
`harness_unified.py::collect()`'s LOOSE/PIPE regex fallbacks don't always strip the field
label the STRICT pattern would. Left as-is (the sealed collection is frozen, never
rewritten); it reads coherently to a human/LLM reader, just not byte-clean.

## 4. Blind pairwise species merge -- packet BUILT for all three cells, apply NOT run (sealed)

Wrote `unified_species_merge.py` (STRICT blind pairwise merge, both tracks, identical
algorithm to the jokes original; genre-matched calibration anchors -- one SO battery for
so_bounty/so_accepted, one Math.SE battery for mathse_bounty, each with one genuinely-SAME
pair and one superficially-similar-but-DIFFERENT pair, same structure as jokes'). Ran
`build` for all three cells:

| cell | Track-A pairs shortlisted | Track-B pairs shortlisted | anchors |
|---|---|---|---|
| mathse_bounty | 120 (hit `--max-pairs` cap) | 120 (hit cap) | 2 |
| so_bounty | 120 (hit cap) | 120 (hit cap) | 2 |
| so_accepted | 120 (hit cap) | 120 (hit cap) | 2 |

All three cells hit the 120-pairs-per-track cap at cosine >= 0.55 -- expected from a
6-proposer fleet emitting ~75-90 Track-A / 60 Track-B proposals each, with real
cross-proposer overlap. `apply` was **NOT run** (needs two sealed blind judges' verdict
files, which don't exist; see DISPATCH.md).

## 5. Blind routing audit -- prompt BUILT for all three cells (on PREMERGE species), finalize NOT run

Wrote `unified_audit.py` with four planted probe pairs rewritten per genre (one SO
battery, one Math.SE battery -- see that file for the exact text). Ran `build` for all
three cells, each drawing 2 of its genre's 4 pairs (round-1 stable-hash draw):

| cell | audit items (25 selected + 4 planted) | prompt size |
|---|---|---|
| mathse_bounty | 29 | 9,435 chars |
| so_bounty | 29 | 10,104 chars |
| so_accepted | 29 | 9,278 chars |

**Timing decision, made explicitly per this task's step 5 ("your call")**: built on the
PREMERGE species set (i.e. `<cell>_r1_species.json` as `species.py` wrote it, before
`species_merge.py apply`), because the strict merge needs two sealed judges that have not
run. This is a deliberate deviation from jokes_community/RUNBOOK.md's stated order (merge
apply, THEN audit build); recorded in `unified_audit.py`'s own docstring, and in
DISPATCH.md as a "recommended, not yet done: re-build audit on post-merge species" note
for whoever runs the merge for real. `finalize` was **NOT run** (needs the fresh blind
auditor's verdicts; see DISPATCH.md).

## 6. Gemma scoring -- script + launcher WRITTEN, NOT RUN (GPU)

Wrote `unified_score_gemma_maps.py` with PERSONA exactly as specified
(`so_accepted`/`so_bounty` = "an expert software engineer performing a measurement task" /
"ANSWER"; `mathse_bounty` = "an expert mathematician performing a measurement task" /
"ANSWER") and `item_block()` matched to each cell's own A-bank scorer, with the exact
match quoted in that file's docstring:

* **mathse_bounty**: EXACT match, fully reproducible locally. `datasets/stackoverflow-votes
  /score_bounty_banks.py::build_mathse_bounty::ctx` = `"QUESTION TITLE: {title[:400]}\n\n
  ANSWER:\n{_trunc(answer, 5000,3000,2000)}"`, title/answer recovered from
  population.csv.gz's own `text` column by the same split the bank builder uses. Verified
  by calling `build_job("mathse_bounty_r1")` -- 23,972 rows, 25 criteria, no errors.
* **so_accepted**: EXACT match, fully reproducible locally (so_accepted reuses the so_votes
  bank verbatim). `score_so_votes_bank.py::build_so_votes::ctx` = title + tags + truncated
  q_body (2400/1600/800) + truncated answer (5000/3000/2000), all as separate COLUMNS on
  `datasets/stackoverflow-votes/va/population.csv.gz`. Verified by calling
  `build_job("so_accepted_r1")` -- 16,001 rows, 25 criteria, no errors.
* **so_bounty**: **NOT reproducible byte-for-byte locally.** so_bounty's own
  population.csv.gz `text` column carries only title+answer (checked directly); the real
  bank's tags/q_body came from an sk3-only auxiliary
  (`/lfs/skampere3/0/alexspan/data/se_dumps/so_bounty_manual_population.jsonl.gz`) plus
  `so_bounty/qid_tags.json`, neither present in this checkout. `build_job()` uses a
  documented title+answer-only APPROXIMATION when those aux files aren't supplied (and
  prints a warning saying so); the exact match needs those two files copied read-only from
  sk3 first (`--so-bounty-aux`/`--so-bounty-tags` flags exist for that). Verified the
  approximation path runs without error (23,498 rows, 25 criteria).

Wrote `launch_score_sk2.sh` (rsync with `--relative` so the remote `REPO`-derivation in
`unified_cells.py` still resolves; `sk2:/lfs/skampere2/0/alexspan/campaigns/unified_bounty/`;
`GEMMA4_PATH=/lfs/skampere2/0/shared_hf_cache/models--google--gemma-4-31b-it/snapshots/
3548789868c5356dbf307c98e6f609007b82b3eb`; `CUDA_VISIBLE_DEVICES=2`; `--gpu-mem 0.60`;
`--max-model-len 8192`). **NOT RUN** (GPU + would launch a judge model).

## 7. Readout -- WRITTEN, NOT RUN (needs steps 5/6's outputs, and dense preds are sk3-only)

Wrote `unified_readout.py`, same computation as jokes_community/readout.py (Track-A
closure gain, spurious map with V-block rank-correlation annotation, ALL_B/STRICT
discount, stacked increment, swap-pair algebra, B-side missing-mass passthrough), adapted
to this cell family's grouped-OOF frame: `d["dense_split"] == "eval"` stands in for
jokes' FIT+MINE (mined-from, closure-fit side), `"test"` stands in for MONITOR (reserved,
honest gain-readout side), per `harness_unified.py`'s own module docstring. `era_line.py`/
`within_topic_auc` was DROPPED (no topic-grouping equivalent exists for this cell family;
question_id is already the outer CV group) rather than fabricated.
`current_blocks()` (new, small, not a port) reconstructs the "A-bank state entering this
round" from each prior round's own `_scores.npz`+`_routing_final.json`; for round 1 it is
simply the cell's pre-existing bank (`d["A"]`). The script correctly refuses to run
(`SystemExit`, not a silent NaN) when `dense_available` is False -- confirmed true for all
three cells right now.

## 8. What's ready vs. what remains sealed-dispatch

| artifact | mathse_bounty | so_bounty | so_accepted |
|---|---|---|---|
| `_r1_species.json` | done | done | done |
| `_r1_bmerge_packet.json` + `_key.json` | done | done | done |
| `_r1_bmerge_apply` (strict) | **sealed: 2 judges** | **sealed: 2 judges** | **sealed: 2 judges** |
| `_r1_audit_prompt.txt` + `_key.json` | done (premerge) | done (premerge) | done (premerge) |
| `_r1_audit_verdicts.json` / finalize | **sealed: 1 fresh auditor** | **sealed: 1 fresh auditor** | **sealed: 1 fresh auditor** |
| `_r1_arbiter_*` | conditional on disputes | conditional on disputes | conditional on disputes |
| `_r1_scores.npz` (Gemma) | **GPU, needs routing** | **GPU, needs routing + so_bounty aux files** | **GPU, needs routing** |
| `_r1_results.json` (readout) | **needs scores + sk3 dense** | **needs scores + sk3 dense** | **needs scores + sk3 dense** |

That's **6 sealed merge-judge sessions** (2 x 3 cells) + **3 sealed fresh-auditor
sessions** + a conditional arbiter pass, then two GPU dispatches (score, then readout),
exactly as itemized in DISPATCH.md.

## 9. Prerequisites this pass could NOT satisfy locally (reported, not invented)

* **so_accepted's A/V bank** -- sk3-only (`outputs/va_gemma_banks_so_votes`); found via a
  read-only `ssh sk3 find`, never copied into the repo.
* **Dense preds for all three cells** -- sk3-only
  (`datasets/{math-se/mathse_bounty,stackoverflow-votes/so_bounty,stackoverflow-votes/
  so_accepted}/dense_standard_*`); confirmed present on sk3, absent locally, via the same
  read-only find. Blocks `unified_readout.py` end-to-end, and blocks the T-side of every
  readout number until copied or run in-place on sk3.
* **so_bounty's exact scoring context** -- needs two sk3-only auxiliary files (question
  body + tags) not shipped with this repo checkout; documented in
  `unified_score_gemma_maps.py`, with an explicit fallback approximation and the exact
  `scp` commands to fetch them in `launch_score_sk2.sh`'s header comment.
* **bge-large-en-v1.5** was NOT pre-cached under `~/.cache/huggingface` on this machine as
  the task anticipated; this laptop had live internet access (verified with a direct HTTPS
  fetch), so the model was downloaded directly via `transformers` rather than detouring
  through sk3 -- simpler, and produces byte-identical embeddings either way.

## Side effects outside `closure/unified_bounty/`, disclosed

`closure/robust_mm/embed_lib.py` was imported UNCHANGED (not copied) exactly as
`jokes_community/species.py` and `species_merge.py` already do, because it is explicitly
shared, cross-campaign, cache-backed infrastructure (its own docstring: "Shared embedding
+ species machinery"). Its on-disk cache, `closure/robust_mm/emb_cache.npz`, is untracked
by git (`git ls-files` confirms it is not a tracked path) and grew from 25,619,980 to
27,300,521 bytes (+1.68 MB) as running `unified_species.py`/`unified_species_merge.py`
added this round's ~500 proposal-text embeddings to it -- the same thing every other
closure campaign's run does to that file. No other file outside `closure/unified_bounty/`
was read for writing, and `git status` before and after this pass shows no other path
touched.
