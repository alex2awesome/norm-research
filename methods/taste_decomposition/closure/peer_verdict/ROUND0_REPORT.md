# peer_verdict — ROUND 0 REPORT (2026-09-22)

Scope actually done: closure adapter + splits + gate + round-0 readout for the NEW
sealed metric-mining campaign on `peer_verdict` (ICLR accept/reject). No proposer
prompts were built, no LLM/proposer was called, nothing was run on a GPU, and no
existing campaign directory or result file was modified (verified below).

## 1. Directory built

`methods/taste_decomposition/closure/peer_verdict/` (NEW — did not exist before this
task). Copied from `../peer_revealed/` (cells.py, closure_core.py, harness_maps.py,
audit.py, arbiter.py, species.py, species_merge.py, run_fleet.py, readout.py,
stage1_slice.py, jackknife.py, decompose_round.py, discount_cumulative.py,
score_gemma_maps.py, gpu_runner.sh) then adapted; `round0.py`, `build_splits.py`,
`fetch_dense.py`, `oof_alignment_gate.py`, `launch_score.sh` did not exist in
`peer_revealed/` (it predates the round-0 script set) and were written fresh, following
the shape of `../mathse_vote/`'s versions (closest non-topic-based template) with
`RUNBOOK.md`/`DISPATCH.md` adapted from `../jokes_community/`'s. `build_covariates.py`
and `launch_score_sk2.sh` were also written (not in the task's literal copy list, but
required by step 6/7 of the brief).

## 2. Every file path wired

| what | path |
|---|---|
| bank matrix (V+A) | `datasets/peer-review/vat_3y/union_scores.npz` (V=17 raw, A=154 raw; same bank as peer_curation/peer_revealed) |
| population source | `datasets/peer-review/vat_3y/verdict.jsonl` (n=28,402 rows; 6,030 bank-covered + valid-judgement) |
| frame meta | `methods/taste_decomposition/fusion/t0_rows/peer_verdict.meta.json` (n_E=1,244, group_column=ntitle) |
| construct question | `methods/taste_decomposition/fusion/t0_templates.json` → `cells.peer_verdict.question` = "Will the machine learning paper with the following abstract be accepted at the conference it was submitted to?" → converted to the noun-clause construct `"whether the paper will be accepted at the conference it was submitted to"` for template substitution (`cells.VERDICT_CONSTRUCT`) |
| ledger / layer1 | `methods/taste_decomposition/results/peer_verdict_layer1.json` (n=6,030; ledger.VA_nl=.6876125399665395) |
| stored OOF vector (seed0) | `methods/taste_decomposition/results/peer_verdict_va_nl_oof_seed0.npy` (exists, shape (6030,)) |
| stored OOF vector (mean3) | **MISSING** — checked locally and on sk3 (2026-09-22, read-only); registry (`notes/2026-07-27__vat-run-registry.md:1505`) already flags "peer_verdict recoverable via its seed0 npy (never mean3)"; gate is defined on seed0 only and does not need it |
| dense model checkpoint | `datasets/peer-review/vat_3y/dense_llama/verdict/rm_out/best_model` (Llama-3.1-8B LoRA) — **ONE checkpoint only**; no `rm_out_seed{1,2}` exists locally or on sk3 |
| dense per-row predictions | `../peer_verdict_dense_preds.csv` (pre-existing, top-of-closure/ loose file from an earlier campaign; GPU-scored by `../rescore_dense_same_rows.py`, already run; COPIED positionally into this campaign's own `peer_verdict_dense_preds.csv`, no new GPU work) |
| Gemma bank scorer (for byte-matching the judge item view) | `datasets/peer-review/vat_3y/score_va_gemma_3y.py` |
| dense_llama split dir (cross-check) | `datasets/peer-review/vat_3y/dense_llama/verdict/split/{train,eval,test}.csv` |

## 3. Every deviation from the template

1. **`cells.py`** — added `CELL_META["peer_verdict"]` (group_column="ntitle",
   item="abstract", corpus="abstracts of machine-learning conference paper
   submissions", construct=`VERDICT_CONSTRUCT`, text_trunc=6000,
   layer1="peer_verdict_layer1.json") alongside the six existing entries, none of which
   were touched. Added a new loader `_load_peer_verdict()` (separate function, not a
   modification of `_load_peer`, so the six existing cells' behaviour is byte-identical
   to before). `load()` now wires `dense_seeds`/`dense_seed_ids`/`alignment_gate` for
   `peer_verdict` only (env override `PEER_VERDICT_SKIP_GATE=1`). Added module-level
   `T_by_seed()` and `sklearn_guard()` (peer_revealed's own `cells.py` had neither).
2. **`fetch_dense.py`** (new) — probes sk3 for the standard 3-seed
   `rm_out_seed{42,1,2}/preds_{eval,test}.csv` layout FIRST; it is absent (asserted in
   code, not just claimed). Falls back to the pre-existing single-checkpoint rescore,
   positionally joined and re-verified (id + dense_split equality) rather than trusted
   blind.
3. **`build_covariates.py`** (new, not in the literal copy list but required by step
   7) — `year`/`venue` are native `verdict.jsonl` fields, so this is an IDENTITY export
   + audit trail, not a fuzzy join like jokes_community's sha1 recovery.
4. **`build_splits.py`** — salt `"peer-verdict-closure|"` (task-specified), MONITOR
   defined strictly within the dense-held-out papers (θ=.50), `MONITOR_FULL` at θ=.80;
   duplicate-ntitle note carried through explicitly.
5. **`harness_maps.py`** — SCRATCH path renamed to `.../scratchpad/peer_verdict`;
   PROPOSERS is now Claude x3 (`claude_opus`, `claude_opus_b`, `claude_sonnet`) + Codex
   x3 (`codex_luna_a/b/c`); the two `glm_*` slots are REMOVED (not merely commented
   out). Track-B MODE 3 rewritten as the venue's submission cycle (year/review-round) —
   peer_revealed's copy of this file had no natural "contest stream" analogue for an
   abstract, so this is a genuine re-specification, not a copy-edit. A NEW MODE 4
   (corpus priors: ML subfield/topic, author/lab standing, subfield writing convention,
   resubmission signs) was added, matching the 4-mode Track-B brief mathse_vote and
   jokes_community both carry — peer_revealed's own copy of this file only had 3 modes
   and was not silently left that way.
6. **`run_fleet.py`** — SCRATCH path fixed; `codex` leg's default id list extended to 3
   ids; `glm` leg's default id list is now empty (was `["glm_a","glm_b"]"`) so it cannot
   silently no-op-dispatch to a dead endpoint.
7. **`audit.py`** — all four planted probe pairs REWRITTEN for the accept/reject
   construct (quantitative-result, named-competitor, stated-experimental-scope,
   theory-vs-empirical-claim, each paired with an incidental stylistic look-alike);
   distinct wording from peer_revealed's/peer_curation's set. Also fixed one leftover
   humor-corpus phrase ("comic idea") in the shared `AUDIT_PROMPT` template that
   peer_revealed's own copy still carried, to abstract-appropriate wording.
8. **`score_gemma_maps.py`** — added `PERSONA["peer_verdict"] = ("an expert academic
   peer reviewer performing a measurement task", "ABSTRACT")`. Checked the item-block
   match against the actual bank scorer (`score_va_gemma_3y.py`): both use noun=
   "ABSTRACT" and 5,000-char truncation, so the item PRESENTATION already matched
   byte-for-byte with no code change needed — see quotes below. `GEMMA4` now reads
   `os.environ.get("GEMMA4_PATH", <sk3 default>)` so `launch_score_sk2.sh` can override
   it.
9. **`launch_score.sh`** (new) — uses `gpu_runner.sh`'s poll-and-claim convention
   (peer_revealed's own `score_on_sk3.sh` hard-codes the peer_revealed+peer_curation_ext
   pair and was not reused).
10. **`launch_score_sk2.sh`** (new, written per step 6, NOT run) — rsyncs to
    `sk2:/lfs/skampere2/0/alexspan/campaigns/peer_verdict/`, sets
    `GEMMA4_PATH=/lfs/skampere2/0/shared_hf_cache/models--google--gemma-4-31b-it/snapshots/3548789868c5356dbf307c98e6f609007b82b3eb`,
    pins `CUDA_VISIBLE_DEVICES=2`, `--gpu-mem 0.60`. Does not use `gpu_runner.sh` (that
    script's polling/claim/ledger machinery is sk3-specific).
11. **`round0.py`** (new) — no within-group (TIER 2) readout: this cell's
    group column (`ntitle`) is ~one-to-one with rows (5,999 groups / 6,030 rows), unlike
    jokes_community's topics or mathse_vote's questions, so no within-group AUC is
    defined. Adds the epsilon-resolvability power check (§6 below), which none of the
    three templates carry in this exact form.
12. **`gpu_runner.sh`** — the ledger claim-line's descriptive `cell=` string was updated
    from the old "peer_review layer3 closure (revealed + curation_ext)" to name
    `peer_verdict` (cosmetic; the polling/claim mechanics are untouched).

## 4. Gate result

`oof_alignment_gate.py`, run standalone and again inside `build_splits.py`/`round0.py`'s
`cells.load()` call:

```
published_seed0_auc          0.6876125399665395
assembled_order_pooled_auc   0.6876125399665395
abs_diff                     0.0
GATE_PASS                    true
mean3_available              false (see §2 above)
```

**PASSES**, reproducing the ledger AUC to exactly 0.0 (well under the 1e-9 requirement).

## 5. Round-0 readout

Splits (`peer_verdict_splits.json`): population n=6,030 / 5,999 groups, salt
`"peer-verdict-closure|"`, FIT+MINE=5,415 rows, MONITOR=615 rows (612 groups),
dense-held-out=1,244 (603 eval / 641 test), mining slice M=629,
`group_overlap_fitmine_monitor`=0.

| population | n | T (dense) | VA_nl (bank) | Δ_beyond = T − VA_nl |
|---|---|---|---|---|
| **MONITOR** (governing, TIER 1) | 615 | **0.784625** | **0.680473** | **+0.104152** |
| HONEST (= M ∪ MONITOR, all dense-held-out) | 1,244 | 0.776917 | 0.677236 | +0.099681 |
| mining slice M | 629 | 0.770493 | 0.673717 | +0.096776 |
| eval-only | 603 | 0.793149 | 0.676027 | +0.117122 |
| test-only (selection-free half) | 641 | 0.761571 | 0.677865 | +0.083706 |

`T` = mean over dense seeds of AUC; this cell has **n_seeds=1**
(`dense_seed_ids=["best_model"]`), so `T` coincides with the seed-ensemble AUC by
construction (recorded, not assumed). Bank state: 101 kept features (17 V-raw / 154
A-raw before `closure_core.clean_fit`'s degeneracy screen on FIT+MINE), A NA-rate .649.

**Group-cluster bootstrap** (paper clusters, MONITOR, n=2000): AUC(dense) − AUC(VA_nl)
mean +0.1043, 95% CI [+0.0617, +0.1453], P(>0)=1.0.

**Leave-one-paper-out jackknife** (MONITOR, 612 papers): pooled Δ=0.104152, jackknife
mean Δ=0.104152, SE=0.021131, pseudo-CI95 [0.0627, 0.1456] — no single paper drives the
residual.

**Swap baseline** (MONITOR): C+ = 0.7537, C− = 0.4151, Spearman(bank, dense) = 0.5413 —
the bank agrees with the dense model far more often when the dense model is right than
when it is wrong, the expected direction, well short of a swap signature (which would
show C− pushed toward .5 while C+ rose further).

## 6. Epsilon-resolvability power check

> paired closure-fitting-seed SD of VA_nl on MONITOR (`closure_core.SEEDS = (0,1,2)`,
> the grouped-OOF GBM refit seeds — **not** the dense model's seed)

```
VA_nl_MONITOR_per_seed = [0.666784, 0.688864, 0.686005]
paired_seed_SD          = 0.012008
epsilon                 = 0.005
PASS                    = FALSE
```

**The check FAILS**: the SD from re-fitting the SAME bank state at three different
closure-fitting seeds (.0120) is more than double the ε=.005 the stopping rule uses to
call a round's gain real. A round-1 (or any round's) apparent MONITOR gain smaller than
roughly .012 cannot be told apart from bank-refitting noise alone, before any proposer
noise is even added on top. This is a genuine property of this cell's bank-fitting
variance at 101 features and 5,415 FIT+MINE rows, not a bug in the check.

## 7. May round 1 be dispatched?

**Yes, mechanically** — the adapter, splits, and gate are all sound (gate passes exactly,
`group_overlap_fitmine_monitor`=0, no duplicate-key or dense-split-mismatch assertions
fired, `dense_finite_on_heldout`=true). Nothing in the pipeline blocks a dispatch.

**With a caveat that should travel with every early-round readout**: the
epsilon-resolvability power check above FAILS. The programme's standard ε=.005
stopping-rule threshold is under-powered for this cell's current bank-fitting variance
(SD=.0120). A round-1 dispatcher should either (a) accept that only gains larger than
roughly .012 are resolvable from noise and read smaller ones as inconclusive rather than
"no gain", or (b) average `closure_core.fit_block`'s bank-state fit over more than 3
closure-fitting seeds before applying the stopping rule at ε=.005. Neither fix was
applied here — round 0 stops at reporting the number, per the task's scope.

Separately, the round-0 residual itself is large and well-supported: Δ_beyond=+0.1042 on
MONITOR (bootstrap CI entirely positive, jackknife stable across all 612 held-out
papers), so there is a substantial gap for a mining campaign to go after — the
power-check caveat is about resolving SMALL round-to-round gains, not about whether
there is a residual worth mining at all.

## 8. What was NOT done (out of scope, per the task)

* No proposer prompts were built (`harness_maps.py build` was never invoked).
* No LLM/proposer was called (no Claude/Codex/GLM dispatch of any kind).
* Nothing was run on a GPU (`fetch_dense.py` copied a pre-existing, already-scored CSV;
  `score_gemma_maps.py` was edited but never executed; `launch_score.sh` /
  `launch_score_sk2.sh` were written but never run).
* No existing campaign directory or result file was modified — verified via
  `git status --porcelain`: only `methods/taste_decomposition/closure/peer_verdict/` is
  new/untracked; the loose top-level `peer_verdict_dense_preds.csv` /
  `peer_verdict_population.csv` / `peer_verdict_splits.json` /
  `peer_verdict_oof_fitmine.{json,npz}` files and
  `results/peer_verdict_layer1.json` / `results/peer_verdict_va_nl_oof_seed0.npy` show
  no changes.

## Appendix: item-block match quoted verbatim (task step 6 requirement)

Original bank scorer (`datasets/peer-review/vat_3y/score_va_gemma_3y.py`), SYS text:

> You are an expert academic peer reviewer. You are given a paper's ABSTRACT and ONE
> quality criterion. Decide how strongly the abstract, on its own evidence, satisfies
> that criterion. Answer with EXACTLY ONE token:
>   1.0 = clearly satisfies the criterion
>   0.5 = partially / weakly / borderline
>   0.0 = fails / cuts against the criterion
>   NA = the abstract gives no evidence bearing on this criterion
> Judge the paper's quality, not whether it will be accepted. Output only the token.

Original bank scorer's item block: `f"{SYS}\n\nABSTRACT:\n{text[:5000]}\n\n{metric_block}"`
where `metric_block = f"CRITERION: {name}\nDESCRIPTION: {description}\n\nAnswer with one token:"`.

`score_gemma_maps.py`'s item block (for `noun="ABSTRACT"`, `MAXCHARS=5000`, unchanged by
this task): `f"{SYS}\n\n{noun}:\n{text[:MAXCHARS]}\n\n{block}"` — the noun ("ABSTRACT")
and truncation length (5,000 chars) are IDENTICAL to the original bank scorer; only the
SYS wording and the criterion-block/answer-scale differ (0-10/NA vs. 1.0/0.5/0.0/NA),
which is the standing, deliberate convention for every mined-criteria bank in this
programme (mined criteria are always scored on the richer 0-10 scale), not something
this task was asked to change.
