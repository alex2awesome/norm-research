# Sealed-agent dispatch cards, round 1 -- unified_bounty (mathse_bounty, so_bounty, so_accepted)

Same discipline as `../jokes_community/DISPATCH.md`: everything here is prompt-file-in /
JSON-file-out; no agent is told anything that is not in its file. This porting pass
prepared every packet below and ran every DETERMINISTIC step; nothing that calls an LLM,
a judge, a proposer or an auditor was run, and nothing here touched a GPU.

Scratch root (per `harness_unified.py`, for the ALREADY-COMPLETED proposer fleet -- not
needed again this round):
`/private/tmp/claude-502/-Users-spangher-Projects-stanford-research-norm-research/4af6bd48-d6eb-47fd-bcda-50f8ab197379/scratchpad/unified_closure/<cell>_r1/`

## 1. Proposer legs -- ALREADY RUN, frozen (round 1 collection complete)

Realized fleet, all three cells: codex_luna x4 (`fleet_codex.log`, 8/8 slots each cell) +
claude_opus + claude_sonnet (sealed CLI sessions) = P=6, 2 families. GLM x4 failed at
launch (`fleet_glm.log`: rate-limited, `GLM_RATE_LIMIT_STOP`, 0/8 slots on every cell) and
was never retried. Do not re-dispatch proposer legs for round 1 -- `<cell>_r1_proposals.json`
is sealed and frozen.

## 2. Species-merge judges (2 sealed blind judges per CELL, BOTH tracks) -- PREPARED, NOT SEALED

`unified_species_merge.py build` ran for all three cells and wrote:

| cell | packet | key (do NOT send to judges) | pairs (A/B) | anchors |
|---|---|---|---|---|
| mathse_bounty | `mathse_bounty_r1_bmerge_packet.json` | `mathse_bounty_r1_bmerge_key.json` | 120/120 | 2 |
| so_bounty | `so_bounty_r1_bmerge_packet.json` | `so_bounty_r1_bmerge_key.json` | 120/120 | 2 |
| so_accepted | `so_accepted_r1_bmerge_packet.json` | `so_accepted_r1_bmerge_key.json` | 120/120 | 2 |

Every cell hit `--max-pairs 120` per track (the shortlist cosine >= 0.55 found at least
that many cross-proposer candidates in both tracks on a 6-proposer, ~90-A/~60-B-proposal
fleet). Anchors are genre-matched (Stack Overflow pairs for so_bounty/so_accepted,
Math.SE pairs for mathse_bounty; see `unified_species_merge.py`'s `SO_ANCHOR_*` /
`MATHSE_ANCHOR_*`), one SAME pair + one DIFFERENT pair per genre, same structure as the
jokes originals.

Two independent sealed judges read the SAME blind packet per cell; a pair merges only if
BOTH say SAME (strict). Seal wording, verbatim from jokes_community, unchanged:

> You are a blind concept-identity judge. Read `<cell>_r1_bmerge_packet.json`. For each
> pair decide whether X and Y name the SAME underlying concept or DIFFERENT concepts,
> judging the two descriptions on their own text. Write a single JSON object
> `{"judge": "<your model>", "verdicts": [{"pair_id": "...", "verdict": "SAME" or
> "DIFFERENT"}, ...]}` to `<outfile>`, one entry per pair including the anchor pairs. Do
> not read any other file and do not try to find out who wrote anything.

That is **6 sealed judge sessions total** (2 judges x 3 cells). After both verdict files
exist for a cell:

```bash
python3 unified_species_merge.py apply --cell <cell> --round 1 --tracks A,B \
        --verdicts <judgeA>.json,<judgeB>.json
```

writes `<cell>_r1_species_strict.json` (default is a NEW file, not in-place; pass
`--inplace` only for the legacy jokes behaviour).

## 3. Blind routing auditor (1 FRESH Sonnet-class subagent per CELL) -- PREPARED, NOT SEALED

`unified_audit.py build` ran for all three cells (on the PREMERGE species set -- see that
file's docstring on timing/ordering) and wrote:

| cell | prompt | key | items (25 selected + 4 planted) |
|---|---|---|---|
| mathse_bounty | `mathse_bounty_r1_audit_prompt.txt` | `mathse_bounty_r1_audit_key.json` | 29 |
| so_bounty | `so_bounty_r1_audit_prompt.txt` | `so_bounty_r1_audit_key.json` | 29 |
| so_accepted | `so_accepted_r1_audit_prompt.txt` | `so_accepted_r1_audit_key.json` | 29 |

A different fresh instance per cell (3 sessions total this round). Seal wording, verbatim:

> You are a blind auditor. Read `<cell>_r1_audit_prompt.txt`, follow it exactly, and write
> the single JSON object it specifies to `<cell>_r1_audit_verdicts.json`. You are not told
> who wrote any criterion; do not try to find out, and do not read any other file.

**RECOMMENDED, not yet done**: if `unified_species_merge.py apply` runs first (step 2),
re-run `unified_audit.py build --cell <cell> --round 1` on the POST-MERGE
`<cell>_r1_species_strict.json` before dispatching the auditor, so the audit reflects the
merged species set rather than the premerge one (see `unified_audit.py`'s docstring for
why this pass built on premerge instead of waiting).

After a cell's verdicts file exists:

```bash
python3 unified_audit.py finalize --cell <cell> --round 1
```
writes `<cell>_r1_routing_final.json`.

## 4. Arbiter (frontier model, provenance VISIBLE by design) -- CONDITIONAL, not built yet

Runs only when `unified_audit.py finalize` reports disputes (unknown until step 3 runs).

> You are the ARBITER. Read `<cell>_r1_arbiter_prompt.txt` and write the single JSON
> object it specifies to `<cell>_r1_arbiter_raw.json`. You may see which track proposed
> what -- that is intentional, you are adjudicating between them.

```bash
python3 unified_arbiter.py build --tags <cell>_r1 --out <cell>_r1
#   -> <cell>_r1_arbiter_prompt.txt  (dispatch to the arbiter)
python3 unified_arbiter.py apply --raw <cell>_r1_arbiter_raw.json --default-round 1
python3 unified_audit.py finalize --cell <cell> --round 1     # re-run after arbiter
```

## 5. Corpus-wide Gemma-4-31B scoring -- SCRIPT PREPARED, NOT RUN (GPU)

`unified_score_gemma_maps.py` (offline batch vLLM, PERSONA + item_block matched to each
cell's own A bank -- see that file's docstring for exactly what was matched and, for
so_bounty, what is NOT reproducible locally without two sk3-only auxiliary files) and
`launch_score_sk2.sh` (rsync + pinned-GPU launch on sk2, `CUDA_VISIBLE_DEVICES=2`,
`--gpu-mem 0.60`, `--max-model-len 8192`, `GEMMA4_PATH` pointed at sk2's shared Gemma-4-31B
snapshot) are written and ready. NEITHER WAS RUN by this porting pass (GPU + would launch
a judge model). Run only after step 3 (or step 2+3 if re-auditing post-merge) produces a
real `<cell>_r1_species.json` you're prepared to score.

## 6. Readout -- SCRIPT PREPARED, NOT RUN (needs steps 3 and 5, plus sk3-only dense preds)

```bash
OMP_NUM_THREADS=6 python3 unified_readout.py --cell <cell> --round 1
```
Needs `<cell>_r1_scores.npz` (step 5), `<cell>_r1_routing_final.json` (step 3), and
`d["dense"]` -- NOT LOCAL for any of the three cells (sk3-only; see `unified_cells.py`'s
docstring). Run this on sk3, or after a read-only copy of the three
`dense_standard_*/rm_out_seed*/preds_{eval,test}.csv` trees.

## LANDMINE: wait on PARSEABILITY, not existence

Ported verbatim from jokes_community/DISPATCH.md -- a subagent's output file exists from
the first byte it writes; `until [ -f <file> ]` fires mid-write and a `json.load` of the
partial file silently loses entries.

```bash
until [ -f "$F" ] && python3 -c "import json;json.load(open('$F'))" 2>/dev/null; do sleep 15; done
```

## Order of operations, round 1 remaining work (per cell, x3)

```
[DONE] species -> [DONE] bmerge build -> 2 MERGE JUDGES -> bmerge apply (strict)
  -> [DONE, premerge] audit build -> (recommended: re-build audit on post-merge species)
  -> AUDITOR -> audit finalize -> arbiter build (if disputes) -> ARBITER -> arbiter apply
  -> audit finalize -> launch_score_sk2.sh (sk2 GPU 2, offline batch) -> readout
```
