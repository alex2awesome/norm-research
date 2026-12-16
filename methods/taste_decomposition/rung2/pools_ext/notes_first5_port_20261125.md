# The five first-wave pool tasks in the scaling layout (2026-11-25)

Goal: the three generator-scaling experiments (reasoning budgets, agent teams of Qwen 2.5 14B, the open-weight size ladder) on the five
first-wave pool tasks, so that the scaling figure covers all 35 tasks. Status: code and CPU dry run only. Nothing was launched and
nothing was copied to sk3.

Files: `t2_first5.py` (new registry module), `lane_first5_20261125.sh` (new lane, not launched), this note.

## 1. Tasks

| Task | Prompt set (pools file) | Prompts (first 50 generated) | Generation spec read by name from | Answer limit | Long-form (>= 1,200) |
|---|---|---|---|---|---|
| jokes_community | `jokes` (`pools_jokes.json` = `rung2/rung2_pools_jokes.json`, file order) | 300 | `rung2_generate_pools.py` BASE / PERSONA / MAXTOK / user_msg, cell "jokes" | 300 | no |
| jokes_removal_v2 | `jokes` (the same file) | 300 | the same | 300 | no |
| mathse_vote_score | `mathse` (`pools_mathse.json`, NOT BUILT: needs `rung2/rung2_mathse_bodies.json`) | 150 | `rung2_generate_pools.py`, cell "mathse" | 1,200 | yes |
| cw_community | `wp_stories` (`pools_wp_stories.json` = wp_award's 150 pools) | 150 | `rung2_generate_v2.py` BASE / CONDITIONS, max_tokens of main() | 1,500 | yes |
| wp_award | `wp_stories` (the same file) | 150 | the same | 1,500 | yes |

The jokes pools need no brief: the first-wave generator already treats the post title as the setup ("Write ONE complete joke for
r/Jokes whose setup is exactly the title below"), and we reuse that instruction verbatim. The Math.SE user message is the question
title plus the question body, as in the first wave; without the bodies file the prompts would be title-only, so the lane stops instead.

Instruction conditions (gen_spec.CONDITIONS, as for the other 30 tasks; the instruction texts are the first-wave generators' own):

| Condition | Instruction | Temperature |
|---|---|---|
| plain | base instruction | 1.0 |
| human, veryhuman, casual, literary | persona + base instruction | 1.0 |
| hightemp | base instruction | 1.3 |

Sampling in all three generators: temperature, top_p 0.95, max_tokens, seed. No repetition penalty.

## 2. Scoring

| Task | Reference rows (400, `T2.pick`) | Judge bank | Criteria | Dense model (registered AUC) | Frame (rows x columns) | Registry entry |
|---|---|---|---|---|---|---|
| jokes_community | dense held-out rows (t2_xports) | `rung2_score_bank_e1` cell "jokes" | 47 base + 50 mined | `datasets/humor/reddit_jokes/dense_standard/rm_out_seed42` (.7469) | 3163 x 124 | existing, unchanged |
| jokes_removal_v2 | `tasks2._jokes_removal` | base bank | 47 | `.../dense_standard_jokes_removal_v2/rm_out_seed42` (.9198) | 3562 x 74 | existing, unchanged; `__open` bank exists |
| mathse_vote_score | `closure/mathse_vote/mathse_vote_population.csv`, dense_split eval + test | `rung2_score_bank_e1` cell "mathse" (t2_xports helpers) | 32 base + 32 mined (V 28) | `datasets/math-stackexchange/v2_va/dense_standard_mathse_vote_score/rm_out_seed42` (.6538) | 2326 x 92 | NEW in t2_first5.py |
| cw_community | `closure/cw_community/cw_honest_population.csv` | `rung2_score_bank_cw.py` (round7 bank order, one block) | 129 (V 15) | `datasets/creative-writing/wp_clean_rm_out` (.7921) | 7008 x 144 | NEW in t2_first5.py |
| wp_award | `t2_wpextra._wp_award` | stage0 base bank | 45 | `.../wp_award/dense_standard/rm_out_seed42_retrain20261115` (.6602) | 1501 x 60 | existing, unchanged; `__open` bank exists |

The scorers handle all five unchanged: score_bank_ext and dense_score_ext read REG entries; select_multi reads `frame` and `v`;
the readouts read `select_scores_* / dense_scores_*` files. The articulated head of the two new entries is select_ext's recipe
on the fusion frame (as for the other 30 tasks), not the first wave's closure_core / closure_lib_cw full fit (see 5.2).

## 3. Code changes (all additive)

| File | Change |
|---|---|
| `t2_first5.py` (new) | GEN `jokes`, `mathse`, `wp_stories`; POOLS for the same; REG `mathse_vote_score`, `cw_community`; CPU checks `gen`, `judge`, `frame <task>` |
| `tasks2.py` | `GROUPS += ("t2_first5",)` (loaded last; new keys only). `legacy_cands`: a source with NO `rung2/rung2_e1_candidates_<stem>_<source>.csv` is read from `candidates_<stem>_<source>.csv` here |
| `t2_wpextra.py` | `EXT_POOLSET = "wp_stories"`; `_cand_rows`: a source not in E2_CANDS is read from `candidates_wp_stories_<source>.csv` when it exists (before: skipped) |
| `sizes_readout_lib.py` | `TAGS += ("osf5",)`; `TASKS` (the nine) unchanged |
| `scaling_readout_all_20261124.py` | `FIRST5` table and `--with-first5` (adds the five tasks and tags rb5, ag5; output name gets `_with_first5`). The default run is unchanged |
| `pools_jokes.json`, `pools_wp_stories.json` (new) | `python3 build_pools2.py jokes wp_stories` |

Existing tasks are byte-identical. We rebuilt the pre-edit `tasks2.py` and `t2_wpextra.py` and compared fingerprints: the
generation prompts (instruction, temperature, user message, answer limit) of the first 3 pools x 6 conditions of all 20 existing
prompt sets are identical; the items of jokes_removal_v2, jokes_community and wp_award are identical under the old source list
(qwen14b, phi4, codex) and under a list with new-style sources (4,600 / 6,400 / 4,600 / 6,400 / 2,200 / 2,200 items); REG grows
from 30 to 32 keys and no existing key changed. The all-task laptop readouts that loop over `sorted(T2.REG)` (readout_ext,
diagnose_ext, human_baseline_ext, length_check_ext, pick_percentiles_ext) read only `__open` files, which the two new keys do not
have, so their outputs are unchanged (readout_ext prints two extra "not scored yet" lines).

## 4. CPU dry run (laptop)

| Check | Result |
|---|---|
| load_pools | jokes 300 pools, wp_stories 150; mathse fails until the bodies file is copied |
| Generation prompts, first 50 pools x 6 conditions (`python3 t2_first5.py gen`) | jokes 300 of 300 and wp_stories 300 of 300 identical to the first-wave generators (instruction, temperature, user message, answer limit). mathse with stand-in pools in the scratchpad (title only, and a placeholder body): 300 of 300 identical on both, so only the real bodies are missing |
| Judge prompts (`python3 t2_first5.py judge`) | mathse: 96 base + 96 mined prompts identical to `rung2_score_bank_e1.build_prompts` on 3 reference rows and on 3 first-wave candidates; dense text identical. cw: 3 of 3 first-wave candidates have 129 judge prompts identical to `rung2_score_bank_cw.py` main() and dense text identical to `rung2_dense_score_cands.py` main(); system prompt, context and parser equal to stage0 / score_round; the first 45 blocks equal wp_award's |
| Frames (`python3 t2_first5.py frame <task>`, one process per task) | all 400 reference rows of each task are frame rows with the frame's labels |
| V block on the reference rows | correlation 1.0 with the stored frame columns for cw_community and jokes_community. mathse: 9 of 11,200 cells differ, on 3 rows, in 3 length-type columns. Cause: the stored V was computed on `datasets/math-stackexchange/v2_va/population.csv.gz`, where these 3 answers carry CRLF line ends; the closure population (our reference text) has LF. The judge sees the LF text. Column correlations stay 1.0; we left it |
| Block layout against the frame | mathse V 28 + 32 base + rounds 14 / 5 / 13; jokes_community rounds 9 / 14 / 4 / 11 / 12; cw V 15 then 129 in round7 bank order (`round7_state.npz` bank_names == manifest). select_multi's block check repeats this on real scores |
| score_bank_ext items and prompts, with full-size FAKE candidate files for every source (scratchpad only, `tasks2.HERE` pointed there) | every source of every tag is picked up (15 / 13 / 12 of 15 / 13 / 12), 50 pools each; reference rows of jokes_removal_v2 and wp_award are copied from `__open` (and their first-wave qwen14b rows under osf5) |
| dense_score_ext `--dry` | resolves the adapter directory, max length and items for every task and tag |
| Readout tables | the five tasks resolve in `FIRST5`, `T2.REG`, `T2.GEN`; long-form by the fixed rule: mathse_vote_score, cw_community, wp_award; L.TAGS ends with osf5 |
| Lane scheduler (copy with stub commands, bash 3.2) | refuses cards 1 and 2 and caps outside 45-92; stops in preflight without a ledger CLAIM when the bodies are missing; full run at cap 50 holds at most 48% (except the 70B rule); with a 30 GB co-tenant the two 70B-class families are skipped and osf5 is judged without them; at cap 92 the four 2026-11-24 generators start together and two judge workers run side by side |

Judge prompts per task and tag (from the dry run, full-size candidate files):

| Task | rb5 | ag5 | osf5 | Total |
|---|---|---|---|---|
| cw_community | 632,100 | 154,800 | 593,400 | 1,380,300 |
| jokes_community | 475,300 | 116,400 | 533,500 | 1,125,200 |
| mathse_vote_score | 313,600 | 76,800 | 294,400 | 684,800 |
| jokes_removal_v2 | 211,500 | 37,600 | 155,100 | 404,200 |
| wp_award | 202,500 | 36,000 | 148,500 | 387,000 |
| Total | 1,835,000 | 421,600 | 1,724,900 | 3,981,500 |

## 5. Choices we made, and the alternatives (please confirm)

1. **Shared prompt sets.** jokes_community and jokes_removal_v2 share `jokes`; cw_community and wp_award share `wp_stories`
   (wp_award's 150 pools, which are cw_community's held-out CW402 prompts outside wp_award's training split). One generation serves
   two tasks. Alternative: cw_community gets its own prompt set over its CW402 prompts (doubles story generation).
2. **Articulated head.** select_ext's recipe on the fusion frame, as for the other 30 tasks. Alternative: the first wave's
   closure_core / closure_lib_cw full fit, which matches the first-wave figures but not the other 30 tasks of the scaling figure.
3. **clean_story.** cw_community judges the stored story (the first wave did not clean); wp_award cleans it (its existing entry). So
   the same story can reach the two judges in slightly different form. Alternative: the same treatment for both.
4. **Copy check for jokes.** The pools carry no human original, so a model that recalls a famous punchline is not flagged
   (`copies_of_human_original.json` covers best-paper abstracts and headlines only). Alternative: compare each joke with the pool
   post's own joke body; that needs a rule (for example ptx_copy_check's 6-word overlap >= 0.25).
5. **Qwen 2.5 14B under osf5** is the first-wave text (seed 20260911 for jokes and Math.SE, 20260824 for stories; same instruction,
   temperature, top_p and limit as generate_ext, which uses seed 20261111). These files cover all pools, so about 260k judge prompts go
   to pools beyond the first 50. Alternative: regenerate Qwen 2.5 14B with generate_ext on the first 50 pools.
6. **Reference rows judged once per tag** for jokes_community, mathse_vote_score and cw_community (no `__open` bank): about 350k
   prompts, two thirds avoidable by a refs-only `__open` pass first. We did not add one, because `open` means the qwen14b / phi4 / codex
   tag everywhere else.
7. **The 45 wp_award base criteria are the first 45 of cw_community's 129**, so the stories are judged on them twice (about 0.6M
   prompts). Reusing them would need new code in score_bank_ext.
8. **70B-class families** (share 0.84) cannot stack beside a co-tenant. They start only when nothing else of the lane runs and the
   card has 166 GB free; if that has not happened 6 hours (`FIRST5_BIG_WAIT_H`) after everything else is done, they are skipped and
   osf5 is judged without them (a later run would need its own tag). Alternative: a quantized 70B, which changes the generator.

## 6. Running it (sk3)

Before launch:
1. Pull `rung2/rung2_mathse_bodies.json` from sk3 to the laptop, then `python3 build_pools2.py mathse` (with the argument; without
   arguments build_pools2 rewrites every pools file) and `python3 t2_first5.py gen` (expect three "identical" lines). The lane can
   also build pools_mathse.json on sk3 itself.
2. Copy, laptop to sk3 (`methods/taste_decomposition/rung2/pools_ext/`): `t2_first5.py`, `tasks2.py`, `t2_wpextra.py`,
   `sizes_readout_lib.py`, `scaling_readout_all_20261124.py`, `pools_jokes.json`, `pools_wp_stories.json`, `pools_mathse.json` (once
   built), `lane_first5_20261125.sh`, this note. The running lanes start a new python process per step, and these edits leave their
   tasks byte-identical.
3. Check on sk3 (the lane preflight checks these and stops before claiming the card): `rung2/` first-wave files
   (`rung2_generate_pools.py`, `rung2_generate_v2.py`, `rung2_pools_jokes.json`, `rung2_pools_mathse.json`,
   `rung2_e1_candidates_{jokes,mathse}_qwen14b.csv`, `rung2v2_candidates_qwen14b_e2.csv`, `rung2_e2_prompts.json`,
   `rung2_bank_manifest_cw.json`, `rung2_score_bank_e1.py`, `rung2_score_bank_cw.py`), `closure/mathse_vote/`,
   `closure/cw_community/cw_honest_population.csv`, the closure and fusion files behind jokes_community's reference rows, and the
   five dense model directories of section 2. The jokes and Math.SE adapters were used on sk2 in the first wave; if they are not on
   sk3, the preflight prints `PREFLIGHT_WARNING` and the dense step of those tasks fails until they are copied box to box (a rerun then
   does only the missing files).

Launch (a card other than 1 and 2; cap 50 stacks beside a co-tenant, cap 92 on a card of its own):

    nohup bash lane_first5_20261125.sh <card> [cap] > lane_first5.log 2>&1 &

Rough GPU time (lane_scaling_all_20261124.log for 17 prompt sets: reasoning 4.7 / 5.7 / 6.4 h for 4B / 8B / 14B, teams 7.0 h, all
stacked at 0.88; judge rates 66 to 285 prompts per second at 0.45 in score_ag3.log):

| Part | Estimate |
|---|---|
| Reasoning (3 Qwen 3 models) + teams, 3 prompt sets | about 1.2 to 2 h each, stacked; 2 to 3.5 h at cap 50 |
| Size ladder, 9 families up to 32B | 1.5 to 3 h, one family at a time |
| Llama 70B and Qwen 72B | 0.5 to 1 h each, on an otherwise idle card |
| Judge, 3.98M prompts | about 10 worker-hours at 0.45 (6 to 17); one worker at cap 50, two at cap 92 |
| Dense, 15 runs | under 0.5 h |
| Wall clock | about 15 to 22 h at cap 50; about 8 to 11 h at cap 92 |
| Card-hours (share x time) | about 8 to 10 |

## 7. After the run (laptop)

Fetch the files of the three tags, then fit and read out:

    R=sk3:/lfs/skampere3/0/alexspan/norm-research/methods/taste_decomposition/rung2/pools_ext
    rsync -a --include='bank_scores_*__rb5.npz' --include='bank_scores_*__ag5.npz' --include='bank_scores_*__osf5.npz' \
      --include='dense_scores_*__rb5.*' --include='dense_scores_*__ag5.*' --include='dense_scores_*__osf5.*' \
      --include='candidates_jokes_*.csv' --include='candidates_mathse_*.csv' --include='candidates_wp_stories_*.csv' \
      --include='think_trace_jokes_*' --include='think_trace_mathse_*' --include='think_trace_wp_stories_*' \
      --include='agents_trace_jokes_*' --include='agents_trace_mathse_*' --include='agents_trace_wp_stories_*' \
      --include='lane_first5.log' --exclude='*' $R/ ./
    TG="rb5:qwen3_14b,qwen3_14b__rb128,qwen3_14b__rb512,qwen3_14b__rb2048,qwen3_14b__rb8192,qwen3_8b,qwen3_8b__rb128,qwen3_8b__rb512,qwen3_8b__rb2048,qwen3_8b__rb8192,qwen3_4b,qwen3_4b__rb128,qwen3_4b__rb512,qwen3_4b__rb2048,qwen3_4b__rb8192"
    TG="$TG;ag5:agdraft__qwen14b,agind1__qwen14b,agind2__qwen14b,agorc2__qwen14b,agind4__qwen14b,agorc4__qwen14b,agind8__qwen14b,agorc8__qwen14b,agind16__qwen14b,agorc16__qwen14b,agref2__qwen14b,agref4__qwen14b,agref8__qwen14b"
    TG="$TG;osf5:qwen14b,llama1b,llama3b,qwen3b,gemma4b,qwen7b,llama8bi,gemma12b,gemma27b,qwen32b,llama70b,qwen72b"
    bash run_select_multi_20261118.sh "$TG" 3 cw_community jokes_community mathse_vote_score jokes_removal_v2 wp_award
    python3 scaling_readout_all_20261124.py --with-first5

These are the lane's source lists (its lines 33 to 35), in the same order: select_multi rebuilds the items from them and checks the
order against the bank file. The size readouts pick up osf5 through `sizes_readout_lib.TAGS`.

Known side effect: `check_gen.py` now lists jokes, mathse and wp_stories as INCOMPLETE and exits 1 (their Qwen 2.5 14B and Phi-4
texts are first-wave files in `rung2/`), and `smoke_ports.py` also iterates the new keys. No lane calls either.
