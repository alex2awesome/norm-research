"""Standalone record of the REG/REMOTE_ONLY/HOLD edits made to export_inputs.py on sk3,
2026-09-22, to cover five more tasks with a missing-value bound for the metric-discovery
head-to-head.  These lines are already live in export_inputs.py -- this file is just a
paper trail (and a copy-pasteable diff if export_inputs.py is ever reverted).

Ran (from methods/taste_decomposition/metric_discovery_comparison, sk3
envs/vllm_latest python3): `python3 export_inputs.py cw_community hashtagwars_verdict
aops_curation press_verdict bbc_mostread`.  All five: status OK, n_exported ~1960-1982,
view_match 1.0 (press_verdict: not computable -- see note below), dropE non-zero
wherever the chosen population actually contains E rows.

No GPU touched, no running process touched, no file under out/inputs/ for the other 16
tasks (jokes_community, so_accepted, so_votes, so_bounty, mathse_*, si_v2, rr_community,
nc_*, peer_*) was written -- export_inputs.py was invoked with only these five task names,
so only these five task's .jsonl/.meta.json were written.  Two housekeeping notes:
  - out/inputs_manifest.json is aggregate/derived; the run above regenerated it from only
    these five tasks' meta.json, silently dropping the other 15.  Rebuilt it afterwards
    (from every out/inputs/*.meta.json on disk) so it again lists all 20 known tasks
    (the 15 untouched originals + press_verdict fixed + the 4 new ones); no per-task
    .jsonl/.meta.json content was touched to do this, only the summary index.
  - export_inputs.py itself, and the pre-existing out/inputs/press_verdict.{jsonl,meta.json},
    were backed up before any edit/overwrite:
      export_inputs.py.bak_pre_sk3_20260922
      out/inputs/press_verdict.jsonl.bak_pre_sk3_20260922
      out/inputs/press_verdict.meta.json.bak_pre_sk3_20260922

REG additions/edits (paste into export_inputs.py's REG dict; press_verdict REPLACES the
existing line, the other four are new):

REG_EDITS = {
    # REPLACES the old line ("datasets/press-releases/press_release_modeling_dataset.csv.gz",
    # "press_release_id", "press_release_company", ...), which was on HOLD: that population's
    # raw text carries site-navigation boilerplate the frame's item view strips
    # (item_view_match_rate was .02).  dense_standard_k3/split/train.csv is built by
    # datasets/press-releases/build_dense_standard_k3.py from the SAME 2,956-row k>=3
    # population, in the SAME loop, through the SAME clean_text() call, as
    # dense_standard_k3/split/{eval,test}.csv -- which the frame's own text_source field
    # names verbatim.  train/eval/test are disjoint by COMPANY (group), which is why
    # population<->frame id overlap is exactly 0 (verified: eval.csv row_id/group are
    # 288/288 and test.csv 317/317 IN the frame; train.csv is 0/2351, by construction, not
    # by mistake) -- so item_view_match_rate comes back None (no shared id to check against),
    # not a real WARN.  Confidence in the match rests on the shared construction, not on the
    # (unavailable) overlap check.
    "press_verdict":          ("datasets/press-releases/dense_standard_k3/split/train.csv", "row_id", "group", "judgement", "text", None, ("picked up by a news outlet", "not picked up")),

    # cw_community (story upvotes).  Frame population is
    # methods/taste_decomposition/closure/cw_community/cw_honest_population.csv, "ALL rows
    # dense_split in {eval,test}" -- so it carries NO train rows itself; every population
    # file directly under closure/cw_community/ turned out to be the same eval/test-only cut
    # (cw_population_with_splits.csv included -- its extra "split" col is an internal
    # fit_mine/monitor mining split, not train/eval/test).  Train rows: sk3
    # datasets/creative-writing/writingprompts_modeling_clean.csv.gz (cols: text, judgement,
    # prompt_id; text already rendered "PROMPT: ...\n\nSTORY: ...", matching the frame's
    # text_source exactly), n=96,080, no unique per-row id.  The frame's row ids are
    # f"{prompt_id}_{sha1(text)[:10]}" (methods/taste_decomposition/closure/cw_community/
    # closure_lib_cw.py docstring, confirmed against datasets/creative-writing/
    # rebuild_writingprompts_clean.py's own prompt_id = md5(prompt)[:16]).  Reproduced that
    # id on every row and wrote a derived population file with a real "id" column so REG
    # can point straight at it (no FRAME_KEY needed -- the id IS the frame's id space):
    # methods/taste_decomposition/metric_discovery_comparison/derived_populations/
    # cw_community_population.csv.gz (id, group[=prompt_id], text, y[=judgement]; built by
    # /tmp/build_derived.py on sk3, 0 duplicate ids).  7,008/7,008 frame ids reproduced
    # (100%), item_view_match_rate 1.0.
    "cw_community":           ("methods/taste_decomposition/metric_discovery_comparison/derived_populations/cw_community_population.csv.gz", "id", "group", "y", "text", None, ("upvoted", "not upvoted")),

    # hashtagwars_verdict (@midnight HashtagWars).  Frame population = "dense-held-out rows
    # (dense_split in {eval,test})" built by methods/taste_decomposition/closure/maps_hw_si/
    # cells.py::_load_hw(), which itself streams every *.tsv under datasets/humor/
    # hashtagwars/{train_data,trial_data,gold_labels} (SemEval-2017 Task 6 format: tweet_id,
    # tweet_text, label in {0,1,2}), building id = sha1(f"{hashtag}\\0{tid}\\0{text}"),
    # group = hashtag, text = f'CONTEST HASHTAG: #{hashtag}\\n\\nTWEET: "{text}"',
    # y = top10_or_winner = 1 if label in {1,2} else 0.  Reproduced that exact recipe over
    # all three source dirs (12,734 rows, 112 hashtag contests total; frame uses only 8 of
    # them) and wrote methods/taste_decomposition/metric_discovery_comparison/
    # derived_populations/hashtagwars_verdict_population.csv.gz (id, group, text, y; 0
    # duplicate ids).  924/924 frame ids reproduced (100%, all from the train_data dir --
    # gold_labels/trial_data never intersect the frame), item_view_match_rate 1.0.
    "hashtagwars_verdict":    ("methods/taste_decomposition/metric_discovery_comparison/derived_populations/hashtagwars_verdict_population.csv.gz", "id", "group", "y", "text", None, ("picked as a top-10 or winning entry", "not picked")),

    # aops_curation (AoPS editorial-approach match).  The LOCAL population
    # (datasets/math/aops/va/population.csv.gz, n=5,202) IS the frame's own E population
    # (dense-held-out rows only -- confirmed against population_manifest.json: "source":
    # "runs/aops_same_approach_dense_llama8b/split_full (eval + test)").  A perfectly
    # E-disjoint train population exists at runs/aops_same_approach_dense_llama8b/
    # split_full/train.csv (n=22,725; its own eval.csv/test.csv are 100% frame-id-matched,
    # train.csv 0% by construction) but it has no row_id column (would need
    # sha1(f"{problem}|{body}")[:20] reconstructed from parsing "Solution: " back out of
    # text) -- more engineering than needed.  Used the simpler, already-tabular
    # datasets/math/aops/va/dense_standard/split/train.csv instead: cols text/judgement/
    # group/row_id, text ALREADY rendered "Problem: {statement}\\n\\nSolution: {body}", and
    # row_id already lives in the frame's id space (same sha1(problem|body)[:20] scheme --
    # 1,933/10,457 rows directly coincide with frame E rows, which the exporter's own
    # group-leakage filter removes generically; no FRAME_KEY needed).  This IS a different,
    # overlapping upstream split (RM-bank training data, not split_full), so it is a lower
    # rate of frame-id reproduction than the other four tasks here, but the leakage rule
    # covers it exactly as designed. class_names from datasets/math/aops/va/
    # population_manifest.json's y_definition.
    "aops_curation":          ("datasets/math/aops/va/dense_standard/split/train.csv", "row_id", "group", "judgement", "text", None, ("takes the same approach as the editorial solution", "a different approach")),

    # bbc_mostread (BBC most-read).  sk3-only: datasets/bbc-mostread/va/population.csv.gz,
    # n=50,761, already carries id/group/text/judgement/split columns exactly matching the
    # frame's own construction (row_id in frame ids: 10,147/10,147 = 100% of the frame
    # reproduced; TRAIN rows' groups (capture days) never overlap the frame's days -- 0/40,614
    # -- so this is a clean split, not a coincidence).  class_names from
    # datasets/bbc-mostread/va/population_manifest.json's y_definition.  NOTE:
    # fusion/t0_rows/bbc_mostread.texts.jsonl.gz keys its lines "uid": "<seq>|<id>" instead
    # of the "id" key every other frame uses (it's a post-hoc cell, "no vat_fullgrid entry"
    # per its own meta.json) -- export_inputs.py's frame_rows() crashed on this
    # (KeyError: 'id') until patched to fall back to uid.split("|")[-1]; that patch is
    # read-only w.r.t. every other task's frame and does not touch any REG entry or the
    # leakage logic.
    "bbc_mostread":           ("datasets/bbc-mostread/va/population.csv.gz", "row_id", "group", "judgement", "text", "split", ("in the most-read module", "elsewhere on the page")),
}

# REMOTE_ONLY: cw_community, hashtagwars_verdict, aops_curation entries removed (now in REG
# above); code_v3 (the 59k PR modeling corpus) is untouched -- out of scope for this pass.
# HOLD: press_verdict entry removed (fixed above).
"""
