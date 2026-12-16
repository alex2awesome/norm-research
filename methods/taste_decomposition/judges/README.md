# Judges: score new texts with a task's V, A, dense and fused models

Built 2026-12-10. One pipeline, `judge.py`, scores arbitrary new texts with the judges of a task and is also what ships as the runnable
package on Hugging Face (`alex2awesome/CreativePreferences-judges`, private until it is opened).

For a text and a task it returns, all oriented so that higher = the preferred class:

| score | source |
|---|---|
| `v` | model on the task's hand-coded features |
| `va` | articulated model: features + criteria scored by the judge of record (Gemma-4-31B, vLLM offline). `top` = the 20 most important criteria only; `full` = the whole bank |
| `t` | dense model (Llama-3.1-8B LoRA reward model; mean over seeds where there are several) |
| `fused` | fusion of `va` and `t`: per task the best of five variants (mean percentile rank, mean logit, logistic stack, either parent), chosen on one half of the reference rows and reported on the other (the project's rule for the fused column); `fused_variant` names it |

Nothing about a task is retyped: prompts, parsers, V feature code, frames and adapter paths come from the generated-text pipeline's
registry (`rung2/pools_ext/tasks2.py`, `score_bank_ext.py`, `select_ext.py`). The articulated model is `select_ext.py`'s recipe
(grouped 5-fold, gradient boosting, grid picked on inner grouped folds, seeds 0-2); a new text gets the mean of the 15 models.

## Tasks

35: the 30 registry tasks of the second wave and the five first-wave tasks (`hashtagwars_verdict`, `aops_curation`, `press_verdict`,
`peer_verdict`, `nc_responded`). `task_names.json` maps each key to its name and label meaning in the dataset release.

## Steps (sk3)

```bash
cd methods/taste_decomposition/judges
bash run_all_export.sh                 # CPU: frames/, refs/ (held-out frame, criteria, reference rows). Wigleaf needs JUDGE_PY=envs/gemma4/bin/python
JOBS=6 THREADS=6 bash run_all_fit.sh   # CPU: heads/ (v, va_full, va_top; criterion ranking; nested estimate for top-k)
bash run_refs_gpu.sh <card>            # GPU: dense model on the reference rows -> refs_dense/
bash run_validate_gpu_20261210.sh <card>   # GPU: judge check on reference rows, fit-fusion, example rows scored end to end
python summary.py                      # one line per task: AUCs and checks

# score new texts (one JSON object per line: "id" + the task's fields; see `judge.py describe --task T`)
bash run_judge.sh <card> <task> <input.jsonl> <out_dir> [top|full]      # -> <out_dir>/scores.jsonl
```

## Package

```bash
python stage_release.py --out /lfs/skampere3/0/alexspan/judges_pkg_stage/CreativePreferences-judges   # adapters hard-linked; repo/ = files a traced run read
bash run_pkg_test_20261210.sh <card> <that dir>      # the package on its own: self-test of every task, driver, no read under the project tree
ssh sk3 'read -r HF_TOKEN; export HF_TOKEN; ... python upload_release.py --folder <that dir>' < ~/.cache/huggingface/token
```

The package holds no reference texts. It holds four short human example rows per task (from the public dataset) for the self-test,
except for `reedsy_contest`. `patent_outcome` is not staged (the task is withdrawn in the paper).

## Notes

- Two environments: the judge step runs in `envs/gemma4` (vLLM 0.23), every other step in `envs/ai_usage` (transformers 4.57, peft,
  scikit-learn 1.8.0). `heads/*.joblib` are scikit-learn pickles of that version; `judge.py fit` refits them from `frames/*.npz`.
- The dense scorer reads the tokenizer from the base model, so an adapter directory needs only its two adapter files.
- AUC columns: V and VA are cross-fitted on the whole held-out frame; T and fused are on the reference rows (150 to 2,248 per task, 400
  for most). The paper's table uses other protocols for some tasks, so the numbers differ in places.
- A plain logistic stack cross-validated on the reference rows fell below both of its inputs on several tasks (code_v3: inputs .72 and .68,
  stack .65; Kindle Scout has 3 groups among 113 rows). Hence the select-then-report rule in `fit-fusion`.
- For two tasks the paper's best fused model is a second LoRA with criterion scores in its prompt (`fusion/dense_data/v3grid_peer_curation`,
  `v3grid_peer_revealed`). It is not in the pipeline.
- sk3's project copy can lag the laptop's. Found here: sk3 had no `results/press_verdict_A_gemma_base.npz` and no `PRESS_A_CACHE` override, so
  the press frame exported there carried the pre-September base scores. The press frame is exported on the laptop. `check` is what caught it.
