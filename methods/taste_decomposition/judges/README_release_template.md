---
license: llama3.1
base_model: meta-llama/Llama-3.1-8B
library_name: peft
pipeline_tag: text-classification
tags:
- lora
- reward-model
- preference-prediction
- llm-judge
datasets:
- alex2awesome/CreativePreferences
---

# CreativePreferences judges

Judges for {{N_TASKS}} preference-prediction tasks of the [CreativePreferences](https://huggingface.co/datasets/alex2awesome/CreativePreferences) corpus. Each task has an outcome that people produced (an accepted answer, an editor's pick, a moderator's removal, a funded campaign) and the judges predict it from the text. For one text the package returns four scores, all oriented so that higher means the outcome people preferred:

| score | what produces it |
|---|---|
| `v` | a model on hand-coded, checkable features of the text (length, structure, keyword counts and similar) |
| `va` | the articulated model: the same features plus criteria written in words and scored by an LLM judge (`google/gemma-4-31b-it`, one prompt per text and criterion) |
| `t` | the dense model: Llama-3.1-8B with a LoRA adapter and a scalar head, trained on text and outcome |
| `fused` | a fusion of `va` and `t`. Per task it is the best of five variants (mean percentile rank, mean logit, a logistic stack, or either score alone), chosen on held-out human rows; `fused_variant` names it |

`va` comes in two settings. `top` sends only the {{K}} most important criteria of the task to the judge, which is the cheap setting. `full` sends the task's whole bank.

## Run it

```bash
git clone https://huggingface.co/{{REPO_ID}} && cd CreativePreferences-judges
# two environments (Python 3.11): the judge step needs vLLM, the other steps need transformers + peft + scikit-learn 1.8.0
#   pip install -r requirements-judge.txt     ->  PY_JUDGE
#   pip install -r requirements-dense.txt     ->  PY_DENSE
# both base models are gated on the hub: accept the terms of google/gemma-4-31b-it and meta-llama/Llama-3.1-8B first

python judge.py list                           # the tasks
python judge.py describe --task so_bounty      # input fields, an example row, held-out AUCs, the top criteria

# score your own texts: one JSON object per line with "id" and the task's fields
PY_JUDGE=/path/to/judge-env/bin/python PY_DENSE=/path/to/dense-env/bin/python CUDA_VISIBLE_DEVICES=0 \
  bash run_judge.sh so_bounty my_texts.jsonl out_so_bounty top      # or: full
# -> out_so_bounty/scores.jsonl

# self-test: score the task's example rows and compare with the scores shipped here
bash run_judge.sh so_bounty tasks/so_bounty/examples.jsonl out_selftest top
python judge.py selftest --task so_bounty --scores out_selftest/scores.jsonl
```

Every step is a batch job that exits when it is done. The judge runs through vLLM's offline engine, so no server is started. The scores here were produced on one 183 GB card, with the judge given 45% of it (`UTIL`); its weights take 58 GB at bfloat16.

A line of `scores.jsonl` (from `tasks/so_bounty/expected.jsonl`, criteria shortened):

```json
{{EXAMPLE_LINE}}
```

`*_pct_of_humans` is the share of the task's held-out human reference rows that score at or below the text. `criteria` holds the judge's score for every criterion that was sent: 1 / 0.5 / 0 for a task's base criteria, 0 to 10 for criteria found in later discovery rounds, `null` where the judge answered not applicable. With the variant `rank_mean`, `fused` is a mean percentile and not a probability.

### The dense model alone

```python
import torch
from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

base = "meta-llama/Llama-3.1-8B"
tok = AutoTokenizer.from_pretrained(base); tok.pad_token = tok.eos_token; tok.padding_side = "left"
model = AutoModelForSequenceClassification.from_pretrained(base, num_labels=1, torch_dtype=torch.bfloat16, device_map="auto")
model.config.pad_token_id = tok.pad_token_id
model = PeftModel.from_pretrained(model, "{{REPO_ID}}", subfolder="tasks/so_bounty/dense/seed42").eval()
enc = tok(["<text rendered as the task's `text` field>"], truncation=True, max_length=1024, padding=True, return_tensors="pt").to(model.device)
with torch.no_grad():
    p = torch.sigmoid(model(**enc).logits.squeeze(-1))      # probability of label 1
```

`max_length` is `dense_max_length` in `tasks.json`. Where a task has several adapters, the dense score is the mean of their probabilities. For the tasks marked as flipped below, the preferred class is label 0 and the pipeline reports `1 - p`.

## Held-out AUC

{{TABLE}}

- **V, VA (full bank, top {{K}})**: cross-fitted on the task's held-out human rows (the dense model's evaluation and test rows), grouped 5-fold, gradient boosting, mean of 3 seeds. For "top {{K}}" the criteria are ranked again inside every training fold, so the column is not helped by the ranking having seen the test fold.
- **T, VA (full), fused**: on the task's reference rows, a subset of the held-out rows (column "reference rows"); the dense model never trained on them. The reference rows are cut in two halves 20 times (whole groups where a task has at least 8 groups). The fusion variant is chosen and fitted on one half, and the three columns are the mean AUC on the other half. These columns rest on fewer rows than the first three and are not on the same rows.
- **fusion**: the variant in use for the full bank (`fused_variant_top` in `tasks.json` gives the one for top {{K}}).
- † not in the paper's master table.
- These are this package's own numbers. The paper reports some tasks under other protocols (for example within-repository or stratified folds), so its table differs in places.

## Tasks, labels and inputs

{{LABELS}}

The fields of a task are what its judge prompt, its feature code and its dense model read. `text` is always the dense model's input; other fields are the pieces the judge prompt shows (a question and an answer, a prompt and a story, a headline and its context). `python judge.py describe --task <task>` prints an example row. `code_v3` also takes `v_exec`, 17 test-execution features of the pull request; leave it out and they count as missing.

## What is in the repository

| path | content |
|---|---|
| `tasks.json` | one row per task: outcome, label, sizes, AUCs, input fields, adapters, checks |
| `tasks/<task>/dense/<run>/` | LoRA adapter of the dense model ({{N_ADAPTERS}} adapters; rank 16, alpha 32, all attention and MLP projections, scalar head saved with the adapter) |
| `tasks/<task>/heads.joblib` | the `v`, `va` full and `va` top models: 15 gradient-boosting models each (5 folds x 3 seeds), scikit-learn 1.8.0 |
| `tasks/<task>/frame.npz`, `frame.meta.json` | the held-out human rows the heads were fitted on: feature and criterion scores, label, group, id (no text), and every criterion with the judge block that scores it |
| `tasks/<task>/metrics.json` | AUCs of the heads and the ranking of the criteria |
| `tasks/<task>/fusion.json` | the fusion variant in use, its parameters, the reference distributions behind the percentiles, and the AUC of every variant |
| `tasks/<task>/check.json` | reference rows recomputed by this pipeline against the scores stored when the paper's tables were made |
| `tasks/<task>/examples.jsonl`, `expected.jsonl` | two to four short human rows of the task and their scores, for the self-test. For `reedsy_contest` the two rows were written for this purpose and are not from the corpus |
| `repo/` | the project files the pipeline reads: the task registry, each task's judge prompt code, criteria and feature code |
| `judge.py`, `run_judge.sh` | the pipeline |

`python judge.py fit --task <task> --k 30` refits the heads from `frame.npz` (another k, or another scikit-learn version), and `python judge.py fit-fusion --task <task>` then refits the fusion from the reference rows' dense scores kept in `fusion.json`.

## Limits

- Each judge predicts one community's recorded outcome. A high score says a text resembles what that gatekeeper or audience preferred in the data, in that period.
- Removal tasks are flipped so that higher means kept. Check `scores_flipped` in `tasks.json`.
- The percentiles compare a text with human rows of the task. A text from a different population (for example model-generated text) can score outside the range the stack was fitted on.
- `fused` combines two scores. For two tasks (`peer_curation`, `peer_revealed`) the paper's best fused model is a second LoRA that reads criterion scores in its prompt; that model is not in this package.
- The dense model reads at most `dense_max_length` tokens, and the judge prompts cut long texts as each task's original scorer did.

## License

The adapters are derivatives of Llama 3.1 and are released under the Llama 3.1 Community License. The judge of record, Gemma 4, is used unmodified under its own terms. The example rows come from the CreativePreferences dataset and carry its terms.
