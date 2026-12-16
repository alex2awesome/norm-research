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

Judges for 34 preference-prediction tasks of the [CreativePreferences](https://huggingface.co/datasets/alex2awesome/CreativePreferences) corpus. Each task has an outcome that people produced (an accepted answer, an editor's pick, a moderator's removal, a funded campaign) and the judges predict it from the text. For one text the package returns four scores, all oriented so that higher means the outcome people preferred:

| score | what produces it |
|---|---|
| `v` | a model on hand-coded, checkable features of the text (length, structure, keyword counts and similar) |
| `va` | the articulated model: the same features plus criteria written in words and scored by an LLM judge (`google/gemma-4-31b-it`, one prompt per text and criterion) |
| `t` | the dense model: Llama-3.1-8B with a LoRA adapter and a scalar head, trained on text and outcome |
| `fused` | a fusion of `va` and `t`. Per task it is the best of five variants (mean percentile rank, mean logit, a logistic stack, or either score alone), chosen on held-out human rows; `fused_variant` names it |

`va` comes in two settings. `top` sends only the 20 most important criteria of the task to the judge, which is the cheap setting. `full` sends the task's whole bank.

## Run it

```bash
git clone https://huggingface.co/alex2awesome/CreativePreferences-judges && cd CreativePreferences-judges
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
{"id": "a1", "task": "so_bounty", "mode": "top", "v": 0.16854, "va": 0.18265, "t": 0.1748, "fused": 0.1748, "fused_pct_of_humans": 0.3475, "va_pct_of_humans": 0.4475, "t_pct_of_humans": 0.3475, "fused_variant": "t", "criteria": {"Engages the asker's actual code": null, "Solves the precise operation asked": 1.0, "Mechanism behind the fix explained": 1.0}}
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
model = PeftModel.from_pretrained(model, "alex2awesome/CreativePreferences-judges", subfolder="tasks/so_bounty/dense/seed42").eval()
enc = tok(["<text rendered as the task's `text` field>"], truncation=True, max_length=1024, padding=True, return_tensors="pt").to(model.device)
with torch.no_grad():
    p = torch.sigmoid(model(**enc).logits.squeeze(-1))      # probability of label 1
```

`max_length` is `dense_max_length` in `tasks.json`. Where a task has several adapters, the dense score is the mean of their probabilities. For the tasks marked as flipped below, the preferred class is label 0 and the pipeline reports `1 - p`.

## Held-out AUC

| task | field | outcome | held-out rows | V | VA, full bank | VA, top 20 | reference rows | T | VA, full | fused, full | fused, top 20 | fusion |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `code_v3` | Coding | GitHub PR merged | 11,452 | .646 | .707 | .702 | 400 | .667 | .710 | .706 | .714 | logit_mean |
| `compet_editorial` | Coding | Competition editorial-approach | 999 | .726 | .716 | .718 | 400 | .682 | .709 | .724 | .722 | logit_mean |
| `so_accepted` | Coding | Stack Overflow accepted answer | 2,440 | .627 | .724 | .711 | 400 | .739 | .743 | .770 | .763 | logit_mean |
| `so_bounty` | Coding | Stack Overflow bounty award | 4,698 | .738 | .783 | .777 | 400 | .756 | .714 | .748 | .750 | t |
| `so_votes` | Coding | Stack Overflow answer votes | 2,440 | .617 | .705 | .699 | 400 | .749 | .701 | .747 | .748 | stack |
| `aops_curation` | Math | AoPS editorial approach | 5,202 | .711 | .774 | .771 | 1390 | .815 | .819 | .836 | .835 | rank_mean |
| `mathse_accepted_verdict` | Math | Math.SE accepted answer | 2,600 | .535 | .587 | .588 | 400 | .677 | .593 | .675 | .676 | t |
| `mathse_bounty` | Math | Math.SE bounty award | 4,795 | .689 | .724 | .720 | 400 | .742 | .695 | .735 | .738 | t |
| `mathse_vote_score` | Math | Math.SE answer votes | 2,326 | .566 | .631 | .628 | 400 | .631 | .643 | .652 | .663 | rank_mean |
| `law_se` | Law & policy | Law SE answer votes † | 3,606 | .550 | .688 | .688 | 400 | .629 | .683 | .678 | .676 | stack |
| `nc_agree` | Law & policy | N&C: agency agreed † | 1,009 | .548 | .548 | .542 | 400 | .614 | .578 | .602 | .604 | logit_mean |
| `nc_cosign` | Law & policy | N&C co-signing † | 9,520 | .724 | .756 | .744 | 1903 | .821 | .763 | .805 | .811 | logit_mean |
| `nc_outcome` | Law & policy | N&C: rule change made | 1,417 | .591 | .633 | .621 | 400 | .600 | .628 | .630 | .617 | rank_mean |
| `nc_responded` | Law & policy | N&C: received response | 1,904 | .756 | .801 | .791 | 150 | .791 | .715 | .783 | .781 | logit_mean |
| `peer_bestpaper` | Academia | Best-paper awards † | 4,440 | .596 | .670 | .663 | 2248 | .813 | .709 | .812 | .811 | t |
| `peer_curation` | Academia | Spotlight/oral pick | 1,571 | .537 | .530 | .544 | 400 | .530 | .506 | .512 | .517 | t |
| `peer_revealed` | Academia | Citation percentile | 478 | .610 | .735 | .732 | 400 | .869 | .738 | .867 | .867 | logit_mean |
| `peer_verdict` | Academia | ICLR accept/reject | 1,244 | .589 | .671 | .672 | 150 | .811 | .755 | .823 | .816 | logit_mean |
| `bbc_mostread` | Journalism | BBC most-read | 10,147 | .672 | .760 | .757 | 400 | .834 | .757 | .831 | .828 | logit_mean |
| `homepage_curation_storygrouped` | Journalism | Homepage placement | 2,631 | .567 | .656 | .654 | 400 | .764 | .689 | .760 | .761 | t |
| `journalism_tweets` | Journalism | Tweet engagement | 6,328 | .535 | .585 | .585 | 400 | .611 | .563 | .600 | .600 | logit_mean |
| `press_verdict` | Journalism | Editorial pickup (press releases) | 605 | .655 | .667 | .654 | 150 | .774 | .635 | .768 | .767 | t |
| `chandra_cw_v2` | Fiction | Macro-norm removals (4 long-form subs) | 12,983 | .539 | .585 | .574 | 400 | .873 | .552 | .872 | .872 | t |
| `cw_community` | Fiction | Story upvotes (WritingPrompts) | 7,008 | .616 | .675 | .662 | 400 | .795 | .694 | .802 | .802 | logit_mean |
| `cw_wigleaf_curation` | Fiction | Wigleaf Top 50 | 322 | .523 | .551 | .552 | 322 | .645 | .545 | .633 | .627 | logit_mean |
| `kindle_scout` | Fiction | Kindle Scout publisher accept | 726 | .611 | .723 | .714 | 113 | .715 | .793 | .795 | .786 | logit_mean |
| `reedsy_contest` | Fiction | Reedsy winner/shortlist † | 6,484 | .726 | .843 | .842 | 400 | .826 | .832 | .833 | .836 | rank_mean |
| `rr_community` | Fiction | RoyalRoad follower count | 739 | .600 | .622 | .616 | 400 | .672 | .618 | .679 | .687 | rank_mean |
| `wp_award` | Fiction | Reddit awards / best-of (WP) † | 1,501 | .660 | .692 | .694 | 400 | .641 | .701 | .696 | .698 | va |
| `chandra_humor_v2` | Humor | Macro-norm removals (5 humor subs) | 14,690 | .544 | .704 | .697 | 400 | .828 | .668 | .827 | .828 | t |
| `hashtagwars_verdict` | Humor | #HashtagWars staff picks | 924 | .492 | .539 | .505 | 924 | .692 | .544 | .690 | .691 | t |
| `jokes_community` | Humor | Joke upvotes | 3,163 | .615 | .726 | .721 | 400 | .743 | .731 | .754 | .753 | logit_mean |
| `jokes_removal_v2` | Humor | r/Jokes moderator removal | 3,562 | .867 | .895 | .899 | 400 | .902 | .898 | .914 | .918 | rank_mean |
| `si_v2` | Humor | Style Invitational tiers | 1,607 | .568 | .591 | .579 | 400 | .670 | .656 | .685 | .671 | logit_mean |

- **V, VA (full bank, top 20)**: cross-fitted on the task's held-out human rows (the dense model's evaluation and test rows), grouped 5-fold, gradient boosting, mean of 3 seeds. For "top 20" the criteria are ranked again inside every training fold, so the column is not helped by the ranking having seen the test fold.
- **T, VA (full), fused**: on the task's reference rows, a subset of the held-out rows (column "reference rows"); the dense model never trained on them. The reference rows are cut in two halves 20 times (whole groups where a task has at least 8 groups). The fusion variant is chosen and fitted on one half, and the three columns are the mean AUC on the other half. These columns rest on fewer rows than the first three and are not on the same rows.
- **fusion**: the variant in use for the full bank (`fused_variant_top` in `tasks.json` gives the one for top 20).
- † not in the paper's master table.
- These are this package's own numbers. The paper reports some tasks under other protocols (for example within-repository or stratified folds), so its table differs in places.

## Tasks, labels and inputs

| task | label (1 / 0) | input fields |
|---|---|---|
| `code_v3` | 1 = pull request merged; 0 = closed without merge | `text`, `n_review_comments`, `v_exec` |
| `compet_editorial` | 1 = the submitted solution realizes the same core algorithmic idea as the problem's editorial solution (LLM-judge label); 0 = a different approach | `text`, `language` |
| `so_accepted` | 1 = the answer the asker marked accepted; 0 = another answer to the same question | `question`, `tags`, `q_body`, `answer`, `text`, `mquestion`, `mtags`, `mq_body`, `manswer` |
| `so_bounty` | 1 = the answer the bounty poster manually awarded the bounty to; 0 = another answer on the same bountied question | `question`, `tags`, `q_body`, `answer`, `text`, `mquestion`, `manswer` |
| `so_votes` | 1 = net vote score strictly above the median answer score on its question; 0 = strictly below (ties dropped) | `question`, `tags`, `q_body`, `answer`, `text`, `mquestion`, `mtags`, `mq_body`, `manswer` |
| `aops_curation` | 1 = the forum solution takes substantially the same approach as one of the problem's AoPS-wiki reference solutions (LLM-judge label); 0 = a different approach | `statement`, `body` |
| `mathse_accepted_verdict` | 1 = the asker's accepted answer; 0 = a non-accepted answer on the same question | `text`, `mtext`, `question`, `answer` |
| `mathse_bounty` | 1 = the answer awarded the bounty; 0 = another answer on the same bountied question | `text`, `question`, `answer`, `mquestion`, `manswer` |
| `mathse_vote_score` | full file: 1 = accepted and net score >= 3, 0 = net score <= 0 (middle dropped); scored config: 1 = score above the question's median answer score, 0 = below | `text`, `title`, `body` |
| `law_se` | 1 = answer accepted by the asker and net score >= 3; 0 = not accepted and net score <= 1 (middle dropped; question-disjoint) | `question`, `tags`, `q_body`, `answer`, `text` |
| `nc_agree` | 1 = the agency agreed with the comment; 0 = the agency disagreed (registry: rung2/pools_ext/t2_lawacad.py) | `text` |
| `nc_cosign` | 1 = at least one other submitter filed the identical comment text in the same docket (cosign_count >= 2); 0 = single copy | `text` |
| `nc_outcome` | 1 = the agency's responses to this comment say a rule change was made; 0 = responses say no change | `text` |
| `nc_responded` | 1 = the agency's final-rule response-to-comments addresses this comment; 0 = no matched response | `text` |
| `peer_bestpaper` | 1 = best-paper award at the venue-year; 0 = main-track paper at the same venue-year without an award | `text` |
| `peer_curation` | 1 = accepted paper promoted to oral or spotlight; 0 = accepted as poster | `text` |
| `peer_revealed` | 1 = top quartile of citations within ICLR venue-year; 0 = bottom quartile; null = middle half (unlabeled, retained) | `text` |
| `peer_verdict` | 1 = accepted (any tier); 0 = rejected | `text` |
| `bbc_mostread` | 1 = headline in the BBC News homepage Most Read module (top 10) on that capture; 0 = another headline on the same capture | `text`, `headline` |
| `homepage_curation_storygrouped` | 1 = article placed in the top half of the above-the-fold zone of the homepage capture; 0 = bottom half of that zone | `text`, `headline`, `context` |
| `journalism_tweets` | 1 = the article's summed tweet likes (over up to 100 retrieved tweets sharing its URL) are above the median of its outlet-day group; 0 = below | `text`, `headline` |
| `press_verdict` | 1 = the release was covered by at least three distinct tracked news outlets; 0 = fewer (pickup_any_outlet = covered by at least one) | `text` |
| `chandra_cw_v2` | 1 = comment removed by the subreddit's moderators (Chandrasekharan et al. removal log); 0 = kept comment from the same subreddit and window **Scores are flipped: higher = not removed.** | `text` |
| `cw_community` | 1 = story comment reached at least 10 net upvotes; 0 = below (balanced within length buckets) | `prompt`, `story`, `text` |
| `cw_wigleaf_curation` | 1 = story in that year's Wigleaf Top 50 (guest editor's pick); 0 = on the same year's longlist but not promoted | `text` |
| `kindle_scout` | 1 = campaign accepted for publication by Kindle Press; 0 = not selected | `text` |
| `reedsy_contest` | 1 = story badged as the contest winner or shortlisted by Reedsy's judges; 0 = published entry without a badge | `text`, `prompt`, `story` |
| `rr_community` | full file: no binary label (followers is the raw signal); scored config: 1 = followers above the median of the serial's (genre x year) stratum, 0 = below | `text` |
| `wp_award` | 1 = story received Reddit gold or an award, or was picked for r/bestofWritingPrompts (all rows; the unawarded pool is the story-upvotes config) | `prompt`, `story`, `text` |
| `chandra_humor_v2` | 1 = comment removed by the subreddit's moderators (Chandrasekharan et al. removal log); 0 = kept comment from the same subreddit and window **Scores are flipped: higher = not removed.** | `text` |
| `hashtagwars_verdict` | 1 = tweet chosen by the show's staff for the episode's top-10 (tier 1) or as the winner (tier 2); 0 = not chosen | `contest`, `body` |
| `jokes_community` | 1 = top quartile by net score within its (length bin x format x topic) cell; 0 = bottom quartile (middle half dropped) | `text`, `title`, `body` |
| `jokes_removal_v2` | 1 = post removed by r/Jokes moderators (pre-removal text recovered from the Wayback Machine); 0 = kept post from the same months **Scores are flipped: higher = not removed.** | `text` |
| `si_v2` | 1 = entry placed in the top tier (winner or runner-up); 0 = honorable mention | `text`, `entry_text`, `contest_prompt` |

The fields of a task are what its judge prompt, its feature code and its dense model read. `text` is always the dense model's input; other fields are the pieces the judge prompt shows (a question and an answer, a prompt and a story, a headline and its context). `python judge.py describe --task <task>` prints an example row. `code_v3` also takes `v_exec`, 17 test-execution features of the pull request; leave it out and they count as missing.

## What is in the repository

| path | content |
|---|---|
| `tasks.json` | one row per task: outcome, label, sizes, AUCs, input fields, adapters, checks |
| `tasks/<task>/dense/<run>/` | LoRA adapter of the dense model (42 adapters; rank 16, alpha 32, all attention and MLP projections, scalar head saved with the adapter) |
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
