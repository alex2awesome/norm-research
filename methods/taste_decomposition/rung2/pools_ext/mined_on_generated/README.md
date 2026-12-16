# Criteria mined on generated drafts (2026-11-19)

Kept apart from every other criteria bank on purpose. Nothing in this folder is registered in `score_bank_ext.py`, in a task's
articulated model, or in `closure/`; nothing here enters a number of the paper unless that is decided separately.

**What they are.** New criteria proposed by GPT-5.6 Luna (Codex client) from pairs of GENERATED drafts of one prompt that score about the same
on a task's existing criteria and that the full (dense) model scores very differently. The target of the mining is the full model's
score on generated text, not a human outcome. The question: how much of the full model's ranking of generated drafts can be written
down as criteria at all, and does that share stop growing as criteria are added?

**Layout**
- `build_mining_inputs.py`   pairs and proposer prompts per task and round -> `round<r>/jobs_propose.jsonl`, `round<r>/pairs_<task>.json`
- `collect_proposals.py`     proposer replies -> `round<r>/criteria_<task>.json`
- `score_new_criteria.py`    Gemma 4 31B judge (offline batch), each task's own base-criteria prompt -> `round<r>/scores_<task>.npz`
- `eval_new_criteria.py`     held-out prompts: existing criteria against existing + new -> `../../../results/goodhart_v2/mined_on_generated_eval.json`

**Split.** Prompts are assigned to five folds by a hash of the prompt id. Pairs shown to the proposer come from folds 0 to 2 only;
every readout is on folds 3 and 4.

**Drafts.** Document-prompt drafts of four pretrained / post-trained pairs (Llama 3.1 8B, Qwen 2.5 14B, Gemma 3 27B, OLMo 3 32B), nine tasks.
