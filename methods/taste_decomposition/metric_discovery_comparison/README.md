# Metric-discovery comparison (scaffold)

Plan of record: `notes/2026-09-22__metric-discovery-comparison-audit-and-plan.md` (audit + prereg §4).
Nothing is run yet. Status 2026-09-22: scaffold only.

## Contract every adapter must satisfy
One adapter per baseline, each writing `out/<system>/<cell>/criteria.jsonl`, one JSON object per
line with exactly:

    {"name": "<short criterion name>", "description": "<one scoreable sentence>", "source": "<system>"}

Nothing else is allowed to differ between systems. In particular:
* the adapter sees ONLY the cell's training-group rows (`split == train`), never eval/test;
* the adapter does NOT score items — scoring is done afterwards by the shared judge pass, so that
  discovery quality is isolated from scoring and aggregation (plan §4.1 step 3);
* the adapter records its own compute cost (LLM calls, tokens, wall-clock) in `out/<system>/<cell>/cost.json`.

## Adapters to write (plan §4.5)
| file | system | notes |
|---|---|---|
| `adapt_hypogenic.py` | HypoGeniC | `pip install hypogenic`; hypotheses -> name/description |
| `adapt_hypothesaes.py` | HypotheSAEs | needs text embeddings; record the encoder |
| `adapt_nlparam.py` | NLParam | classification variant; predicates are the parameters |
| `adapt_d5.py` | D5 | proposer+validator; needs a corpus PAIR, so split by label |
| `adapt_experigen.py` | ExperiGen | no code located; reimplementation must be labelled as such |
| `adapt_ours.py` | ours | emit the paper's audited bank in the same format |

## Then (shared, not per-system)
`score_banks.py`  -> judge of record + our item view + four-token readout over every criteria.jsonl
`readout.py`      -> frozen stack; per-system AUC, unions, marginal contributions, ExperiGen's
                     significant-coefficient count, compute table
`bound_union.py`  -> Good--Turing missing-mass bound over the union, treating each system as a proposer

Cells: jokes_community, cw_community, bbc_mostread, so_accepted.

## 2026-09-22 update: plan of record moved
Full implementation plan (top-4 selection, 27-cell inventory across all 7 domains, matched Qwen3-32B arm,
unsteered-ours ablation, per-system adapter settings quoted from the papers, compute budget, prereg):
`notes/2026-09-22__metric-discovery-headtohead-implementation-plan.md`. Adapter files to write, in order:
`adapt_hypogenic.py`, `adapt_hypothesaes.py`, `adapt_nlparam.py`, `adapt_experigen.py` (reimplementation),
`adapt_ours.py`, then shared `normalize_criteria.py`, `score_banks.py`, `readout.py`, `bound_union.py`.
Phase 0 = fidelity checks on each baseline's own public data before any of our cells.
