## Code for "Verifiable, Articulable, and Tacit Knowledge in AI"

The analysis code of the paper is spread over the directories below. Most scripts read inputs from `datasets/` and write to `outputs/` or `methods/taste_decomposition/results/`, which are not part of this repository. Several scripts contain absolute paths of the machines they ran on; adjust them before rerunning.

- `methods/taste_decomposition/`: the main V / A / VA / T pipeline. Top-level scripts compute bootstrap confidence intervals, information-in-bits readouts, noise ceilings, aggregator and nonlinearity sweeps, the robustness battery (judge swaps, soft readouts) and the audit tables.
- `methods/taste_decomposition/closure/`: criterion-mining campaigns (proposer harnesses, blind routing audits, species merging, Good-Turing missing-mass estimates, Gemma-4-31B scoring of mined criteria) and the missing-value whisker analyses.
- `methods/taste_decomposition/fusion/`: fused text-plus-criteria models, the spurious-feature audit validation, subfield-mixture tests, selection-regret analyses and the Goodhart-direction dumps.
- `methods/taste_decomposition/residual_battery/`: tests of explanations for the articulability gap (expertise, relational criteria, label shape, item-level reads, scaling of the dense model).
- `methods/taste_decomposition/rung2/`: generated-text experiments: pool generation by open and closed models, scoring by the articulated and full models, generator size, reasoning budget, agent teams and pretrained-versus-post-trained comparisons.
- `methods/taste_decomposition/measurement_validity_20261213/`: measurement-validity checks (paired bootstraps of the gaps, judge leakage, learning curves, planted-rule negative controls, capture-recapture sensitivity).
- `methods/taste_decomposition/dense_scaling_20261215/`: data-fraction and model-size sweeps of the full text model.
- `methods/taste_decomposition/metric_discovery_comparison/`: head-to-head with other criterion-discovery systems (HypotheSAEs, HypoGeniC, ExperiGen, RL-XAR-style rubrics) on shared inputs.
- `methods/taste_decomposition/judges/`: package that scores new texts with each task's V, VA, dense and fused models.
- `methods/taste_decomposition/{sae_pilot,nuisance_probes,code_competitions}/`: SAE feature pilot, nonlinear nuisance probes, and the competition editorial-approach task.
- `methods/vexec/`: deterministic executable checks (V-exec) per domain: code, math (LaTeX identities, Lean), notice-and-comment, patents, peer review, press releases (including BLS, Census, SEC EDGAR and Wikidata lookups), fiction and humor.
- `methods/dense/`: scoring of trained dense (LoRA) models on any base model.
- `datasets/`: per-task builders and judge-scoring scripts for tasks added to the paper (competitions, Reedsy, r/WritingPrompts awards and removals, Law Stack Exchange, patents, best-paper awards), the Stack Overflow judge-robustness runs and the external-benchmark preparation.
- `figures/paper3_nature_goodhart/`, `figures/paper3_figure1/`, `figures/paper3_slides/`: figure scripts for the generated-text analyses, Figure 1 boxplots and slide plots.
- `latex/paper-3__articulation-gaps-vat-nature/figures/`: scripts that draw the paper's figures and Table 1.
- `scripts/tools/`: lane scripts for the judge-family and dense-family robustness runs and a bundle builder for the code task.

Models are run as offline vLLM batch jobs; LLM judge scores come from `google/gemma-4-31b-it` unless a script states otherwise.
