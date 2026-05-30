# LLM Creativity under Sampling Parameters — Master's Thesis Data & Code

This repository contains all data, analysis scripts and figures for my master's
thesis. The files were uploaded without folder structure, so this README is the
orientation map: it explains what the project is, how the files relate to each
other, and where to look for what.

## What this project studies

The study measures the **creativity of a Large Language Model** on the
**Alternative Uses Test (AUT)** — "name unusual uses for an everyday object"
(here the object *Egg*). The model is run under three **prompting conditions**:

- **Zero-Shot** — task only, no example
- **One-Shot** — task plus one example
- **Few-Shot** — task plus several examples

Each condition is swept across three **sampling parameters**:

- **Temperature**, **Top-P**, **Top-K**

For every parameter combination the model's responses are scored on four
creativity measures:

- **Usefulness** — how practical the proposed use is
- **Originality** — how novel/uncommon the use is
- **Flexibility** — how many distinct semantic categories are covered
- **Num_Clusters** — number of semantic clusters (computed from sentence
  embeddings + clustering)

Two further analyses sit on top:

- **Anchoring bias** — does providing examples (one-/few-shot) pull the model's
  answers toward those examples, relative to zero-shot?
- **Failure rates** — how often a run fails completely or partially (e.g. invalid
  or empty output) as a function of the sampling parameters.

## Method in one paragraph

`experiment.py` queries the model, embeds each response with a sentence
transformer (`all-MiniLM-L6-v2`), computes pairwise cosine similarities and
clusters the answers. Usefulness and originality are rated by separate "judge"
models (Claude, Gemini, GPT); inter-rater agreement is checked with the ICC.
Per-condition results are merged into one dataset, then tested with
non-parametric statistics (Shapiro-Wilk → Kruskal-Wallis → Dunn's post-hoc) and
OLS / Mann-Whitney for the bias analysis.

## How to read the files

Filenames follow consistent conventions. Once you know them, you can locate any
file:

- **Condition prefix**: `zero-shot_` / `one-shot_` / `few-shot_`
- **Measure**: `_usefulness`, `_originality`, `_flexibility`, `_results_structured`
- **Judge model**: `_claude`, `_gemini`, `_gpt`
- **Aggregation stage**: `_final_result` (final per condition),
  `merged_final_results` (everything combined), `*_alle` (all judges combined)
- **Plots** start with `plot_` (the script) and end in `.png` (the figure)

### Start here (the final, thesis-relevant results)

- `merged_final_results.csv` — the master dataset: one row per parameter
  combination with usefulness, originality and cluster counts for all three
  conditions side by side.
- `zero_shot_final_result.csv`, `one_shot_final_result.csv`,
  `few_shot_final_result.csv` — final scored results per condition.
- `mean_composite_by_parameter.csv` + `mean_composite_by_parameter.png` —
  average performance per sampling parameter.
- `sweet_spot_full_results.csv` + `sweet_spot_top10_*.csv` — best-performing
  parameter settings ("sweet spots") per condition.
- `boxplot_by_condition.png` — distribution of scores across the three conditions.

### Statistics

- `descriptive_statistics.csv` / `.py` — means, SDs, etc.
- `shapiro_wilk_results.csv` / `.txt` — normality tests (justify non-parametric tests).
- `kruskal_wallis_results.csv` / `.txt` — overall group differences.
- `dunns_posthoc_results.csv` — pairwise post-hoc comparisons.

### Bias & failure analysis

- `*_bias_per_run.csv` — anchoring-bias values per run and condition.
- `one_shot_on_zero_shot_bias_per_run.csv`,
  `few_shot_on_zero_shot_bias_per_run.csv` — how much one-/few-shot answers drift
  from the zero-shot baseline.
- `anchoring_bias_descriptives.csv`, `mann_whitney_anchoring_results.csv` —
  bias summary and significance tests.
- `ols_coefficients.csv`, `ols_model_summary.csv` — regression of outcomes on
  sampling parameters.
- `complete_failure_*` and `partial_failure_*` (by `temperature` / `topk` /
  `topp`, plus `_overall`) — failure rates, with matching `.png` charts.

### Raw / intermediate data and exploration

- `*_results_structured.csv` — structured raw model outputs per condition.
- `*_similarity_matrix*.csv` — pairwise cosine-similarity matrices.
- `*_usefulness_<judge>.csv`, `*_originality.csv`, `*_flexibility.csv` —
  individual measure files before merging.
- `heatmap_*` / `faceted_heatmap_*` `.png` — exploratory heatmaps of each
  measure across temperature values.
- `*_seedtest*.csv`, `zero shot run 1 - *.csv` — early seed / reproducibility tests.

### Scripts (what produced what)

- `experiment.py` — runs the experiment, generates the raw structured data.
- `cosine_calc_*.py`, `semantic_clustering.py` — similarity and clustering.
- `usefullnes.py`, `icc.py` — scoring and inter-rater reliability.
- `combining.py`, `merge_final.py`, `Mean_composite_parameter.py` — aggregation.
- `descriptive_statistics.py`, `shapiro_wilk*.py`, `kruskal_wallis_tests.py` —
  statistics.
- `anchoring_bias_analysis.py`, `mann_whitney_anchoring.py`,
  `failure_rate_analysis.py`, `ols_regressions.py` — bias & failure analysis.
- `plot_*.py` — generate the figures.

## Reproducing the analysis

The scripts are written in Python and rely on `pandas`, `numpy`,
`scikit-learn`, `scipy`, `statsmodels`, `sentence-transformers` and
`matplotlib`/`seaborn`. Typical pipeline order:

1. `experiment.py` → raw `*_results_structured.csv`
2. `cosine_calc_*.py` / `semantic_clustering.py` → similarity & clusters
3. `usefullnes.py` + `icc.py` → judged scores & agreement
4. `combining.py` / `merge_final.py` → `merged_final_results.csv`
5. statistics, bias and plotting scripts → final tables and figures

> Note: paths inside the scripts assume the original local folder layout, so they
> may need small path adjustments to run against this flat repository.
