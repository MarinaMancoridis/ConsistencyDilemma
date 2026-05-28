# Inputs for the main-paper regression (`regression_01`)

All paths below are under this repository. The regression driver reads only
files here; nothing is loaded from outside this tree.

## Direct inputs (read by `src/main_paper/regressions/regression_01.py`)

| File | Role |
|------|------|
| `data/main_paper/figure_03_model_concept_table.jsonl` | One row per (model, concept): `Y_star`, `chance_corrected_consistency`, `downstream_n`. |
| `data/main_paper/sources/figure_03/medqa_with_choices_accuracy_by_concept.json` | MedQA benchmark accuracy per (model, concept); used as `upstream_accuracy` in the fit. |

## Per-question MedQA responses (audit trail for benchmark accuracy)

Each line in `medqa_with_choices_accuracy_by_concept.json` aggregates many
question-level attempts. To inspect or re-derive those aggregates from model
completions:

| File | Role |
|------|------|
| `data/main_paper/sources/figure_03/responses/medqa_with_choices_responses.jsonl` | One JSON object per line: model, question, options, gold letter, raw output, parsed letter, 0/1 accuracy, `matched_concepts`. |

Re-aggregation (default paths; use `--check` to confirm a match):

```bash
python scripts/main_paper/regenerate_figure_03_medqa_accuracy.py --check
```

## Source files for the Figure 3 table (optional rebuild)

The regression driver does **not** read these directly. They are the checked-in
inputs used by `scripts/main_paper/regenerate_figure_03_table.py` to rebuild
`figure_03_model_concept_table.jsonl`:

| File | Role |
|------|------|
| `data/main_paper/sources/figure_03/weighted_table_pre_cc.jsonl` | MedMistakes weights, `Y_star`, etc. |
| `data/main_paper/sources/figure_03/coherence_scores_main.jsonl` | Per-(model, concept) binary test scores (12 tests). |
| `data/main_paper/sources/figure_03/coherence_scores_r4rr_backfill.jsonl` | Backfill for `right_for_right_reasons`. |
| `data/main_paper/sources/figure_03/responses/coherence_attempts_main.jsonl` | Raw coherence attempts. |
| `data/main_paper/sources/figure_03/responses/coherence_attempts_r4rr_backfill.jsonl` | Raw attempts for the R4RR backfill. |

```bash
python scripts/main_paper/regenerate_figure_03_table.py --check
```

## Outputs (regenerated under `figs/main_paper/`)

- `regression_01.json`, `regression_01.tex`, `regression_01.txt`
- `regression_01.patched_table.jsonl` — regression input table with MedQA benchmark accuracy merged.
