# Inputs for Figure 4 (`figure_04_tradeoff`)

All paths below are under this repository. The figure builder reads only files
here; nothing is loaded from outside this tree.

## Direct inputs (read by `src/main_paper/figures/figure_04_tradeoff.py`)

| File | Role |
|------|------|
| `data/main_paper/figure_03_model_concept_table.jsonl` | One row per (model, concept): `Y_star`, `chance_corrected_consistency`, `denom_w`. |
| `data/main_paper/sources/figure_03/medqa_with_choices_accuracy_by_concept.json` | MedQA benchmark accuracy per (model, concept); used for the fractional-logit overlay at mean accuracy. |

Models whose ids match `gemini-3-pro-preview` or `grok` are excluded (N = 440
(model, concept) cells; nine models in the scatter).

## Rebuilding the model–concept table

Figure 4 uses the same checked-in table as Figure 3 and the main regression.
Optional rebuild:

```bash
python scripts/main_paper/regenerate_figure_03_table.py --check
```

See `data/main_paper/sources/figure_03/` and `scripts/main_paper/regenerate_figure_03_*.py`
for the full source chain (weighted mistake table, coherence scores, MedQA
accuracy, and response logs).

## Output

- `figs/main_paper/figure_04.png`
