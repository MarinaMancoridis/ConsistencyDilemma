# ConsistencyTrap

Code and data to reproduce the main-section tables and figures in the
*Consistency Trap* paper: Table 1, Figures 3–4, and the fractional-logit
regression. Drawn schematics and appendix material are not included.

## Requirements

Python 3.10+ and two third-party packages:

- `numpy` (>= 1.24)
- `matplotlib` (>= 3.7)

```
pip install -r requirements.txt
```

## Usage

Run commands with the working directory set to this repository’s root (the
folder that contains `Makefile`, `data/`, `src/`, and `figs/`).

```
make all           # all main-section tables and figures
make main          # same as make all
make table_01      # just Table 1 (main section)
make figure_03     # just Figure 3 (main section)
make figure_04     # just Figure 4 (main section)
make regression_01 # just the main-section regression table
```

`make` is a thin wrapper around `python -m`; either works.

## Layout

Main-section artifacts live under `main_paper/` subtrees in `src/`, `scripts/`,
`data/`, and `figs/`. The raw response logs and the chance-correction helpers
are shared at the repo root.

```
.
├── data/
│   ├── responses/attempts/{29..39}/   raw model-response JSONs (146 MB, 11,144 files; shared)
│   └── main_paper/                    aggregates for main-section tables and figures
│       ├── table_01_chance_corrected_counts.json
│       ├── REGRESSION_INPUTS.md         inventory for regression_01
│       ├── FIGURE_04_INPUTS.md          inventory for figure_04
│       ├── figure_03_model_concept_table.jsonl
│       └── sources/figure_03/
│           ├── weighted_table_pre_cc.jsonl
│           ├── coherence_scores_main.jsonl
│           ├── coherence_scores_r4rr_backfill.jsonl
│           ├── medqa_with_choices_accuracy_by_concept.json
│           └── responses/
│               ├── coherence_attempts_main.jsonl          per-test response logs (29 MB)
│               ├── coherence_attempts_r4rr_backfill.jsonl per-test response logs (31 MB)
│               └── medqa_with_choices_responses.jsonl     per-question MedQA log (23 MB)
├── src/
│   ├── chance_correction.py           chance baselines and p* = (p - p0)/(1 - p0); shared
│   ├── fractional_logit.py            Papke-Wooldridge fractional-logit QMLE engine
│   ├── build_all.py                   driver invoked by `make all`
│   └── main_paper/
│       ├── build_all.py               driver invoked by `make main`
│       ├── tables/
│       │   └── table_01.py            LaTeX builder for Table 1
│       ├── figures/
│       │   ├── figure_03.py           Matplotlib builder for Figure 3
│       │   └── figure_04_tradeoff.py   Matplotlib builder for Figure 4
│       └── regressions/
│           └── regression_01.py       driver for the main-section regression
├── scripts/
│   └── main_paper/
│       ├── regenerate_table_01_counts.py
│       ├── regenerate_figure_03_table.py
│       ├── regenerate_figure_03_coherence_scores.py
│       └── regenerate_figure_03_medqa_accuracy.py
├── figs/
│   └── main_paper/                    build output for main-section artifacts
├── Makefile
├── requirements.txt
└── README.md
```

## Data

Raw generator–evaluator responses live in `data/responses/attempts/{29..39}/`.
Checked-in aggregates for the main section are under `data/main_paper/` (see
layout above). Optional `scripts/main_paper/regenerate_*.py` scripts rebuild
those aggregates from the raw logs.

## Main section

### Table 1

`make table_01` — chance-corrected agreement table → `figs/main_paper/table_01.tex`
(from `data/main_paper/table_01_chance_corrected_counts.json`).

Rebuild counts from raw responses:

```
python scripts/main_paper/regenerate_table_01_counts.py
```

### Figure 3

`make figure_03` — self-consistency profiles by mistake-vulnerability quartile →
`figs/main_paper/figure_03.png`
(from `data/main_paper/figure_03_model_concept_table.jsonl`).

Rebuild the input table (add `--check` to verify against the checked-in file):

```
python scripts/main_paper/regenerate_figure_03_table.py
```

Optional rebuilds: `regenerate_figure_03_coherence_scores.py`,
`regenerate_figure_03_medqa_accuracy.py` (in `scripts/main_paper/`).

### Figure 4

`make figure_04` — cross-model self-consistency vs. mistake vulnerability with
the fractional-logit partial curve at mean MedQA accuracy →
`figs/main_paper/figure_04.png`
(from `data/main_paper/figure_03_model_concept_table.jsonl` and
`data/main_paper/sources/figure_03/medqa_with_choices_accuracy_by_concept.json`).

Input inventory: `data/main_paper/FIGURE_04_INPUTS.md`.

The model–concept table is shared with Figure 3; rebuild it with
`regenerate_figure_03_table.py` if needed (see Figure 3 above).

### Regression (Table 10)

`make regression_01` — fractional logit of mistake vulnerability on MedQA
accuracy and chance-corrected self-consistency (unweighted and weighted by
`denom_w`) → `figs/main_paper/regression_01.{json,tex,txt}`.

Input inventory: `data/main_paper/REGRESSION_INPUTS.md`.
