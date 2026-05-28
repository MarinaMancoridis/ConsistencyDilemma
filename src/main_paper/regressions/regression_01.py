"""
regression_01.py

Reproduces the main-paper Table 10 fractional logit: mistake vulnerability on
benchmark accuracy and chance-corrected self-consistency.

Specification
-------------
For each (model, concept) row m, c in the Figure-3 input table, we fit a
fractional-logit QMLE with:

    y     = Y_star (mistake vulnerability, in [0, 1])
    x_1   = upstream_accuracy (benchmark accuracy A_{m, c}, from
            data/main_paper/sources/figure_03/medqa_with_choices_accuracy_by_concept.json)
    x_2   = chance_corrected_consistency
    link  = sigmoid
    SEs   = sandwich, one-way clustered on `concept`
    drop  = any model id matching "grok" or "gemini-3-pro-preview" (N = 440
            (m, c) observations after drops)

The fit is run twice:

    (unweighted)            w_i = 1 for every row
    (weighted)              w_i = denom_w (effective tag-splitting mistake mass)

Outputs (all under `figs/main_paper/`)
-------
- `regression_01.json`: fitted coefficients, SEs, p-values, AMEs, and IRLS
  diagnostics for both specifications, plus a copy of the specification.
- `regression_01.tex`: LaTeX `tabular` block summarising the two fits.
- `regression_01.txt`: plain-text report.
- `regression_01.patched_table.jsonl`: per-(model, concept) table used for the
  fit (benchmark accuracy merged from the MedQA aggregate). Written under
  `figs/main_paper/` (regenerated each run).

Run
---
    python -m src.main_paper.regressions.regression_01
    make regression_01

All default paths are **inside this repository** (the ConsistencyTrap
checkout). See `data/main_paper/REGRESSION_INPUTS.md` for the full file list,
including per-question MedQA response logs.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

THIS_DIR = Path(__file__).resolve().parent
# .../src/main_paper/regressions → parents[2] = repository root (contains data/, src/, figs/)
TRAP_ROOT = THIS_DIR.parents[2]
for _rel in ("data", "src", "figs"):
    if not (TRAP_ROOT / _rel).is_dir():
        raise RuntimeError(
            f"Expected `{_rel}/` under repository root {TRAP_ROOT}; "
            "run this module from a complete ConsistencyTrap checkout."
        )
if str(TRAP_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAP_ROOT))

from src.fractional_logit import fit_fractional_logit  # noqa: E402
from src.main_paper.regressions.regression_02_model_fe import (  # noqa: E402
    REFERENCE_MODEL,
    compute_robustness_results,
)

DEFAULT_INPUT = TRAP_ROOT / "data" / "main_paper" / "figure_03_model_concept_table.jsonl"
DEFAULT_ACCURACY = (
    TRAP_ROOT / "data" / "main_paper" / "sources" / "figure_03"
    / "medqa_with_choices_accuracy_by_concept.json"
)
DEFAULT_PATCHED = TRAP_ROOT / "figs" / "main_paper" / "regression_01.patched_table.jsonl"
DEFAULT_JSON_OUT = TRAP_ROOT / "figs" / "main_paper" / "regression_01.json"
DEFAULT_TEX_OUT = TRAP_ROOT / "figs" / "main_paper" / "regression_01.tex"
DEFAULT_TXT_OUT = TRAP_ROOT / "figs" / "main_paper" / "regression_01.txt"


Y_COL = "Y_star"
X_ACC_COL = "upstream_accuracy"
X_CC_COL = "chance_corrected_consistency"
WEIGHT_COL = "denom_w"
CLUSTER_COL = "concept"

# Models excluded at fit time (defensive for grok; gemini-3-pro-preview omitted
# from the regression sample). N = 440 after drops.
DROP_MODEL_SUBSTRINGS: Tuple[str, ...] = ("grok", "gemini-3-pro-preview")


def _require_path_under_repo(repo: Path, path: Path, flag: str) -> None:
    """Refuse inputs that resolve outside the repository (keeps the tree self-contained)."""
    try:
        path.resolve().relative_to(repo.resolve())
    except ValueError:
        print(
            f"[error] {flag} must resolve inside repository root {repo}:\n  {path}",
            file=sys.stderr,
        )
        raise SystemExit(2)


def _read_jsonl(path: Path) -> List[dict]:
    rows: List[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def patch_upstream_accuracy(
    base_rows: List[dict],
    accuracy_path: Path,
) -> Tuple[List[dict], Dict[str, Any]]:
    """Set `upstream_accuracy` per (model, concept) from the MedQA aggregate.

    Rows with no matching (model, concept) in the accuracy file are dropped.
    """
    payload = json.loads(accuracy_path.read_text(encoding="utf-8"))
    acc_map: Dict[Tuple[str, str], float] = {}
    for entry in payload:
        if not isinstance(entry, dict):
            continue
        m = entry.get("model")
        c = entry.get("concept")
        a = entry.get("accuracy")
        if isinstance(m, str) and isinstance(c, str) and isinstance(a, (int, float)):
            acc_map[(m, c)] = float(a)

    patched: List[dict] = []
    n_replaced = 0
    n_dropped = 0
    for row in base_rows:
        key = (row.get("model"), row.get("concept"))
        if key not in acc_map:
            n_dropped += 1
            continue
        new_row = dict(row)
        new_row[X_ACC_COL] = acc_map[key]
        new_row["upstream_accuracy_source"] = "medqa_with_choices_v2"
        patched.append(new_row)
        n_replaced += 1
    return patched, {
        "n_replaced": n_replaced,
        "n_dropped_missing_accuracy": n_dropped,
    }


def _fmt(x: float, digits: int = 4) -> str:
    if x == 0:
        return "0"
    if abs(x) < 1e-4:
        return f"{x:.2e}"
    return f"{x:.{digits}f}"


def _coef_pair_from_fit(fit: Dict[str, Any]) -> Tuple[Dict[str, float], Dict[str, float]]:
    c = {
        "beta": float(fit["beta_chance_corrected_consistency"]),
        "se": float(fit["se_chance_corrected_consistency"]),
        "p": float(fit["p_chance_corrected_consistency"]),
        "ame": float(fit["ame_chance_corrected_consistency"]),
    }
    a = {
        "beta": float(fit["beta_upstream_accuracy"]),
        "se": float(fit["se_upstream_accuracy"]),
        "p": float(fit["p_upstream_accuracy"]),
        "ame": float(fit["ame_upstream_accuracy"]),
    }
    return c, a


def _coef_pair_from_robust_col(col: Dict[str, Any]) -> Tuple[Dict[str, float], Dict[str, float]]:
    by_name = {row["name"]: row for row in col["coefficients"]}
    ame_f = float(col["ame_factor"])

    def _one(name: str) -> Dict[str, float]:
        row = by_name[name]
        beta = float(row["beta"])
        return {
            "beta": beta,
            "se": float(row["se"]),
            "p": float(row["p"]),
            "ame": beta * ame_f,
        }

    return _one("C"), _one("A")


def _spec_lines(title: str, c: Dict[str, float], a: Dict[str, float]) -> List[str]:
    lines = [f"--- {title} ---"]
    lines.append(
        f"  Consistency (C):  beta={_fmt(c['beta'])}  SE={_fmt(c['se'])}  "
        f"p={_fmt(c['p'])}  AME={_fmt(c['ame'])}"
    )
    lines.append(
        f"  Accuracy (A):     beta={_fmt(a['beta'])}  SE={_fmt(a['se'])}  "
        f"p={_fmt(a['p'])}  AME={_fmt(a['ame'])}"
    )
    lines.append("")
    return lines


def _format_full_report(
    unw: Dict[str, Any],
    dw: Dict[str, Any],
    robust: Dict[str, Any],
) -> str:
    n = int(unw["n_rows"])
    lines = [
        "Fractional logit: Y* ~ A + C  (mistake vulnerability on accuracy and consistency)",
        f"N = {n}",
        "",
    ]
    c_u, a_u = _coef_pair_from_fit(unw)
    c_w, a_w = _coef_pair_from_fit(dw)
    lines.extend(_spec_lines("Weighted (w=denom_w); concept-clustered SE", c_w, a_w))
    lines.extend(_spec_lines("Unweighted (w=1); concept-clustered SE", c_u, a_u))

    ref = robust["specification_notes"]["reference_model"]
    c1, a1 = _coef_pair_from_robust_col(robust["col1_concept_SE"])
    c2, a2 = _coef_pair_from_robust_col(robust["col2_two_way_SE"])
    c3, a3 = _coef_pair_from_robust_col(robust["col3_with_model_FE"])
    lines.extend(
        _spec_lines("Weighted (w=denom_w); concept-clustered SE [robustness col 1]", c1, a1)
    )
    psd = robust["col2_two_way_SE"].get("psd_two_way", True)
    tw_label = (
        "Weighted (w=denom_w); two-way clustered SE (concept, model)"
        if psd
        else "Weighted (w=denom_w); two-way clustered SE (concept, model; conservative fallback)"
    )
    lines.extend(_spec_lines(tw_label, c2, a2))
    lines.extend(
        _spec_lines(
            f"Weighted (w=denom_w); model FE (ref: {ref}); concept-clustered SE",
            c3,
            a3,
        )
    )
    return "\n".join(lines).rstrip() + "\n"


def _format_latex(unw: Dict[str, Any], dw: Dict[str, Any]) -> str:
    """LaTeX `table` block for the two-column fractional-logit summary."""

    def stars(p: float) -> str:
        if not math.isfinite(p):
            return ""
        if p < 0.01:
            return "$^{***}$"
        if p < 0.05:
            return "$^{**}$"
        if p < 0.1:
            return "$^{*}$"
        return ""

    def pfmt(p: float) -> str:
        # Footnote style: scientific notation for p < 0.01, decimal for larger.
        if p < 0.01:
            mantissa = p
            exp = 0
            while mantissa < 1.0:
                mantissa *= 10.0
                exp -= 1
            return f"{mantissa:.1f}\\times 10^{{{exp}}}"
        return f"{p:.3f}"

    cc_unw_b, cc_dw_b = unw["beta_chance_corrected_consistency"], dw["beta_chance_corrected_consistency"]
    cc_unw_se, cc_dw_se = unw["se_chance_corrected_consistency"], dw["se_chance_corrected_consistency"]
    cc_unw_p, cc_dw_p = unw["p_chance_corrected_consistency"], dw["p_chance_corrected_consistency"]
    cc_unw_ame, cc_dw_ame = unw["ame_chance_corrected_consistency"], dw["ame_chance_corrected_consistency"]

    acc_unw_b, acc_dw_b = unw["beta_upstream_accuracy"], dw["beta_upstream_accuracy"]
    acc_unw_se, acc_dw_se = unw["se_upstream_accuracy"], dw["se_upstream_accuracy"]
    acc_unw_p, acc_dw_p = unw["p_upstream_accuracy"], dw["p_upstream_accuracy"]
    acc_unw_ame, acc_dw_ame = unw["ame_upstream_accuracy"], dw["ame_upstream_accuracy"]

    n = int(unw["n_rows"])

    return (
        "% Auto-generated by src/main_paper/regressions/regression_01.py.\n"
        "\\begin{table}[t]\n"
        "\\centering\n"
        "\\caption{\\textbf{Fractional logit estimates with benchmark accuracy and "
        "chance-corrected self-consistency.} Outcome is weighted mistake vulnerability "
        "$Y^{\\ast}_{m,c}$. Standard errors are clustered at the concept level. "
        "Benchmark accuracy $A_{m,c}$ is MedQA accuracy by (model, concept). "
        "Weighted column uses $\\mathtt{denom\\_w}$. "
        "Gemini~3 Pro Preview is excluded from the sample ($N=440$).}\n"
        "\\label{tab:regression_01}\n"
        "\\begin{tabular}{lcc}\n"
        "\\toprule\n"
        " & (1) Unweighted & (2) Weighted \\\\\n"
        "\\midrule\n"
        f"Chance-corrected self-consistency $C_{{m,c}}$ & {cc_unw_b:.3f}{stars(cc_unw_p)} & {cc_dw_b:.3f}{stars(cc_dw_p)} \\\\\n"
        f" & ({cc_unw_se:.3f}) & ({cc_dw_se:.3f}) \\\\\n"
        f"Average marginal effect & {cc_unw_ame:.3f} & {cc_dw_ame:.3f} \\\\\n"
        "\\addlinespace\n"
        f"Benchmark accuracy $A_{{m,c}}$ & {acc_unw_b:.3f}{stars(acc_unw_p)} & {acc_dw_b:.3f}{stars(acc_dw_p)} \\\\\n"
        f" & ({acc_unw_se:.3f}) & ({acc_dw_se:.3f}) \\\\\n"
        f"Average marginal effect & {acc_unw_ame:.3f} & {acc_dw_ame:.3f} \\\\\n"
        "\\midrule\n"
        f"Observations & {n} & {n} \\\\\n"
        "Concept-clustered SEs & Yes & Yes \\\\\n"
        "Weights ($\\mathtt{denom\\_w}$) & No & Yes \\\\\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\par\\smallskip\n"
        "{\\small \\textit{Notes.} Entries report coefficient estimates with clustered "
        "standard errors in parentheses. Average marginal effects are computed as "
        "$\\mathbb{E}[\\mu(1-\\mu)]\\,\\hat\\beta$. Significance stars denote "
        "$^{***}p<0.01$, $^{**}p<0.05$, $^{*}p<0.1$. The $p$-value on $\\hat\\beta_C$ "
        f"is ${pfmt(cc_unw_p)}$ (unweighted) and ${pfmt(cc_dw_p)}$ (weighted); "
        f"on $\\hat\\beta_A$ it is ${pfmt(acc_unw_p)}$ (unweighted) and "
        f"${pfmt(acc_dw_p)}$ (weighted).}}\n"
        "\\end{table}\n"
    )


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--input", type=Path, default=DEFAULT_INPUT,
                    help=f"Per-(model, concept) Figure-3 table. Default: {DEFAULT_INPUT}")
    ap.add_argument("--accuracy", type=Path, default=DEFAULT_ACCURACY,
                    help=f"MedQA accuracy by (model, concept). Default: {DEFAULT_ACCURACY}")
    ap.add_argument("--patched-out", type=Path, default=DEFAULT_PATCHED,
                    help=f"Regression input JSONL (accuracy merged). Default: {DEFAULT_PATCHED}")
    ap.add_argument("--json-out", type=Path, default=DEFAULT_JSON_OUT,
                    help=f"Results JSON. Default: {DEFAULT_JSON_OUT}")
    ap.add_argument("--tex-out", type=Path, default=DEFAULT_TEX_OUT,
                    help=f"LaTeX snippet. Default: {DEFAULT_TEX_OUT}")
    ap.add_argument("--txt-out", type=Path, default=DEFAULT_TXT_OUT,
                    help=f"Plain-text summary. Default: {DEFAULT_TXT_OUT}")
    args = ap.parse_args()

    if not args.input.is_file():
        print(f"[error] missing input table: {args.input}", file=sys.stderr)
        return 2
    if not args.accuracy.is_file():
        print(f"[error] missing accuracy file: {args.accuracy}", file=sys.stderr)
        return 2

    _require_path_under_repo(TRAP_ROOT, args.input, "--input")
    _require_path_under_repo(TRAP_ROOT, args.accuracy, "--accuracy")

    base_rows = _read_jsonl(args.input)
    patched, patch_stats = patch_upstream_accuracy(base_rows, args.accuracy)
    _write_jsonl(args.patched_out, patched)
    n_dropped = patch_stats["n_dropped_missing_accuracy"]
    print(
        f"Merged MedQA accuracy into {patch_stats['n_replaced']} rows; "
        f"dropped {n_dropped} rows with no accuracy entry."
    )
    print(f"Wrote {args.patched_out}")

    common_kwargs = dict(
        y_col=Y_COL,
        x_acc_col=X_ACC_COL,
        x_cc_col=X_CC_COL,
        cluster_col=CLUSTER_COL,
        drop_model_substrings=DROP_MODEL_SUBSTRINGS,
    )
    unw = fit_fractional_logit(patched, weight_col=None, **common_kwargs)
    dw = fit_fractional_logit(patched, weight_col=WEIGHT_COL, **common_kwargs)

    if unw["n_rows"] != dw["n_rows"]:
        raise RuntimeError(
            f"Unexpected: unweighted N={unw['n_rows']} != weighted N={dw['n_rows']}"
        )

    robust = compute_robustness_results(
        args.input, args.accuracy, reference_model=REFERENCE_MODEL
    )
    robust_serializable = {k: v for k, v in robust.items() if k != "fits"}
    robust_serializable["specification_notes"]["input"] = str(
        args.input.relative_to(TRAP_ROOT)
    )
    robust_serializable["specification_notes"]["accuracy_overlay"] = str(
        args.accuracy.relative_to(TRAP_ROOT)
    )

    payload = {
        "specification": {
            "y": Y_COL,
            "x_acc": X_ACC_COL,
            "x_cc": X_CC_COL,
            "cluster": CLUSTER_COL,
            "drop_model_substrings": list(DROP_MODEL_SUBSTRINGS),
            "weight_col": WEIGHT_COL,
            "input": str(args.input.relative_to(TRAP_ROOT)),
            "accuracy_overlay": str(args.accuracy.relative_to(TRAP_ROOT)),
        },
        "patch_stats": patch_stats,
        "unweighted": unw,
        "deployment_weighted": dw,
        "robustness_weighted": robust_serializable,
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.json_out}")

    args.tex_out.write_text(_format_latex(unw, dw), encoding="utf-8")
    print(f"Wrote {args.tex_out}")

    txt = _format_full_report(unw, dw, robust_serializable)
    args.txt_out.write_text(txt, encoding="utf-8")
    print(f"Wrote {args.txt_out}")
    print()
    print(txt.strip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
