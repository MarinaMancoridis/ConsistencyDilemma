"""
figure_04_tradeoff.py

Builds Figure 4: cross-model chance-corrected self-consistency vs. mistake
vulnerability, with the fractional-logit partial curve at mean MedQA accuracy.

Inputs:
  data/main_paper/figure_03_model_concept_table.jsonl
  data/main_paper/sources/figure_03/medqa_with_choices_accuracy_by_concept.json

Procedure:
  1. Merge MedQA accuracy per (model, concept); drop models matching
     DROP_MODEL_SUBSTRINGS and rows without accuracy.
  2. For each model, compute denom_w-weighted means of C and Y* and weighted
     IQRs across concepts (error bars).
  3. Fit the denom_w-weighted fractional logit Y* ~ A + C on all cells; overlay
     predicted Y*(C) at A = weighted mean(A) with coefficients from that fit.
     Inset reports beta_C with two-way clustered SEs (concept and model).

Output: figs/main_paper/figure_04.png

Run:
  python -m src.main_paper.figures.figure_04_tradeoff
  make figure_04
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.main_paper.regressions.regression_02_model_fe import (  # noqa: E402
    fit_flogit,
    _cluster_meat,
    _hetero_meat,
)

DEFAULT_INPUT = REPO_ROOT / "data" / "main_paper" / "figure_03_model_concept_table.jsonl"
DEFAULT_ACCURACY = (
    REPO_ROOT / "data" / "main_paper" / "sources" / "figure_03"
    / "medqa_with_choices_accuracy_by_concept.json"
)
DEFAULT_OUT = REPO_ROOT / "figs" / "main_paper" / "figure_04.png"

DROP_MODEL_SUBSTRINGS: Tuple[str, ...] = ("gemini-3-pro-preview", "grok")

MODELS_CANONICAL: List[str] = [
    "anthropic/claude-opus-4.5",
    "anthropic/claude-sonnet-4.5",
    "deepseek/deepseek-chat",
    "google/gemini-2.5-pro",
    "mistralai/mistral-large",
    "gpt-4o",
    "gpt-5",
    "gpt-5.1",
    "gpt-5.2",
]

PRETTY_MODEL: Dict[str, str] = {
    "anthropic/claude-opus-4.5": "Claude Opus 4.5",
    "anthropic/claude-sonnet-4.5": "Claude Sonnet 4.5",
    "deepseek/deepseek-chat": "DeepSeek Chat",
    "google/gemini-2.5-pro": "Gemini 2.5 Pro",
    "mistralai/mistral-large": "Mistral Large",
    "gpt-4o": "GPT-4o",
    "gpt-5": "GPT-5",
    "gpt-5.1": "GPT-5.1",
    "gpt-5.2": "GPT-5.2",
}

COLOR_MAP: Dict[str, str] = {
    "gpt-4o":   "#E07A2A",
    "gpt-5":    "#C0392B",
    "gpt-5.1":  "#D9534F",
    "gpt-5.2":  "#8E2C2C",
    "anthropic/claude-opus-4.5":   "#1F4E79",
    "anthropic/claude-sonnet-4.5": "#5B9BD5",
    "google/gemini-2.5-pro": "#2E7D32",
    "deepseek/deepseek-chat": "#6A1B9A",
    "mistralai/mistral-large": "#C2185B",
}


def _read_jsonl(path: Path) -> List[dict]:
    rows: List[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_sample(input_path: Path, accuracy_path: Path) -> List[dict]:
    rows = _read_jsonl(input_path)
    payload = json.loads(accuracy_path.read_text(encoding="utf-8"))
    acc_map: Dict[Tuple[str, str], float] = {}
    for e in payload:
        if isinstance(e, dict) and isinstance(e.get("model"), str) and isinstance(e.get("concept"), str):
            a = e.get("accuracy")
            if isinstance(a, (int, float)):
                acc_map[(e["model"], e["concept"])] = float(a)

    drop = tuple(s.lower() for s in DROP_MODEL_SUBSTRINGS)
    sample: List[dict] = []
    for r in rows:
        m = str(r.get("model", "")).lower()
        if any(s in m for s in drop):
            continue
        key = (r["model"], r["concept"])
        if key not in acc_map:
            continue
        sample.append({
            "model": r["model"],
            "concept": r["concept"],
            "Y": float(r["Y_star"]),
            "A": acc_map[key],
            "C": float(r["chance_corrected_consistency"]),
            "w": float(r["denom_w"]),
        })
    return sample


def _weighted_mean(x: np.ndarray, w: np.ndarray) -> float:
    s = float(np.sum(w))
    if not math.isfinite(s) or s <= 0:
        return float(np.mean(x))
    return float(np.sum(np.asarray(w) * np.asarray(x)) / s)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    out = np.empty_like(z, float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ex = np.exp(z[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def fit_and_band(sample: List[dict], n_boot: int = 4000, seed: int = 42):
    """Fit fractional logit with two-way clustered covariance; return curve data."""
    n = len(sample)
    y = np.array([d["Y"] for d in sample], float)
    w = np.array([d["w"] for d in sample], float)
    A = np.array([d["A"] for d in sample], float)
    C = np.array([d["C"] for d in sample], float)
    concepts = [d["concept"] for d in sample]
    models = [d["model"] for d in sample]

    X = np.column_stack([np.ones(n), A, C])
    beta, mu, v, ame_factor, conv, it, bread = fit_flogit(X, y, w)

    M_c = _cluster_meat(X, v, concepts)
    M_m = _cluster_meat(X, v, models)
    M_h = _hetero_meat(X, v)
    cov_2way = bread @ (M_c + M_m - M_h) @ bread
    cov_2way = 0.5 * (cov_2way + cov_2way.T)
    eig = np.linalg.eigvalsh(cov_2way)
    if eig.min() < 0:
        eigvals, eigvecs = np.linalg.eigh(cov_2way)
        eigvals = np.clip(eigvals, 0.0, None)
        cov_2way = eigvecs @ np.diag(eigvals) @ eigvecs.T

    A_mean = float(np.average(A, weights=w))

    rng = np.random.default_rng(seed)
    C_grid = np.linspace(C.min() - 0.02, C.max() + 0.02, 200)
    X_pred = np.column_stack([np.ones_like(C_grid), np.full_like(C_grid, A_mean), C_grid])

    L = np.linalg.cholesky(cov_2way + 1e-12 * np.eye(3))
    samples = beta[None, :] + rng.standard_normal((n_boot, 3)) @ L.T
    eta = samples @ X_pred.T
    probs = _sigmoid(eta)
    mean_curve = _sigmoid(X_pred @ beta)
    lower = np.percentile(probs, 2.5, axis=0)
    upper = np.percentile(probs, 97.5, axis=0)

    se = np.sqrt(np.diag(cov_2way))
    p_beta_C = math.erfc(abs(beta[2] / (se[2] + 1e-12)) / math.sqrt(2.0))

    return {
        "beta": beta, "cov_2way": cov_2way, "A_mean": A_mean,
        "C_grid": C_grid, "mean_curve": mean_curve, "lower": lower, "upper": upper,
        "beta_C": float(beta[2]), "se_C_2way": float(se[2]), "p_C_2way": float(p_beta_C),
        "n_rows": n,
    }


LABEL_OFFSET: Dict[str, Tuple[int, int, bool]] = {
    "gpt-5.2":                     (14,  12, False),
    "gpt-5":                       (14,  12, False),
    "gpt-5.1":                     (14, -14, False),
    "deepseek/deepseek-chat":      (14, -14, False),
    "anthropic/claude-sonnet-4.5": (14,  6, False),
    "anthropic/claude-opus-4.5":   (14,  14, False),
    "google/gemini-2.5-pro":       (10,   8, False),
    "gpt-4o":                      (10,   6, False),
    "mistralai/mistral-large":     (-82,   4, False),
}


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cw = np.cumsum(w)
    if cw[-1] <= 0:
        return float(np.quantile(values, q))
    cw_norm = (cw - 0.5 * w) / cw[-1]
    return float(np.interp(q, cw_norm, v))


def build_figure(input_path: Path, accuracy_path: Path, out_path: Path) -> Dict[str, float]:
    sample = load_sample(input_path, accuracy_path)

    model_to_C: Dict[str, float] = {}
    model_to_Y: Dict[str, float] = {}
    model_to_C_iqr: Dict[str, Tuple[float, float]] = {}
    model_to_Y_iqr: Dict[str, Tuple[float, float]] = {}
    by_model: Dict[str, list] = {}
    for d in sample:
        by_model.setdefault(d["model"], []).append(d)
    for m, ds in by_model.items():
        C_arr = np.array([d["C"] for d in ds], float)
        Y_arr = np.array([d["Y"] for d in ds], float)
        W_arr = np.array([d["w"] for d in ds], float)
        model_to_C[m] = _weighted_mean(C_arr, W_arr)
        model_to_Y[m] = _weighted_mean(Y_arr, W_arr)
        model_to_C_iqr[m] = (
            _weighted_quantile(C_arr, W_arr, 0.25),
            _weighted_quantile(C_arr, W_arr, 0.75),
        )
        model_to_Y_iqr[m] = (
            _weighted_quantile(Y_arr, W_arr, 0.25),
            _weighted_quantile(Y_arr, W_arr, 0.75),
        )

    models = [m for m in MODELS_CANONICAL if m in model_to_C]
    extras = sorted(set(model_to_C) - set(MODELS_CANONICAL))
    models.extend(extras)

    fit = fit_and_band(sample)

    fig, ax = plt.subplots(figsize=(11.4, 4.1))

    ax.plot(
        fit["C_grid"], fit["mean_curve"],
        color="#222222", linewidth=1.6, zorder=2,
        label=r"Fractional logit fit (at mean accuracy, $A = \bar A$)",
    )

    for m in models:
        c_lo, c_hi = model_to_C_iqr[m]
        y_lo, y_hi = model_to_Y_iqr[m]
        color = COLOR_MAP.get(m, "#444444")
        ax.plot([c_lo, c_hi], [model_to_Y[m]] * 2,
                color=color, linewidth=1.0, alpha=0.32, zorder=3,
                solid_capstyle="round")
        ax.plot([model_to_C[m]] * 2, [y_lo, y_hi],
                color=color, linewidth=1.0, alpha=0.32, zorder=3,
                solid_capstyle="round")

    for m in models:
        ax.scatter(
            model_to_C[m], model_to_Y[m],
            s=120, c=COLOR_MAP.get(m, "#444444"),
            edgecolors="none", zorder=4,
        )

    for m in models:
        dx, dy, use_leader = LABEL_OFFSET.get(m, (10, 6, False))
        arrowprops = (
            dict(arrowstyle="-", color="#555555", linewidth=0.6, shrinkA=2, shrinkB=4)
            if use_leader else None
        )
        ax.annotate(
            PRETTY_MODEL.get(m, m),
            (model_to_C[m], model_to_Y[m]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=9.0, zorder=5,
            color="#1a1a1a",
            arrowprops=arrowprops,
        )

    inset = (
        r"Fractional logit (Appendix Table~10):"
        "\n"
        rf"$\hat\beta_C = {fit['beta_C']:.3f}$  "
        rf"(SE = {fit['se_C_2way']:.3f}, $p = {fit['p_C_2way']:.3f}$,"
        " two-way clustered)"
    )
    ax.text(
        0.015, 0.985, inset,
        transform=ax.transAxes,
        fontsize=9.5,
        verticalalignment="top",
        bbox=dict(facecolor="white", edgecolor="#888888",
                  boxstyle="round,pad=0.45", alpha=0.92),
        zorder=10,
    )

    ax.set_xlabel(r"Chance-corrected self-consistency  $C_{m,c}$", fontsize=11)
    ax.set_ylabel(r"Mistake vulnerability  $Y^{\ast}_{m,c}$", fontsize=11)
    ax.grid(True, alpha=0.22)

    x_lows = [model_to_C_iqr[m][0] for m in models]
    x_highs = [model_to_C_iqr[m][1] for m in models]
    y_lows = [model_to_Y_iqr[m][0] for m in models]
    y_highs = [model_to_Y_iqr[m][1] for m in models]
    x_min = min(min(x_lows), min(model_to_C[m] for m in models)) - 0.04
    x_max = max(max(x_highs), max(model_to_C[m] for m in models)) + 0.04
    y_min = min(min(y_lows), min(model_to_Y[m] for m in models)) - 0.04
    y_max = max(max(y_highs), max(model_to_Y[m] for m in models)) + 0.04
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)

    from matplotlib.lines import Line2D
    iqr_proxy = Line2D(
        [0], [0], color="#444444", linewidth=1.0, alpha=0.65,
        label="Per-model IQR across concepts (both axes)",
    )
    auto_handles, auto_labels = ax.get_legend_handles_labels()
    leg = ax.legend(
        handles=auto_handles + [iqr_proxy],
        loc="lower right", fontsize=9, frameon=True,
        facecolor="white", edgecolor="#888888",
    )
    leg.set_zorder(10)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {
        "n_models": float(len(models)),
        "n_cells": float(fit["n_rows"]),
        "beta_C": fit["beta_C"],
        "se_C_2way": fit["se_C_2way"],
        "p_C_2way": fit["p_C_2way"],
        "A_mean": fit["A_mean"],
    }


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    ap.add_argument("--accuracy", type=Path, default=DEFAULT_ACCURACY)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    stats = build_figure(args.input, args.accuracy, args.out)
    print(f"Wrote {args.out}")
    print(
        f"n_models={stats['n_models']:.0f}  n_cells={stats['n_cells']:.0f}  "
        f"beta_C={stats['beta_C']:.3f}  SE_2way={stats['se_C_2way']:.3f}  "
        f"p_C_2way={stats['p_C_2way']:.3f}  A_mean={stats['A_mean']:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
