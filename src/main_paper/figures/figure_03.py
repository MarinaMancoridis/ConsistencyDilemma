"""
figure_03.py

Builds Figure 3: "Model (chance-corrected) self-consistency profiles across
mistake-vulnerability quartiles" — small multiples, one panel per model.

Input:  data/main_paper/figure_03_model_concept_table.jsonl
        One (model, concept) row per line with at least:
          - model                          model id
          - Y_star                         mistake vulnerability in [0,1]
          - chance_corrected_consistency   chance-corrected self-consistency
                                           in [-1,1] (12-test mean, excluding
                                           contradiction_insertion)
          - denom_w                        deployment-frequency weight (>= 0)

Procedure:
  1. Filter out rows with non-finite Y_star / consistency / weight, weight <= 0,
     and any model whose id matches DROP_MODEL_SUBSTRINGS (defensive; the
     checked-in table already excludes those rows).
  2. Clip Y_star to [0,1]; chance_corrected_consistency is left unclipped
     (it is allowed to be negative).
  3. Assign each (model, concept) pair to a quartile Q1..Q4 by weighted rank
     of Y_star, splitting at 25/50/75% of total weight mass. This guarantees
     each quartile holds (approximately) one quarter of the total effective
     mistake mass.
  4. Within each quartile, compute the weighted mean of
     chance_corrected_consistency per model.
  5. Plot a small-multiples grid; one panel per model; panels are ordered
     by overall (across-quartile) weighted-mean consistency, descending.

Output: figs/main_paper/figure_03.png
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[2]

DEFAULT_INPUT = REPO_ROOT / "data" / "main_paper" / "figure_03_model_concept_table.jsonl"
DEFAULT_OUT = REPO_ROOT / "figs" / "main_paper" / "figure_03.png"

# Substrings of model ids to drop before plotting (case-insensitive).
DROP_MODEL_SUBSTRINGS: Tuple[str, ...] = ("grok", "gemini-3-pro-preview")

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


def _read_jsonl(path: Path) -> List[dict]:
    rows: List[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _drop_models(rows: List[dict], substrings: Tuple[str, ...]) -> List[dict]:
    if not substrings:
        return rows
    needles = tuple(s.lower() for s in substrings)
    out: List[dict] = []
    for r in rows:
        m = str(r.get("model", "")).lower()
        if any(s in m for s in needles):
            continue
        out.append(r)
    return out


def _assign_quartiles_by_weighted_rank(
    values: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """Assign quartile labels 1..4 by weighted rank of `values`.

    After sorting by value, we split by cumulative weight mass at 25/50/75%
    so each bucket holds approximately one quarter of the total weight.
    Ties are broken deterministically by stable sort.
    """
    v = np.asarray(values, float)
    w = np.asarray(weights, float)
    if v.size != w.size:
        raise ValueError("values and weights must have same length")
    if v.size == 0:
        raise ValueError("empty inputs")

    order = np.argsort(v, kind="mergesort")
    w_sorted = w[order]
    total = float(np.sum(w_sorted))
    if not np.isfinite(total) or total <= 0:
        n = v.size
        q = np.empty(n, dtype=int)
        cuts = [0, n // 4, n // 2, (3 * n) // 4, n]
        for k in range(4):
            idxs = order[cuts[k] : cuts[k + 1]]
            q[idxs] = k + 1
        return q

    cw = np.cumsum(w_sorted)
    c25, c50, c75 = 0.25 * total, 0.50 * total, 0.75 * total
    q_sorted = np.ones(v.size, dtype=int)
    q_sorted[cw > c25] = 2
    q_sorted[cw > c50] = 3
    q_sorted[cw > c75] = 4
    q = np.empty(v.size, dtype=int)
    q[order] = q_sorted
    return q


def _weighted_mean(x: np.ndarray, w: np.ndarray) -> float:
    s = float(np.sum(w))
    if not math.isfinite(s) or s <= 0:
        return float(np.mean(x))
    return float(np.sum(w * x) / s)


def build_figure(
    jsonl_path: Path,
    out_path: Path,
    *,
    drop_model_substrings: Tuple[str, ...] = DROP_MODEL_SUBSTRINGS,
    y_pad: float = 0.05,
    fig_w_per_col: float = 2.6,
    fig_h_per_row: float = 2.0,
) -> Dict[str, float]:
    rows = _drop_models(_read_jsonl(jsonl_path), drop_model_substrings)

    records: List[Tuple[str, float, float, float]] = []
    for r in rows:
        try:
            m = str(r["model"])
            y = float(r["Y_star"])
            c = float(r["chance_corrected_consistency"])
            w = float(r.get("denom_w", 1.0))
        except (KeyError, TypeError, ValueError):
            continue
        if not (math.isfinite(y) and math.isfinite(c) and math.isfinite(w)):
            continue
        if w <= 0:
            continue
        y = max(0.0, min(1.0, y))
        records.append((m, y, c, w))

    if len(records) < 20:
        raise ValueError(f"Too few usable rows after filtering: {len(records)}")

    models = np.array([d[0] for d in records], dtype=object)
    vuln = np.array([d[1] for d in records], dtype=float)
    cons = np.array([d[2] for d in records], dtype=float)
    wts = np.array([d[3] for d in records], dtype=float)

    quartiles = _assign_quartiles_by_weighted_rank(vuln, wts)

    # Per-model overall weighted mean (for ordering panels).
    overall: Dict[str, float] = {}
    for m in sorted(set(models.tolist())):
        mask = models == m
        overall[m] = _weighted_mean(cons[mask], wts[mask]) if np.any(mask) else float("nan")

    def sort_key(m: str):
        mu = overall.get(m, float("nan"))
        return (-mu if math.isfinite(mu) else 1e9, PRETTY_MODEL.get(m, m))

    model_order = sorted(
        [m for m in MODELS_CANONICAL if m in overall],
        key=sort_key,
    )
    # Include any unexpected models at the end (alphabetical) so nothing is silently dropped.
    extras = sorted(set(overall) - set(MODELS_CANONICAL))
    model_order.extend(extras)

    # bucket -> model -> [(c, w), ...]
    by_q_m: Dict[int, Dict[str, List[Tuple[float, float]]]] = {
        b: defaultdict(list) for b in (1, 2, 3, 4)
    }
    for (m, _y, c, w), q in zip(records, quartiles):
        by_q_m[int(q)][m].append((c, w))

    means: Dict[str, Dict[int, float]] = {m: {} for m in model_order}
    for b in (1, 2, 3, 4):
        for m in model_order:
            pairs = by_q_m[b].get(m, [])
            if not pairs:
                continue
            cs = np.array([p[0] for p in pairs], float)
            ws = np.array([p[1] for p in pairs], float)
            means[m][b] = _weighted_mean(cs, ws)

    all_y = [means[m][b] for m in model_order for b in (1, 2, 3, 4) if b in means[m]]
    if not all_y:
        raise ValueError("No per-model per-quartile means computed.")
    ymin = float(np.min(all_y)) - y_pad
    ymax = float(np.max(all_y)) + y_pad

    cmap = plt.get_cmap("tab10")
    color_lookup = {m: cmap(i % 10) for i, m in enumerate(MODELS_CANONICAL)}
    for j, m in enumerate(extras):
        color_lookup[m] = cmap((len(MODELS_CANONICAL) + j) % 10)

    n_models = len(model_order)
    fig = plt.figure(figsize=(fig_w_per_col * 5, fig_h_per_row * 2))
    gs = GridSpec(2, 10, figure=fig)
    axes_row0 = [
        fig.add_subplot(gs[0, 2 * col : 2 * col + 2]) for col in range(5)
    ]
    axes_row1 = [
        fig.add_subplot(gs[1, 2 * col + 1 : 2 * col + 3], sharey=axes_row0[0])
        for col in range(4)
    ]
    panel_axes = axes_row0 + axes_row1

    x = np.arange(1, 5)
    for i, m in enumerate(model_order):
        if i >= len(panel_axes):
            break
        ax = panel_axes[i]
        y = np.array([means[m].get(b, np.nan) for b in (1, 2, 3, 4)], float)
        ax.plot(
            x,
            y,
            marker="o",
            linewidth=1.8,
            markersize=4,
            color=color_lookup.get(m, "black"),
        )
        ax.set_title(PRETTY_MODEL.get(m, m), fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels(["Q1", "Q2", "Q3", "Q4"], fontsize=8)
        ax.grid(True, axis="y", alpha=0.25)
        ax.set_ylim(ymin, ymax)

    for j in range(n_models, len(panel_axes)):
        panel_axes[j].axis("off")

    fig.text(
        0.5,
        0.02,
        "Mistake-vulnerability quartile (weighted rank-based)",
        ha="center",
        fontsize=10,
    )
    fig.text(
        0.02,
        0.5,
        "Mean chance-corrected self-consistency",
        va="center",
        rotation="vertical",
        fontsize=10,
    )
    fig.tight_layout(rect=(0.03, 0.04, 1.0, 0.97))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    weight_by_q = {
        b: float(np.sum(wts[quartiles == b])) for b in (1, 2, 3, 4)
    }
    return {
        "n_rows_used": float(len(records)),
        "n_models": float(n_models),
        "ymin": ymin,
        "ymax": ymax,
        "w_Q1": weight_by_q[1],
        "w_Q2": weight_by_q[2],
        "w_Q3": weight_by_q[3],
        "w_Q4": weight_by_q[4],
    }


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"Input JSONL. Default: {DEFAULT_INPUT}",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help=f"Output PNG. Default: {DEFAULT_OUT}",
    )
    args = ap.parse_args()

    stats = build_figure(args.input, args.out)
    print(f"Wrote {args.out}")
    print(
        "n_rows_used={n_rows_used:.0f}  n_models={n_models:.0f}  "
        "y_range=[{ymin:.3f}, {ymax:.3f}]  "
        "weight_per_quartile=({w_Q1:.2f}, {w_Q2:.2f}, {w_Q3:.2f}, {w_Q4:.2f})".format(**stats)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
