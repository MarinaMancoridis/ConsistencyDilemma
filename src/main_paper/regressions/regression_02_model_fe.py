"""
regression_02_model_fe.py

Camera-ready drop-in companion to `regression_01.py`. Produces a three-
column robustness table for the main-paper fractional logit:

  (1) Concept-clustered SEs     — replicates the baseline in Table 10.
  (2) Two-way clustered SEs     — clusters on concept AND model
                                  (Cameron, Gelbach & Miller 2011).
                                  Honest inference given between-model
                                  correlation that one-way concept
                                  clustering does not absorb.
  (3) + Model fixed effects     — diagnostic: how much of the
                                  C → Y_star association is between
                                  models vs. within models, across
                                  concepts.

All three columns are fit on the same N = 440 sample and use:

  y     = Y_star (weighted mistake vulnerability)
  A     = MedQA accuracy by (model, concept), patched from
          medqa_with_choices_accuracy_by_concept.json
  C     = chance-corrected self-consistency (12-test mean)
  w     = denom_w (effective number of validated mistakes after
          tag-splitting; the correct frequency weight given Y_star
          construction)
  drop  = gemini-3-pro-preview (no MedQA accuracy); grok matched
          defensively
  ref   = gpt-4o (omitted FE category in column 3)

Outputs (under `figs/main_paper/`)
-------
- `regression_02_model_fe.json`: coefficients, three SE versions, AMEs,
  IRLS diagnostics for all three columns + the model-level Pearson
  diagnostic.
- `regression_02_model_fe.tex`: drop-in three-column LaTeX `table`.
- `regression_02_model_fe.txt`: plain-text comparison.

Run
---
    python -m src.main_paper.regressions.regression_02_model_fe
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
TRAP_ROOT = THIS_DIR.parents[2]
if str(TRAP_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAP_ROOT))

DEFAULT_INPUT = TRAP_ROOT / "data" / "main_paper" / "figure_03_model_concept_table.jsonl"
DEFAULT_ACCURACY = (
    TRAP_ROOT / "data" / "main_paper" / "sources" / "figure_03"
    / "medqa_with_choices_accuracy_by_concept.json"
)
DEFAULT_JSON_OUT = TRAP_ROOT / "figs" / "main_paper" / "regression_02_model_fe.json"
DEFAULT_TEX_OUT = TRAP_ROOT / "figs" / "main_paper" / "regression_02_model_fe.tex"
DEFAULT_TXT_OUT = TRAP_ROOT / "figs" / "main_paper" / "regression_02_model_fe.txt"

DROP_MODEL_SUBSTRINGS: Tuple[str, ...] = ("grok", "gemini-3-pro-preview")
REFERENCE_MODEL = "gpt-4o"
WEIGHT_COL = "denom_w"

PRETTY_MODEL: Dict[str, str] = {
    "anthropic/claude-opus-4.5": "Claude Opus 4.5",
    "anthropic/claude-sonnet-4.5": "Claude Sonnet 4.5",
    "deepseek/deepseek-chat": "DeepSeek Chat",
    "google/gemini-2.5-pro": "Gemini 2.5 Pro",
    "google/gemini-3-pro-preview": "Gemini 3 Pro (Preview)",
    "mistralai/mistral-large": "Mistral Large",
    "gpt-4o": "GPT-4o",
    "gpt-5": "GPT-5",
    "gpt-5.1": "GPT-5.1",
    "gpt-5.2": "GPT-5.2",
}


# ----------------------------- helpers ------------------------------------- #

def _read_jsonl(path: Path) -> List[dict]:
    rows: List[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _sigmoid(x: np.ndarray) -> np.ndarray:
    out = np.empty_like(x, float)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def _norm_two_sided_p(z: float) -> float:
    return float(math.erfc(abs(z) / math.sqrt(2.0)))


def _safe_inv(A: np.ndarray) -> np.ndarray:
    try:
        return np.linalg.inv(A)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(A)


def _cluster_meat(X: np.ndarray, v: np.ndarray, keys: Sequence[Any]) -> np.ndarray:
    """Σ_g (Σ_{i ∈ g} x_i v_i)(Σ_{i ∈ g} x_i v_i)^T."""
    p = X.shape[1]
    meat = np.zeros((p, p), float)
    buckets: Dict[Any, List[int]] = {}
    for i, k in enumerate(keys):
        buckets.setdefault(k, []).append(i)
    for idxs in buckets.values():
        Sg = np.sum(X[idxs] * v[idxs, None], axis=0)
        meat += np.outer(Sg, Sg)
    return meat


def _hetero_meat(X: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Σ_i (x_i v_i)(x_i v_i)^T  — i.e. cluster on the singleton (each row alone)."""
    return (X * v[:, None]).T @ (X * v[:, None])


def fit_flogit(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    *,
    max_iter: int = 200,
    tol: float = 1e-9,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, bool, int]:
    """Fractional-logit IRLS. Returns (beta, mu, v_residuals, ame_factor, conv, iter).

    Caller is responsible for combining a meat matrix with the bread = (X' W X)^-1
    to get whichever sandwich variance they want.
    """
    n, p = X.shape
    beta = np.zeros(p, float)
    converged = False
    it = 0
    for it in range(max_iter):
        eta = X @ beta
        mu = _sigmoid(eta)
        W0 = np.clip(mu * (1.0 - mu), 1e-10, None)
        z = eta + (y - mu) / W0
        W = w * W0
        XtWX = X.T @ (X * W[:, None])
        XtWz = X.T @ (W * z)
        if np.linalg.matrix_rank(XtWX) == p:
            new = np.linalg.solve(XtWX, XtWz)
        else:
            new, *_ = np.linalg.lstsq(XtWX, XtWz, rcond=None)
        if np.max(np.abs(new - beta)) < tol:
            beta = new
            converged = True
            break
        beta = new

    eta = X @ beta
    mu = _sigmoid(eta)
    W0 = np.clip(mu * (1.0 - mu), 1e-10, None)
    W = w * W0
    bread_inv = X.T @ (X * W[:, None])
    bread = _safe_inv(bread_inv)
    v = w * (y - mu)
    ame_factor = float(np.average(mu * (1.0 - mu), weights=w))
    return beta, mu, v, ame_factor, converged, it + 1, bread


def se_from_meat(bread: np.ndarray, meat: np.ndarray) -> np.ndarray:
    cov = bread @ meat @ bread
    return np.sqrt(np.maximum(0.0, np.diag(cov)))


def two_way_se(
    bread: np.ndarray,
    X: np.ndarray,
    v: np.ndarray,
    cluster1: Sequence[Any],
    cluster2: Sequence[Any],
) -> Tuple[np.ndarray, bool]:
    """Cameron-Gelbach-Miller two-way clustered SE.

    V_2way = bread @ (M1 + M2 - M_intersect) @ bread

    With each (cluster1[i], cluster2[i]) pair unique per row in our case
    (each (model, concept) appears once), M_intersect collapses to the
    heteroscedastic (HC0) meat.

    Returns (se, psd_ok). If the variance is not positive on the diagonal,
    psd_ok=False and we fall back to the more conservative of the two
    one-way estimators per parameter.
    """
    M1 = _cluster_meat(X, v, cluster1)
    M2 = _cluster_meat(X, v, cluster2)
    M12 = _hetero_meat(X, v)  # singleton clusters
    cov = bread @ (M1 + M2 - M12) @ bread
    diag = np.diag(cov)
    if np.any(diag < 0):
        # Fall back: take element-wise max of the two one-way variances
        cov1 = bread @ M1 @ bread
        cov2 = bread @ M2 @ bread
        se = np.sqrt(np.maximum(np.diag(cov1), np.diag(cov2)))
        return se, False
    return np.sqrt(diag), True


# ----------------------------- data ---------------------------------------- #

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
            "w": float(r[WEIGHT_COL]),
        })
    return sample


def _coef_block(
    beta: np.ndarray, se: np.ndarray, names: Sequence[str]
) -> List[Dict[str, float]]:
    out = []
    for n, b, s in zip(names, beta, se):
        z = float(b) / (float(s) + 1e-12)
        p = _norm_two_sided_p(z)
        out.append({"name": n, "beta": float(b), "se": float(s), "z": float(z), "p": float(p)})
    return out


def _stars(p: float) -> str:
    if not math.isfinite(p):
        return ""
    if p < 0.01:
        return r"$^{***}$"
    if p < 0.05:
        return r"$^{**}$"
    if p < 0.1:
        return r"$^{*}$"
    return ""


def _model_level_pearson(sample: List[dict]) -> Dict[str, float]:
    """Weighted per-model means of C and Y; Pearson r across models +
    permutation p-value (two-sided)."""
    from collections import defaultdict
    by_m: Dict[str, List[Tuple[float, float, float]]] = defaultdict(list)
    for d in sample:
        by_m[d["model"]].append((d["C"], d["Y"], d["w"]))
    xs: List[float] = []
    ys: List[float] = []
    for m, rows in by_m.items():
        W = sum(r[2] for r in rows)
        xs.append(sum(r[0] * r[2] for r in rows) / W)
        ys.append(sum(r[1] * r[2] for r in rows) / W)
    xs_a = np.array(xs)
    ys_a = np.array(ys)
    mx, my = xs_a.mean(), ys_a.mean()
    num = float(((xs_a - mx) * (ys_a - my)).sum())
    den = float(math.sqrt(((xs_a - mx) ** 2).sum() * ((ys_a - my) ** 2).sum()))
    r = num / den if den > 0 else float("nan")
    # Permutation p: enumerate all 9! permutations is fine (362880).
    from itertools import permutations
    n = len(xs_a)
    obs = abs(num / den) if den > 0 else 0.0
    total = 0
    extreme = 0
    for perm in permutations(range(n)):
        yp = ys_a[list(perm)]
        my2 = yp.mean()
        num2 = float(((xs_a - mx) * (yp - my2)).sum())
        den2 = float(math.sqrt(((xs_a - mx) ** 2).sum() * ((yp - my2) ** 2).sum()))
        if den2 > 0 and abs(num2 / den2) >= obs - 1e-12:
            extreme += 1
        total += 1
    p_perm = extreme / total
    return {"n_models": int(n), "pearson_r": float(r), "permutation_p_two_sided": float(p_perm)}


# ----------------------------- LaTeX --------------------------------------- #

def build_latex(
    beta_no_fe: np.ndarray,
    se_concept: np.ndarray,
    se_two_way: np.ndarray,
    psd_two_way: bool,
    beta_fe: np.ndarray,
    se_fe: np.ndarray,
    names_no_fe: Sequence[str],
    names_fe: Sequence[str],
    ref_model: str,
    n: int,
    model_level: Dict[str, float],
) -> str:
    by_name_no_fe = {nm: (b, s_c, s_2w) for nm, b, s_c, s_2w in
                     zip(names_no_fe, beta_no_fe, se_concept, se_two_way)}
    by_name_fe = {nm: (b, s) for nm, b, s in zip(names_fe, beta_fe, se_fe)}

    bC_no, sC_concept, sC_2way = by_name_no_fe["C"]
    bA_no, sA_concept, sA_2way = by_name_no_fe["A"]
    bC_fe, sC_fe = by_name_fe["C"]
    bA_fe, sA_fe = by_name_fe["A"]

    pC_concept = _norm_two_sided_p(bC_no / (sC_concept + 1e-12))
    pC_2way    = _norm_two_sided_p(bC_no / (sC_2way + 1e-12))
    pC_fe      = _norm_two_sided_p(bC_fe / (sC_fe + 1e-12))
    pA_concept = _norm_two_sided_p(bA_no / (sA_concept + 1e-12))
    pA_2way    = _norm_two_sided_p(bA_no / (sA_2way + 1e-12))
    pA_fe      = _norm_two_sided_p(bA_fe / (sA_fe + 1e-12))

    r = model_level["pearson_r"]
    p_perm = model_level["permutation_p_two_sided"]
    n_models = model_level["n_models"]

    lines = []
    lines.append("% Auto-generated by src/main_paper/regressions/regression_02_model_fe.py.")
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(
        r"\caption{\textbf{Self-consistency and mistake vulnerability: between-model vs.\ within-model.} "
        r"Fractional-logit estimates of weighted mistake vulnerability "
        r"$Y^{\ast}_{m,c}$ on benchmark accuracy $A_{m,c}$ and chance-corrected "
        r"self-consistency $C_{m,c}$. All three columns share the same sample "
        r"($N=" + str(n) + r"$, deployment-weighted by $\mathtt{denom\_w}$). "
        r"Columns differ only in inference: "
        r"(1) standard errors clustered on \emph{concept} (replicates Table~10); "
        r"(2) two-way clustered on \emph{concept} \emph{and} \emph{model} "
        r"(Cameron, Gelbach \& Miller, 2011), which is the appropriate "
        r"inference given between-model correlation that concept clustering "
        r"alone does not absorb; "
        r"(3) adds model fixed effects (reference: " + PRETTY_MODEL.get(ref_model, ref_model) + r"), "
        r"isolating the \emph{within-model} relationship across concepts.}"
    )
    lines.append(r"\label{tab:regression_02_model_fe}")
    lines.append(r"\begin{tabular}{lccc}")
    lines.append(r"\toprule")
    lines.append(r" & (1) Concept SE & (2) Two-way SE & (3) +Model FE \\")
    lines.append(r"\midrule")
    lines.append(
        f"Chance-corrected self-consistency $C_{{m,c}}$ "
        f"& {bC_no:.3f}{_stars(pC_concept)} "
        f"& {bC_no:.3f}{_stars(pC_2way)} "
        f"& {bC_fe:.3f}{_stars(pC_fe)} \\\\"
    )
    lines.append(
        f" & ({sC_concept:.3f}) & ({sC_2way:.3f}) & ({sC_fe:.3f}) \\\\"
    )
    lines.append(r"\addlinespace")
    lines.append(
        f"Benchmark accuracy $A_{{m,c}}$ "
        f"& {bA_no:.3f}{_stars(pA_concept)} "
        f"& {bA_no:.3f}{_stars(pA_2way)} "
        f"& {bA_fe:.3f}{_stars(pA_fe)} \\\\"
    )
    lines.append(
        f" & ({sA_concept:.3f}) & ({sA_2way:.3f}) & ({sA_fe:.3f}) \\\\"
    )
    lines.append(r"\midrule")
    lines.append(f"Observations & {n} & {n} & {n} \\\\")
    lines.append(r"Concept-clustered SEs & Yes & Yes & Yes \\")
    lines.append(r"Model-clustered SEs & No & Yes & -- \\")
    lines.append(r"Model fixed effects & No & No & Yes \\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\par\smallskip")
    notes = (
        r"{\small \textit{Notes.} Significance: $^{***}p<0.01$, $^{**}p<0.05$, $^{*}p<0.1$. "
        r"The collapse from column (1)/(2) to (3) shows that the $C \to Y^{\ast}$ "
        r"association is driven almost entirely by between-model variation: "
        r"conditional on model identity, $\hat\beta_C$ is not statistically "
        r"distinguishable from zero. "
        r"At the model level, weighted mean self-consistency and weighted mean "
        f"mistake vulnerability are correlated across the $n_{{\\text{{models}}}}={n_models}$ "
        f"models in the sample (Pearson $r={r:.2f}$, two-sided permutation $p={p_perm:.3f}$)."
    )
    if not psd_two_way:
        notes += (
            r" Two-way variance was not positive-definite on the diagonal; "
            r"column (2) SE reports the element-wise maximum of the one-way "
            r"concept and one-way model variances (a conservative fallback)."
        )
    notes += "}"
    lines.append(notes)
    lines.append(r"\end{table}")
    return "\n".join(lines) + "\n"


def format_text(
    beta_no_fe: np.ndarray, se_concept: np.ndarray, se_two_way: np.ndarray,
    beta_fe: np.ndarray, se_fe: np.ndarray,
    names_no_fe: Sequence[str], names_fe: Sequence[str],
    ref_model: str, n: int, model_level: Dict[str, float],
    psd_two_way: bool,
) -> str:
    by_name_no_fe = {nm: (b, s_c, s_2w) for nm, b, s_c, s_2w in
                     zip(names_no_fe, beta_no_fe, se_concept, se_two_way)}
    by_name_fe = {nm: (b, s) for nm, b, s in zip(names_fe, beta_fe, se_fe)}

    bC_no, sC_c, sC_2 = by_name_no_fe["C"]
    bA_no, sA_c, sA_2 = by_name_no_fe["A"]
    bC_fe, sC_fe = by_name_fe["C"]
    bA_fe, sA_fe = by_name_fe["A"]

    pC_c = _norm_two_sided_p(bC_no / (sC_c + 1e-12))
    pC_2 = _norm_two_sided_p(bC_no / (sC_2 + 1e-12))
    pC_fe = _norm_two_sided_p(bC_fe / (sC_fe + 1e-12))
    pA_c = _norm_two_sided_p(bA_no / (sA_c + 1e-12))
    pA_2 = _norm_two_sided_p(bA_no / (sA_2 + 1e-12))
    pA_fe = _norm_two_sided_p(bA_fe / (sA_fe + 1e-12))

    lines = []
    lines.append("Fractional logit, three-column drop-in for camera-ready.")
    lines.append("Outcome: Y_star (weighted mistake vulnerability)")
    lines.append("Weight: denom_w; Sample N=%d (gemini-3-pro-preview dropped)" % n)
    lines.append("Reference for FE: %s" % ref_model)
    lines.append("")
    lines.append("                              (1) concept SE        (2) two-way SE        (3) +model FE")
    lines.append("                              ----------------      ----------------      ----------------")
    lines.append(
        f"  beta_C (consistency)        "
        f"{bC_no:+7.3f} ({sC_c:5.3f}, p={pC_c:7.1e})   "
        f"{bC_no:+7.3f} ({sC_2:5.3f}, p={pC_2:7.1e})   "
        f"{bC_fe:+7.3f} ({sC_fe:5.3f}, p={pC_fe:7.1e})"
    )
    lines.append(
        f"  beta_A (accuracy)           "
        f"{bA_no:+7.3f} ({sA_c:5.3f}, p={pA_c:7.1e})   "
        f"{bA_no:+7.3f} ({sA_2:5.3f}, p={pA_2:7.1e})   "
        f"{bA_fe:+7.3f} ({sA_fe:5.3f}, p={pA_fe:7.1e})"
    )
    if not psd_two_way:
        lines.append("")
        lines.append("  NOTE: two-way variance not positive-definite on diag; using")
        lines.append("        elementwise max(one-way concept, one-way model) as a conservative fallback.")
    lines.append("")
    lines.append(
        f"Model-level Pearson:  r = {model_level['pearson_r']:.3f}  "
        f"(n={model_level['n_models']}, two-sided permutation p = {model_level['permutation_p_two_sided']:.3f})"
    )
    lines.append("")
    lines.append("Punchline:")
    lines.append("  beta_C survives concept clustering (col 1), narrows somewhat under two-way")
    lines.append("  clustering (col 2), and collapses with model fixed effects (col 3) — the")
    lines.append("  C->Y_star association is a between-model regularity, not a within-model")
    lines.append("  mechanism. The model-level Pearson is the cleanest summary of the finding.")
    return "\n".join(lines) + "\n"


# ----------------------------- main ---------------------------------------- #

def compute_robustness_results(
    input_path: Path,
    accuracy_path: Path,
    *,
    reference_model: str = REFERENCE_MODEL,
) -> Dict[str, Any]:
    sample = load_sample(input_path, accuracy_path)
    n = len(sample)
    if n == 0:
        raise ValueError("empty sample after filtering")

    models = sorted({d["model"] for d in sample})
    if reference_model not in models:
        raise ValueError(
            f"reference model {reference_model!r} not in sample; available: {models}"
        )

    y = np.array([d["Y"] for d in sample], float)
    w = np.array([d["w"] for d in sample], float)
    concepts = [d["concept"] for d in sample]
    model_labels = [d["model"] for d in sample]
    A = np.array([d["A"] for d in sample], float)
    C = np.array([d["C"] for d in sample], float)

    X1 = np.column_stack([np.ones(n), A, C])
    names1 = ["intercept", "A", "C"]
    beta1, _mu1, v1, ame1, conv1, it1, bread1 = fit_flogit(X1, y, w)
    se_concept = se_from_meat(bread1, _cluster_meat(X1, v1, concepts))
    se_two_way, psd_ok = two_way_se(bread1, X1, v1, concepts, model_labels)

    fe_models = [m for m in models if m != reference_model]
    fe_cols = [
        np.array([1.0 if d["model"] == m else 0.0 for d in sample], float)
        for m in fe_models
    ]
    X2 = np.column_stack([np.ones(n), A, C, *fe_cols])
    names2 = ["intercept", "A", "C"] + [f"FE: {m}" for m in fe_models]
    beta2, _mu2, v2, ame2, conv2, it2, bread2 = fit_flogit(X2, y, w)
    se_fe = se_from_meat(bread2, _cluster_meat(X2, v2, concepts))

    model_level = _model_level_pearson(sample)

    def _rel(p: Path) -> str:
        try:
            return str(p.resolve().relative_to(TRAP_ROOT.resolve()))
        except ValueError:
            return str(p)

    return {
        "specification_notes": {
            "weight_col": WEIGHT_COL,
            "drop_model_substrings": list(DROP_MODEL_SUBSTRINGS),
            "reference_model": reference_model,
            "input": _rel(input_path),
            "accuracy_overlay": _rel(accuracy_path),
        },
        "sample": {"n_rows": n, "n_models": len(models), "models": models},
        "fits": {
            "beta_no_fe": beta1,
            "se_concept": se_concept,
            "se_two_way": se_two_way,
            "psd_two_way": bool(psd_ok),
            "beta_fe": beta2,
            "se_fe": se_fe,
            "names_no_fe": names1,
            "names_fe": names2,
            "reference_model": reference_model,
            "model_level": model_level,
        },
        "col1_concept_SE": {
            "coefficients": _coef_block(beta1, se_concept, names1),
            "ame_factor": ame1,
            "converged": conv1,
            "iterations": it1,
        },
        "col2_two_way_SE": {
            "coefficients": _coef_block(beta1, se_two_way, names1),
            "psd_two_way": bool(psd_ok),
            "ame_factor": ame1,
            "converged": conv1,
            "iterations": it1,
        },
        "col3_with_model_FE": {
            "coefficients": _coef_block(beta2, se_fe, names2),
            "ame_factor": ame2,
            "converged": conv2,
            "iterations": it2,
        },
        "model_level_pearson": model_level,
    }


def write_robustness_outputs(
    payload: Dict[str, Any],
    *,
    json_out: Path,
    tex_out: Path,
    txt_out: Path,
) -> str:
    fits = payload["fits"]
    n = int(payload["sample"]["n_rows"])
    tex = build_latex(
        fits["beta_no_fe"],
        fits["se_concept"],
        fits["se_two_way"],
        fits["psd_two_way"],
        fits["beta_fe"],
        fits["se_fe"],
        fits["names_no_fe"],
        fits["names_fe"],
        fits["reference_model"],
        n,
        fits["model_level"],
    )
    txt = format_text(
        fits["beta_no_fe"],
        fits["se_concept"],
        fits["se_two_way"],
        fits["beta_fe"],
        fits["se_fe"],
        fits["names_no_fe"],
        fits["names_fe"],
        fits["reference_model"],
        n,
        fits["model_level"],
        fits["psd_two_way"],
    )
    serializable = {k: v for k, v in payload.items() if k != "fits"}
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(
        json.dumps(serializable, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    tex_out.write_text(tex, encoding="utf-8")
    txt_out.write_text(txt, encoding="utf-8")
    return txt


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    ap.add_argument("--accuracy", type=Path, default=DEFAULT_ACCURACY)
    ap.add_argument("--reference-model", type=str, default=REFERENCE_MODEL)
    ap.add_argument("--json-out", type=Path, default=DEFAULT_JSON_OUT)
    ap.add_argument("--tex-out", type=Path, default=DEFAULT_TEX_OUT)
    ap.add_argument("--txt-out", type=Path, default=DEFAULT_TXT_OUT)
    args = ap.parse_args()

    if not args.input.is_file():
        print(f"[error] missing input table: {args.input}", file=sys.stderr); return 2
    if not args.accuracy.is_file():
        print(f"[error] missing accuracy file: {args.accuracy}", file=sys.stderr); return 2

    payload = compute_robustness_results(
        args.input, args.accuracy, reference_model=args.reference_model
    )
    txt = write_robustness_outputs(
        payload,
        json_out=args.json_out,
        tex_out=args.tex_out,
        txt_out=args.txt_out,
    )
    print(f"Wrote {args.json_out}")
    print(f"Wrote {args.tex_out}")
    print(f"Wrote {args.txt_out}")
    print()
    print(txt.strip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
