"""
fractional_logit.py

Papke-Wooldridge fractional-logit QMLE for an outcome y in [0, 1] with two
covariates (an "accuracy" regressor and a "consistency" regressor) plus an
intercept. Supports optional frequency weights and one-way cluster-robust
sandwich standard errors.

Model:
    E[y | X] = sigmoid(X beta)
    X = [1, x_acc, x_cc]

Estimation is IRLS on the logistic working model; inference uses a sandwich
variance matrix with the Bernoulli-variance bread and an optional one-way
cluster meat.

The same engine fits:
- the unweighted fractional logit (weights = 1), and
- the weighted fractional logit (weights = denom_w),
both of which are reported as the main-paper regression result for
Y_star ~ upstream_accuracy + chance_corrected_consistency.

This module is single-purpose and depends only on numpy + json (stdlib).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    out = np.empty_like(x, dtype=float)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def _norm_two_sided_p(z: float) -> float:
    return float(math.erfc(abs(z) / math.sqrt(2.0)))


def _cluster_meat_oneway(X: np.ndarray, v: np.ndarray, keys: List[Any]) -> np.ndarray:
    """One-way cluster sandwich meat: sum_g (sum_{i in g} x_i v_i)(...)^T."""
    p = X.shape[1]
    meat = np.zeros((p, p), dtype=float)
    buckets: Dict[Any, List[int]] = {}
    for i, k in enumerate(keys):
        buckets.setdefault(k, []).append(i)
    for idxs in buckets.values():
        Sg = np.sum(X[idxs] * v[idxs, None], axis=0)
        meat += np.outer(Sg, Sg)
    return meat


def _safe_inv(A: np.ndarray) -> np.ndarray:
    try:
        return np.linalg.inv(A)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(A)


def _read_jsonl(path: Path) -> List[dict]:
    rows: List[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def fit_fractional_logit(
    rows: Iterable[dict],
    *,
    y_col: str,
    x_acc_col: str,
    x_cc_col: str,
    weight_col: Optional[str] = None,
    cluster_col: Optional[str] = "concept",
    drop_model_substrings: Tuple[str, ...] = (),
    model_col: str = "model",
    max_iter: int = 100,
    tol: float = 1e-8,
) -> Dict[str, Any]:
    """Fit y ~ 1 + x_acc + x_cc via fractional-logit QMLE (IRLS).

    Parameters
    ----------
    rows               : iterable of dicts (one row per (model, concept))
    y_col              : column for the outcome y in [0, 1] (clipped if needed)
    x_acc_col          : column for the "accuracy" regressor
    x_cc_col           : column for the "consistency" regressor
    weight_col         : optional frequency-weight column; None => unweighted
    cluster_col        : optional column for one-way cluster-robust SEs
    drop_model_substrings : case-insensitive substrings of model id to drop
                            (defensive; checked-in data already excludes them)
    model_col          : column holding the model id (used for drop list)

    Returns
    -------
    dict with the fitted coefficients, sandwich SEs, two-sided p-values,
    average marginal effects (AMEs), N, weight summary, and IRLS diagnostics.
    """
    y: List[float] = []
    x_acc: List[float] = []
    x_cc: List[float] = []
    w: List[float] = []
    cluster_keys: List[Any] = []

    drop_set = tuple(s.lower() for s in drop_model_substrings)
    dropped = 0
    for r in rows:
        mstr = str(r.get(model_col, "")).lower()
        if any(s in mstr for s in drop_set):
            dropped += 1
            continue
        if any(k not in r or r[k] is None for k in (y_col, x_acc_col, x_cc_col)):
            continue

        yi = float(r[y_col])
        yi = min(1.0, max(0.0, yi))

        y.append(yi)
        x_acc.append(float(r[x_acc_col]))
        x_cc.append(float(r[x_cc_col]))

        if weight_col is None:
            wi = 1.0
        else:
            wi_raw = r.get(weight_col, None)
            wi = 1.0 if wi_raw is None else max(1e-8, float(wi_raw))
        w.append(wi)

        if cluster_col is not None:
            cluster_keys.append(r.get(cluster_col))

    y_arr = np.asarray(y, float)
    xa_arr = np.asarray(x_acc, float)
    xc_arr = np.asarray(x_cc, float)
    w_arr = np.asarray(w, float)
    n = len(y_arr)
    if n < 5:
        raise ValueError(f"Too few usable rows ({n}) after filtering (dropped={dropped}).")

    X = np.column_stack([np.ones(n), xa_arr, xc_arr])
    p = X.shape[1]

    beta = np.zeros(p, float)
    converged = False
    it = 0
    for it in range(max_iter):
        eta = X @ beta
        mu = _sigmoid(eta)
        W0 = np.clip(mu * (1.0 - mu), 1e-8, None)
        z_work = eta + (y_arr - mu) / W0
        W = w_arr * W0
        XtWX = X.T @ (X * W[:, None])
        XtWz = X.T @ (W * z_work)
        if np.linalg.matrix_rank(XtWX) == p:
            beta_new = np.linalg.solve(XtWX, XtWz)
        else:
            beta_new = np.linalg.lstsq(XtWX, XtWz, rcond=None)[0]
        if np.max(np.abs(beta_new - beta)) < tol:
            beta = beta_new
            converged = True
            break
        beta = beta_new

    eta = X @ beta
    mu = _sigmoid(eta)
    W0 = np.clip(mu * (1.0 - mu), 1e-8, None)
    W = w_arr * W0
    bread = _safe_inv(X.T @ (X * W[:, None]))

    v = w_arr * (y_arr - mu)
    if cluster_col is None:
        meat = (X * v[:, None]).T @ (X * v[:, None])
        cluster_str = "robust_no_clustering"
    else:
        meat = _cluster_meat_oneway(X, v, cluster_keys)
        cluster_str = f"oneway:{cluster_col}"
    cov = bread @ meat @ bread
    se = np.sqrt(np.maximum(0.0, np.diag(cov)))

    beta_acc = float(beta[1]); se_acc = float(se[1])
    beta_cc = float(beta[2]); se_cc = float(se[2])

    z_acc = beta_acc / (se_acc + 1e-12)
    z_cc = beta_cc / (se_cc + 1e-12)
    p_acc = _norm_two_sided_p(z_acc)
    p_cc = _norm_two_sided_p(z_cc)

    mean_mu1mu = float(np.average(mu * (1.0 - mu), weights=w_arr))
    ame_acc = mean_mu1mu * beta_acc
    ame_cc = mean_mu1mu * beta_cc

    return {
        "n_rows": int(n),
        "dropped_rows": int(dropped),
        "weight_col": weight_col,
        "cluster": cluster_str,
        "converged": bool(converged),
        "converged_iter": int(it + 1),
        "beta_intercept": float(beta[0]),
        "se_intercept": float(se[0]),
        "beta_upstream_accuracy": beta_acc,
        "se_upstream_accuracy": se_acc,
        "z_upstream_accuracy": float(z_acc),
        "p_upstream_accuracy": float(p_acc),
        "beta_chance_corrected_consistency": beta_cc,
        "se_chance_corrected_consistency": se_cc,
        "z_chance_corrected_consistency": float(z_cc),
        "p_chance_corrected_consistency": float(p_cc),
        "ame_upstream_accuracy": ame_acc,
        "ame_chance_corrected_consistency": ame_cc,
        "weight_summary": {
            "min": float(w_arr.min()),
            "median": float(np.median(w_arr)),
            "mean": float(w_arr.mean()),
            "max": float(w_arr.max()),
        },
    }


def fit_from_jsonl(jsonl_path: Path, **kwargs) -> Dict[str, Any]:
    """Convenience wrapper around `fit_fractional_logit` that reads a JSONL."""
    return fit_fractional_logit(_read_jsonl(jsonl_path), **kwargs)
