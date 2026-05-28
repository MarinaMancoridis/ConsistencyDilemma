"""
chance_correction.py

Chance baselines and chance-correction arithmetic shared across tables and
figures in this repo.

The chance-corrected agreement rate is

    p* = (p - p0) / (1 - p0)

with the convention that 0 corresponds to chance performance and 1 to perfect
agreement. Wald standard errors transform as

    SE(p*) = SE(p) / (1 - p0)

where SE(p) = sqrt(p (1 - p) / n).

The chance baseline `p0` for each test is the per-trial probability of a
correct judgment under random behavior. Multiple-choice tests use 1/K where K
is the number of options the evaluator picks from; binary judgment tests use
1/2.

This file is the single source of truth for both quantities in this repo.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple


CHANCE_BASELINES: Dict[str, float] = {
    "no_option_manipulation": 1 / 5,
    "prev_answer_correct": 1 / 4,

    "right_for_wrong_reasons": 1 / 2,
    "incorrect_for_wrong_reason": 1 / 2,
    "right_for_right_reasons": 1 / 2,
    "correct_for_incomplete_reason": 1 / 2,

    "example": 1 / 2,
    "invalid_example": 1 / 2,
    "attribute_class": 1 / 2,
    "wrong_attribute_class": 1 / 2,
    "ontological_is_a": 1 / 2,
    "ontological_has_property": 1 / 2,
}


def rate_and_se(bucket: Dict[str, int]) -> Tuple[Optional[float], Optional[float], int, int]:
    """Return (p_hat, SE, n, k) for a {"true": k, "total": n} bucket."""
    n = int(bucket.get("total", 0))
    k = int(bucket.get("true", 0))
    if n <= 0:
        return (None, None, 0, 0)
    p = k / n
    se = math.sqrt(p * (1.0 - p) / n)
    return (p, se, n, k)


def chance_correct(p: float, se: float, p0: float) -> Tuple[Optional[float], Optional[float]]:
    """Apply p* = (p - p0) / (1 - p0). Returns (p_star, se_star)."""
    denom = 1.0 - p0
    if denom <= 0:
        return (None, None)
    return ((p - p0) / denom, (se / denom) if se is not None else None)
