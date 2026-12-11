"""Fitting laws across stocks (H6, ADR-0023): power laws in logs, a robust check, intervals
from resampling whole stocks, and the stability rule across days.

The choices were made in the H6 brainstorm (2026-12-11):

* the headline is ordinary least squares on logs; Theil-Sen (the median of pairwise slopes)
  is reported beside it as a check that a few stocks do not drive the slope;
* 95% intervals come from resampling stocks with replacement, each stock with all of its
  days, because a stock's days are not independent;
* a day counts as stable if its slope lies within 1.96 sqrt(se_day^2 + se_pooled^2) of the
  pooled slope.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from quant_micro.errors import DataInputError, InvalidParameterError

Z95 = 1.959963984540054
SEED = 20261211


@dataclass(frozen=True)
class Fit:
    slope: float
    intercept: float
    r2: float
    n: int


def _check(x: np.ndarray, y: np.ndarray, at_least: int = 3) -> None:
    if x.shape != y.shape or x.ndim != 1:
        raise DataInputError(f"x and y must be 1-d and the same length: {x.shape}, {y.shape}")
    if len(x) < at_least:
        raise DataInputError(f"need at least {at_least} points, got {len(x)}")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise DataInputError("x and y must be finite (take logs only of positive values)")
    if np.ptp(x) == 0:
        raise DataInputError("x does not vary: no slope to fit")


def ols(x: np.ndarray, y: np.ndarray) -> Fit:
    """y = a + b x by least squares."""
    _check(x, y)
    b, a = np.polyfit(x, y, 1)
    # R^2 is undefined when y does not vary (every point on the line): NaN, said plainly
    r2 = float(np.corrcoef(x, y)[0, 1] ** 2) if np.ptp(y) > 0 else float("nan")
    return Fit(float(b), float(a), r2, len(x))


def theil_sen(x: np.ndarray, y: np.ndarray, pairs: int = 400_000, seed: int = SEED) -> float:
    """Median of pairwise slopes. With more than ``pairs`` pairs, the median over that many
    pairs drawn at random (seeded), since all pairs of 15,000 points do not fit in memory."""
    _check(x, y)
    n = len(x)
    if n * (n - 1) // 2 <= pairs:
        i, j = np.triu_indices(n, 1)
    else:
        rng = np.random.default_rng(seed)
        i, j = rng.integers(0, n, pairs), rng.integers(0, n, pairs)
    keep = x[i] != x[j]
    return float(np.median((y[j][keep] - y[i][keep]) / (x[j][keep] - x[i][keep])))


def bootstrap_by_group(groups: np.ndarray, stat: Callable[[np.ndarray], float],
                       n: int = 2000, seed: int = SEED) -> tuple[float, float, float]:  # fmt: skip
    """(standard error, 2.5% and 97.5% quantiles) of ``stat(rows)`` when whole groups (stocks)
    are drawn with replacement. ``stat`` takes an array of row indices."""
    if n < 100:
        raise InvalidParameterError(f"use at least 100 resamples, got {n}")
    labels, inverse = np.unique(groups, return_inverse=True)
    if len(labels) < 10:
        raise DataInputError(f"need at least 10 groups to resample, got {len(labels)}")
    members = [np.flatnonzero(inverse == g) for g in range(len(labels))]
    rng = np.random.default_rng(seed)
    draws = np.empty(n)
    for k in range(n):
        pick = rng.integers(0, len(labels), len(labels))
        draws[k] = stat(np.concatenate([members[g] for g in pick]))
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return float(draws.std(ddof=1)), float(lo), float(hi)


def stable(day_slope: float, day_se: float, pooled_slope: float, pooled_se: float) -> bool:
    """The pre-registered stability rule (see the module docstring)."""
    return abs(day_slope - pooled_slope) <= Z95 * float(np.hypot(day_se, pooled_se))


def binned_means(x: np.ndarray, y: np.ndarray, weights: np.ndarray,
                 edges: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:  # fmt: skip
    """Weighted mean of y in each bin of x: (bin centre of x, mean of y, total weight); bins
    with no weight are dropped."""
    idx = np.digitize(x, edges) - 1
    ok = (idx >= 0) & (idx < len(edges) - 1)
    w = np.bincount(idx[ok], weights=weights[ok], minlength=len(edges) - 1)
    wy = np.bincount(idx[ok], weights=(weights * y)[ok], minlength=len(edges) - 1)
    centre = 0.5 * (edges[:-1] + edges[1:])
    has = w > 0
    return centre[has], wy[has] / w[has], w[has]
