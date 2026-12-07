"""Realised volatility at high frequency (H2.5).

Prices are logs. Sampling every delta seconds over a day of length T:

    RV(delta) = sum of squared returns on the grid, averaged over K grids shifted by delta / K
                (each a full estimate; the average has less sampling noise)

With microstructure noise (bid-ask bounce, ticks) of variance w^2 on each observed price,
E[RV] is about the true integrated variance plus 2 n w^2, so RV blows up as delta shrinks: the
signature plot. Two remedies:

* two-scale RV (Zhang, Mykland and Ait-Sahalia 2005), from all n observations:
      TSRV = RV_K - (n_bar / n) RV_all,   RV_K = (1/K) sum_i (x_{i+K} - x_i)^2,
      n_bar = (n - K + 1) / K
  and the noise variance w^2 ~ RV_all / (2 n);
* Hayashi and Yoshida (2005) covariance for two assets observed at different times: the sum
  of r^A_i r^B_j over every pair of return intervals that overlap. It needs no common grid, so
  it does not suffer the part of the Epps effect (correlations shrinking at short delta) that
  comes from assets trading at different moments. It does not fix delayed reactions: when one
  asset responds to the other a second later, their intervals do not overlap. ``lead_lag``
  shifts one clock to measure that.

A recording with breaks is cut into pieces, one per session span (``pieces``); each piece is
sampled on its own grids, so no return spans a break, and RV is summed over the pieces with
the time their grids cover (``rv_pieces``), for a variance per unit of time.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from quant_micro.errors import DataInputError, InvalidParameterError

Array = np.ndarray


def on_grid(ts: Array, logp: Array, grid: Array) -> Array:
    """The last observation at or before each grid time (NaN before the first)."""
    i = np.searchsorted(ts, grid, side="right") - 1
    out = np.where(i >= 0, logp[np.maximum(i, 0)], np.nan)
    return out.astype(float)


def _grids(start: int, end: int, step: int, k: int) -> list[Array]:
    if step <= 0 or k < 1 or end - start < 2 * step:
        raise InvalidParameterError("need step > 0, k >= 1 and at least two steps in the day")
    return [np.arange(start + j * step // k, end + 1, step) for j in range(k)]


def realised_variance(ts: Array, logp: Array, start: int, end: int, step: int,
                      k: int = 1) -> float:  # fmt: skip
    """RV with sampling ``step`` (same units as ``ts``), averaged over ``k`` shifted grids."""
    out = []
    for g in _grids(start, end, step, k):
        r = np.diff(on_grid(ts, logp, g))
        if np.isnan(r).any():
            raise DataInputError("no observation before the start of the window")
        out.append(float(np.sum(r**2)))
    return float(np.mean(out))


def returns_on_grid(ts: Array, logp: Array, start: int, end: int, step: int,
                    k: int = 1) -> list[Array]:  # fmt: skip
    return [np.diff(on_grid(ts, logp, g)) for g in _grids(start, end, step, k)]


def tsrv(logp: Array, k: int) -> tuple[float, float]:
    """Two-scale realised variance from every observation, and the noise variance estimate
    RV_all / (2 n). ``k``: the slow scale, in observations."""
    x = np.asarray(logp, float)
    n = x.size - 1
    if k < 2 or k >= n:
        raise InvalidParameterError("need 2 <= k < number of returns")
    rv_all = float(np.sum(np.diff(x) ** 2))
    rv_k = float(np.sum((x[k:] - x[:-k]) ** 2) / k)
    n_bar = (n - k + 1) / k
    return rv_k - n_bar / n * rv_all, rv_all / (2 * n)


def hayashi_yoshida(ta: Array, xa: Array, tb: Array, xb: Array) -> float:
    """Sum of r^A_i r^B_j over overlapping return intervals (t_{i-1}, t_i]. Each series must
    be in time order."""
    ra, rb = np.diff(xa), np.diff(xb)
    a0, a1, b0, b1 = ta[:-1], ta[1:], tb[:-1], tb[1:]
    if ra.size == 0 or rb.size == 0:
        raise DataInputError("need two or more observations of each asset")
    # B intervals overlapping (a0, a1]: those with b1 > a0 and b0 < a1, a contiguous run
    lo = np.searchsorted(b1, a0, side="right")
    hi = np.searchsorted(b0, a1, side="left")
    cum = np.concatenate([[0.0], np.cumsum(rb)])
    return float(np.sum(ra * (cum[np.maximum(hi, lo)] - cum[lo])))


def hy_correlation(ta: Array, xa: Array, tb: Array, xb: Array, var_a: float,
                   var_b: float) -> float:  # fmt: skip
    """HY covariance over noise-robust variances (e.g. TSRV): tick-by-tick RV would be
    swollen by noise and pull the correlation towards zero."""
    if var_a <= 0 or var_b <= 0:
        raise InvalidParameterError("variances must be positive")
    return float(hayashi_yoshida(ta, xa, tb, xb) / np.sqrt(var_a * var_b))


def lead_lag(ta: Array, xa: Array, tb: Array, xb: Array, shifts: Array) -> Array:
    """HY covariance with B's clock moved back by each shift (Hoffmann, Rosenbaum and Yoshida
    2013): a peak at a positive shift means B follows A by that much."""
    return np.array([hayashi_yoshida(ta, xa, tb - int(s), xb) for s in shifts])


def grid_correlation(ra: list[Array], rb: list[Array]) -> float:
    """Correlation of returns on a common grid, averaged over the shifted grids."""
    return float(np.mean([np.corrcoef(a, b)[0, 1] for a, b in zip(ra, rb, strict=True)]))


@dataclass(frozen=True)
class Piece:
    """The observations of one span, and the stretch [start, end] to sample: from the first
    observation inside the span to the span's end (the last one prevails until then)."""

    ts: Array
    x: Array
    start: int
    end: int


def pieces(ts: Array, x: Array, spans: Array) -> list[Piece]:
    """One piece per span [a, b) holding at least one observation, in time order. Spans must
    not overlap, so a time decides the session."""
    out = []
    for a, b in np.asarray(spans):
        i, j = np.searchsorted(ts, [a, b], side="left")
        if j > i:
            out.append(Piece(ts[i:j], x[i:j], int(ts[i]), int(b)))
    return out


def intersect(sa: Array, sb: Array) -> Array:
    """The overlaps of two lists of non-overlapping [start, end) spans."""
    out = [(max(a0, b0), min(a1, b1)) for a0, a1 in sa for b0, b1 in sb
           if max(a0, b0) < min(a1, b1)]  # fmt: skip
    return np.array(sorted(out), dtype=np.int64).reshape(-1, 2)


def rv_pieces(ps: list[Piece], step: int, k: int = 1) -> tuple[float, float, list[Array]]:
    """RV summed over the pieces long enough for two steps, the time the grids cover (ns,
    mean over the k shifted grids), and each grid's returns pooled over the pieces."""
    rv, covered = 0.0, 0.0
    pooled: list[list[Array]] = [[] for _ in range(k)]
    for p in ps:
        if p.end - p.start < 2 * step:
            continue
        grids = _grids(p.start, p.end, step, k)
        rets = [np.diff(on_grid(p.ts, p.x, g)) for g in grids]
        rv += float(np.mean([np.sum(r**2) for r in rets]))
        covered += float(np.mean([g[-1] - g[0] for g in grids]))
        for j, r in enumerate(rets):
            pooled[j].append(r)
    if covered == 0:
        raise DataInputError("no span is long enough for two steps")
    return rv, covered, [np.concatenate(r) for r in pooled]
