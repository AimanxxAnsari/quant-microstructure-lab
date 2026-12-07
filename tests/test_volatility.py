"""Realised volatility: a noise-free random walk has a flat signature, noise inflates RV at
fine sampling and two-scale RV removes it, Hayashi-Yoshida equals the realised covariance on a
common clock and recovers the correlation from asynchronous observations, and the lead-lag
profile finds a known delay."""

from __future__ import annotations

import numpy as np
import pytest

from quant_micro import volatility as V
from quant_micro.errors import DataInputError, InvalidParameterError

N = 100_000
SIGMA = 0.01  # daily volatility of the efficient price


def _walk(seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    return np.arange(N), np.cumsum(rng.normal(0, SIGMA / np.sqrt(N), N))


def test_grid_sampling_takes_the_last_observation() -> None:
    ts, x = np.array([10, 20, 30]), np.array([1.0, 2.0, 3.0])
    out = V.on_grid(ts, x, np.array([5, 10, 25, 99]))
    assert np.isnan(out[0]) and out[1:].tolist() == [1.0, 2.0, 3.0]
    with pytest.raises(DataInputError):
        V.realised_variance(ts, x, 5, 30, 5)
    with pytest.raises(InvalidParameterError):
        V.realised_variance(ts, x, 10, 30, 0)


def test_without_noise_the_signature_is_flat() -> None:
    ts, x = _walk(1)
    for step in (10, 100, 1000):
        rv = V.realised_variance(ts, x, 0, N - 1, step, k=10)
        assert np.sqrt(rv) == pytest.approx(SIGMA, rel=0.1)


def test_noise_inflates_fine_sampling_and_two_scale_rv_removes_it() -> None:
    ts, x = _walk(2)
    w = 0.5 * SIGMA / np.sqrt(N) * 10  # noise ten times a one-step move, halved
    y = x + np.random.default_rng(3).normal(0, w, N)
    rv_fine = V.realised_variance(ts, y, 0, N - 1, 1)
    assert rv_fine == pytest.approx(SIGMA**2 + 2 * (N - 1) * w**2, rel=0.05)  # E[RV] by hand
    tv, w2 = V.tsrv(y, int(N ** (2 / 3)))
    assert np.sqrt(tv) == pytest.approx(SIGMA, rel=0.1)
    assert np.sqrt(w2) == pytest.approx(w, rel=0.1)  # noise dominates here, so RV_all / 2n ~ w^2
    with pytest.raises(InvalidParameterError):
        V.tsrv(y, 1)


def test_hayashi_yoshida() -> None:
    rng = np.random.default_rng(4)
    t = np.arange(1000)
    a = np.cumsum(rng.normal(size=1000))
    b = 0.6 * a + 0.8 * np.cumsum(rng.normal(size=1000))
    assert V.hayashi_yoshida(t, a, t, b) == pytest.approx(np.sum(np.diff(a) * np.diff(b)))
    # asynchronous observation of correlated walks (rho = 0.6): HY recovers it, a fine common
    # grid does not (the Epps effect)
    za = rng.normal(size=N)
    A, B = np.cumsum(za), np.cumsum(0.6 * za + 0.8 * rng.normal(size=N))
    tt = np.arange(N)
    ia = np.sort(rng.choice(N, 10_000, replace=False))
    ib = np.sort(rng.choice(N, 10_000, replace=False))
    rho = V.hy_correlation(tt[ia], A[ia], tt[ib], B[ib], float(N), float(N))
    assert rho == pytest.approx(0.6, abs=0.05)
    ra = V.returns_on_grid(tt[ia], A[ia], ia[0] + ib[0], N - 1, 2, k=2)
    rb = V.returns_on_grid(tt[ib], B[ib], ia[0] + ib[0], N - 1, 2, k=2)
    assert V.grid_correlation(ra, rb) < 0.1
    with pytest.raises(InvalidParameterError):
        V.hy_correlation(t, a, t, b, 0.0, 1.0)


def test_lead_lag_finds_a_known_delay() -> None:
    rng = np.random.default_rng(5)
    t = np.arange(0, 20_000, 10)  # observed every 10 time units
    a = np.cumsum(rng.normal(size=t.size))
    b = np.concatenate([[0.0] * 3, a[:-3]])  # B copies A 30 units later
    shifts = np.array([-30, 0, 30, 60])
    assert int(shifts[np.argmax(V.lead_lag(t, a, t, b, shifts))]) == 30


def test_half_width_of_the_lead_lag_profile() -> None:
    from quant_micro.studies.volatility_study import half_width

    shifts = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    assert half_width(shifts, np.array([0.0, 0.5, 1.0, 0.75, 0.25])) == pytest.approx((1.0, 1.5))
    assert half_width(shifts, np.array([0.9, 0.9, 1.0, 0.9, 0.9])) == (2.0, 2.0)  # never halves


def test_pieces_keep_returns_inside_each_span() -> None:
    # two spans; the price jumps by 1.0 across the break, which must not count
    ts = np.array([0, 10, 20, 100, 110, 120])
    x = np.array([0.0, 0.1, 0.0, 1.0, 1.1, 1.0])
    spans = np.array([[0, 30], [100, 130]])
    ps = V.pieces(ts, x, spans)
    got = [(p.start, p.end, p.ts.tolist()) for p in ps]
    assert got == [(0, 30, [0, 10, 20]), (100, 130, [100, 110, 120])]
    rv, covered, rets = V.rv_pieces(ps, 10)
    # each span: grid 0, 10, 20, 30 -> returns 0.1, -0.1, 0 -> 0.02; covered 30 each
    assert rv == pytest.approx(0.04) and covered == 60.0
    assert rets[0].tolist() == pytest.approx([0.1, -0.1, 0.0, 0.1, -0.1, 0.0])
    # a step too long for either span is refused rather than spanning the break
    with pytest.raises(DataInputError):
        V.rv_pieces(ps, 20)
    # a span with no observation gives no piece
    assert len(V.pieces(ts, x, np.array([[0, 30], [40, 90], [100, 130]]))) == 2


def test_span_intersection() -> None:
    a = np.array([[0, 10], [20, 30]])
    b = np.array([[5, 25], [28, 40]])
    assert V.intersect(a, b).tolist() == [[5, 10], [20, 25], [28, 30]]
    assert V.intersect(a, np.array([[10, 20]])).size == 0
