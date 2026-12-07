"""Order-flow imbalance: e_n on each kind of quote change worked by hand, interval sums and
mid changes on a handmade tape, and least squares with known answers."""

from __future__ import annotations

import numpy as np
import pytest

from quant_micro import ofi
from quant_micro.errors import InvalidParameterError
from tests.test_signs import _tape


def _quotes(rows: list[tuple[int, int, int, int]]) -> dict[str, np.ndarray]:
    a = np.array(rows, dtype=np.int64)
    return {"bid": a[:, 0], "bid_size": a[:, 1], "ask": a[:, 2], "ask_size": a[:, 3]}


def test_each_kind_of_change() -> None:
    q = _quotes([
        (100, 5, 101, 7),
        (100, 8, 101, 7),  # bid queue grows by 3: +3
        (99, 4, 101, 7),  # bid falls: the old bid queue (8) left: -8
        (100, 2, 101, 7),  # bid rises: the new queue (2) arrived: +2
        (100, 2, 101, 9),  # ask queue grows by 2: -2
        (100, 2, 102, 6),  # ask rises: the old ask queue (9) left: +9
        (100, 2, 101, 3),  # ask falls: the new ask queue (3) arrived: -3
        (0, 0, 101, 3),  # bid side empties: no contribution
    ])  # fmt: skip
    assert ofi.contributions(q).tolist() == [0, 3, -8, 2, -2, 9, -3, 0]


def test_intervals_sum_contributions_and_measure_the_mid() -> None:
    # quotes at t = 0, 5, 12, 25 (one tick = 100 in Price(4)); market hours [0, 30)
    quotes = [(1, 0, 10_000, 5, 10_100, 5), (2, 5, 10_000, 8, 10_100, 5),
              (3, 12, 10_100, 4, 10_200, 5), (4, 25, 10_100, 4, 10_200, 9)]  # fmt: skip
    trades = [(5, 7, 10_100, 3, 1, 0), (6, 26, 10_100, 2, -1, 0), (7, 27, 10_100, 9, 0, 1)]
    t = _tape(quotes, trades)
    t = type(t)(t.symbol, t.quotes, t.trades, 0, 30)
    iv = ofi.intervals(t, 10)
    assert iv.end_ns.tolist() == [10, 20, 30]
    # (0,10]: +3 at t=5 (the quote at t=0 has no predecessor); (10,20]: bid up +4, ask up +5
    assert iv.ofi.tolist() == [3.0, 9.0, -4.0]
    assert iv.trade_imbalance.tolist() == [3.0, 0.0, -2.0]  # the hidden trade is left out
    assert iv.dmid_ticks.tolist() == [0.0, 1.0, 0.0]


def test_least_squares() -> None:
    x = np.arange(10, dtype=float)
    f = ofi.ols(x, 2.0 + 0.5 * x)
    assert (f.alpha, f.beta, f.r2, f.n) == (pytest.approx(2.0), pytest.approx(0.5), 1.0, 10)
    rng = np.random.default_rng(1)
    y = 0.5 * x + rng.normal(0, 1, 10)
    g = ofi.ols(np.append(x, np.nan), np.append(y, 3.0))  # NaN pair dropped
    assert g.n == 10 and 0 < g.r2 < 1 and g.beta_se > 0
    with pytest.raises(InvalidParameterError):
        ofi.ols(np.ones(5), np.arange(5.0))


def test_intervals_stay_inside_each_session() -> None:
    # session 0 spans [0, 25), session 1 [100, 130); the mid jumps 10 ticks across the break
    quotes = [(1, 0, 10_000, 5, 10_100, 5), (2, 5, 10_000, 8, 10_100, 5),
              (3, 100, 11_000, 4, 11_100, 5), (4, 112, 11_100, 4, 11_200, 5)]  # fmt: skip
    t = _tape(quotes, [(5, 115, 11_100, 2, 1, 0)])
    t = type(t)(t.symbol, {**t.quotes, "session": np.array([0, 0, 1, 1])},
                {**t.trades, "session": np.array([1])}, 0, 130,
                spans=np.array([[0, 25], [100, 130]]))  # fmt: skip
    assert ofi.contributions(t.quotes).tolist() == [0, 3, 0, 9]  # no e_n across the break
    iv = ofi.intervals(t, 10)
    # (0, 10], (10, 20] in session 0; (100, 110], (110, 120], (120, 130] in session 1
    assert iv.end_ns.tolist() == [10, 20, 110, 120, 130]
    assert iv.ofi.tolist() == [3.0, 0.0, 0.0, 9.0, 0.0]
    assert iv.dmid_ticks.tolist() == [0.0, 0.0, 0.0, 1.0, 0.0]
    assert iv.trade_imbalance.tolist() == [0.0, 0.0, 0.0, 2.0, 0.0]


def test_newey_west_errors() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(size=200)
    y = 1.0 + 0.5 * x + rng.normal(size=200) * (1 + np.abs(x))
    f = ofi.ols(x, y)
    xc = x - x.mean()
    e = y - f.alpha - f.beta * x
    white = np.sqrt(np.sum(xc**2 * e**2)) / np.sum(xc**2)
    assert ofi.hac_se(x, y, 0) == pytest.approx(white)  # lag 0 is White's error
    # a slow-moving regressor and error: neighbours move together, so the error must widen
    z = np.cumsum(rng.normal(size=400)) / 10
    w = np.cumsum(rng.normal(size=400)) / 10
    assert ofi.hac_se(z, 0.3 * z + w, 8) > 2 * ofi.ols(z, 0.3 * z + w).beta_se
    assert ofi.newey_west_lags(132) == 4 and ofi.newey_west_lags(13) == 2
    with pytest.raises(InvalidParameterError):
        ofi.hac_se(x, y, -1)


def test_level_bins_sum_into_the_interval_grid() -> None:
    # one session spanning [0, 40); bins of 10 ns, intervals of 20 ns: (0, 20], (20, 40]
    quotes = [(1, 0, 10_000, 5, 10_100, 5), (2, 25, 10_100, 5, 10_200, 5)]
    t = _tape(quotes, [])
    t = type(t)(t.symbol, t.quotes, t.trades, 0, 40)
    bins = {"session": np.array([0, 0, 0, 0]), "bin": np.array([0, 1, 2, 5]),
            "e1": np.array([1.0, 2.0, 4.0, 9.0]), "e2": np.array([-1.0, 0.0, 3.0, 9.0]),
            "d1": np.array([10.0, 30.0, 8.0, 9.0]), "d2": np.array([2.0, 2.0, 2.0, 9.0]),
            "n": np.array([1.0, 3.0, 2.0, 9.0])}  # fmt: skip
    li = ofi.level_intervals(t, bins, 20, bin_ns=10)
    assert li.end_ns.tolist() == [20, 40]
    assert li.ofi.tolist() == [[3.0, -1.0], [4.0, 3.0]]  # bin 5 lies past the last interval
    assert li.depth[:, 0].tolist() == [10.0, 4.0]  # (10 + 30) / 4 events, 8 / 2
    assert li.dmid_ticks.tolist() == [0.0, 1.0]
    iv = ofi.integrated(li, 2)
    # level-2 depth is (2 + 2) / 4 = 1 and 2 / 2 = 1, so the two-level means are 5.5 and 2.5
    assert iv.ofi.tolist() == [2.0, 7.0] and iv.depth.tolist() == [5.5, 2.5]
    with pytest.raises(InvalidParameterError):
        ofi.level_intervals(t, bins, 15, bin_ns=10)
