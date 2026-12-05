"""Intraday profiles on a handmade tape worked by hand: time-weighting across a quote change
inside a bucket, volatility assigned to the bucket where a return ends, trade sums, and the
edge-to-middle shape ratio."""

from __future__ import annotations

import numpy as np
import pytest

from quant_micro import seasonality as SZ
from quant_micro.errors import InvalidParameterError
from tests.test_signs import _tape


def _day() -> SZ.Profile:
    # market hours [0, 200), buckets of 100, grid 10, returns over 50 (all in ns)
    quotes = [
        (1, 0, 10_000, 10, 10_100, 30),  # spread 100 / 10,050, depth 20
        (5, 150, 10_000, 50, 10_200, 50),
    ]  # spread 200 / 10,100, depth 50
    trades = [(2, 20, 10_000, 5, 0, 1), (6, 120, 10_100, 7, 1, 0)]  # fmt: skip
    t = _tape(quotes, trades)
    t = type(t)(t.symbol, t.quotes, t.trades, 0, 200)
    return SZ.profile(t, 100, grid_ns=10, ret_ns=50)


def test_profile_by_hand() -> None:
    p = _day()
    s1, s2 = 1e4 * 100 / 10_050, 1e4 * 200 / 10_100
    assert p.start_ns.tolist() == [0, 100]
    assert p.spread_bps == pytest.approx([s1, (s1 + s2) / 2])  # half of bucket 2 each
    assert p.depth == pytest.approx([20.0, 35.0])
    # mids 10,050 until 150, then 10,100: one return, ending at 150, in bucket 2
    assert p.vol_bps == pytest.approx([0.0, 1e4 * np.log(10_100 / 10_050)])
    assert p.volume.tolist() == [5.0, 7.0] and p.executions.tolist() == [1.0, 1.0]


def test_shape_and_checks() -> None:
    assert SZ.shape(np.array([4.0, 1.0, 1.0, 2.0, 1.0, 3.0])) == (4.0, 3.0)
    with pytest.raises(InvalidParameterError):
        SZ.shape(np.array([1.0, 2.0]))
    quotes = [(1, 0, 10_000, 10, 10_100, 30)]
    t = _tape(quotes, [(2, 20, 10_000, 5, 1, 0)])
    t = type(t)(t.symbol, t.quotes, t.trades, 0, 200)
    with pytest.raises(InvalidParameterError):  # buckets that do not divide the day
        SZ.profile(t, 70, grid_ns=10, ret_ns=10)
