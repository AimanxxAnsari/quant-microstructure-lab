"""Price impact: merging executions into orders, the response and sign autocorrelation on
sequences worked by hand, size buckets and a power-law fit with a known exponent."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest

from quant_micro import impact as im
from quant_micro.errors import DataInputError, InvalidParameterError
from tests.test_signs import _tape


def _orders(sign: Sequence[float], mid: Sequence[float], vol: Sequence[float] | None = None,
            session: Sequence[int] | None = None) -> im.Orders:  # fmt: skip
    n = len(sign)
    v = np.ones(n) if vol is None else np.array(vol, float)
    ss = np.zeros(n, np.int64) if session is None else np.array(session)
    return im.Orders(np.arange(n), np.array(sign, float), v, np.array(mid, float), n, ss)


def test_a_sweep_is_one_order() -> None:
    ts = np.array([5, 5, 5, 7, 7, 9])
    sg = np.array([1, 1, 1, 1, -1, -1])
    start, vol = im.merge(ts, sg, np.array([100, 50, 25, 10, 20, 30]))
    assert start.tolist() == [0, 3, 4, 5] and vol.tolist() == [175, 10, 20, 30]


def test_orders_from_a_tape() -> None:
    quotes = [(1, 0, 10_000, 5, 10_100, 5), (5, 6, 10_100, 5, 10_200, 5)]
    trades = [(2, 3, 10_100, 40, 1, 0), (3, 3, 10_100, 60, 1, 0),  # one sweep
              (4, 4, 10_000, 9, 0, 1), (6, 8, 10_100, 5, -1, 0)]  # fmt: skip
    t = _tape(quotes, trades)
    t = type(t)(t.symbol, t.quotes, t.trades, 0, 100)
    o = im.orders(t)
    assert o.executions == 3 and o.volume.tolist() == [100.0, 5.0]
    assert o.sign.tolist() == [1.0, -1.0] and o.mid.tolist() == [100.5, 101.5]


def test_response_and_sign_memory_by_hand() -> None:
    # alternating signs, each buy lifts the mid a tick and each sell drops it back:
    # R(1) = 1 (own move), R(2) = 0 (the next order undoes it); C(1) = -1, C(2) = +1
    sign = [1, -1] * 50 + [1]  # 100 pairs at lag 1, so the mean sign is exactly 0
    mid = [0, 1] * 50 + [0]
    r, se = im.response(_orders(sign, mid), np.array([1, 2]))
    assert r == pytest.approx([1.0, 0.0]) and np.all(se >= 0)
    # the whole-sample mean (1 / 101) is subtracted, a shift of order 1 / N^2
    acf = im.sign_acf(_orders(sign, mid), np.array([1, 2]))
    assert acf == pytest.approx([-1.0, 1.0], abs=1e-4)
    with pytest.raises(InvalidParameterError):
        im.response(_orders(sign, mid), np.array([101]))
    with pytest.raises(DataInputError):  # one pair left: no standard error
        im.response(_orders(sign, mid), np.array([100]))
    with pytest.raises(DataInputError):
        im.sign_acf(_orders([1.0] * 5, [0.0] * 5), np.array([1]))


def test_a_drift_does_not_leak_into_the_response() -> None:
    # more buys than sells, a mid that drifts up regardless of the orders: R = 0
    rng = np.random.default_rng(3)
    sign = np.where(rng.random(5000) < 0.7, 1.0, -1.0)
    mid = 0.01 * np.arange(5000.0)
    r, _ = im.response(_orders(list(sign), list(mid)), np.array([1, 10, 100]))
    assert np.max(np.abs(r)) < 1e-9


def test_size_buckets_recover_a_known_exponent() -> None:
    rng = np.random.default_rng(5)
    n = 50_000
    vol = rng.choice([1.0, 3.0, 10.0, 30.0, 100.0, 300.0], n)
    sign = rng.choice([-1.0, 1.0], n)
    mid = np.concatenate([[0.0], np.cumsum(sign * 0.2 * vol**0.4)])[:n]  # R(1 | v) = 0.2 v^0.4
    b = im.by_size(_orders(list(sign), list(mid), list(vol)), 6)
    f = im.power_fit(b.volume, b.response)
    assert f.beta == pytest.approx(0.4, abs=0.02) and b.count.sum() == n - 1
    with pytest.raises(DataInputError):
        im.power_fit(np.array([1.0, 2.0]), np.array([1.0, 2.0]))


def test_no_pair_crosses_a_session_break() -> None:
    # each session alternates buy, sell, buy with the mid following; the mid jumps by 50
    # ticks across the break, which would swamp R(1) if that pair were counted
    o = _orders([1, -1, 1, 1, -1, 1], [0, 1, 0, 50, 51, 50], session=[0, 0, 0, 1, 1, 1])
    r, _ = im.response(o, np.array([1]))
    assert r[0] == pytest.approx(1.0)  # only the four pairs inside a session, each +1
    # signs minus their mean (1/3) are 2/3 or -4/3; every pair inside a session is opposite
    assert im.sign_acf(o, np.array([1]))[0] == pytest.approx(-1.0)
    # a sweep never merges across a break, even at the same time stamp
    start, _ = im.merge(np.array([5, 5]), np.array([1, 1]), np.array([1, 1]), np.array([0, 1]))
    assert start.tolist() == [0, 1]


def test_response_in_bps() -> None:
    quotes = [(1, 0, 10_000, 5, 10_100, 5), (5, 6, 10_100, 5, 10_200, 5)]
    trades = [(2, 3, 10_100, 40, 1, 0), (6, 8, 10_100, 5, -1, 0)]
    t = _tape(quotes, trades)
    t = type(t)(t.symbol, t.quotes, t.trades, 0, 100)
    o = im.orders(t, unit="bps")
    assert o.mid.tolist() == pytest.approx([1e4 * np.log(10_050), 1e4 * np.log(10_150)])
