"""Executing a large order: the Almgren-Chriss schedule against its closed form, taker cost
and passive child orders in the replay worked by hand, and walking the simulator's book with
an exact answer."""

from __future__ import annotations

import numpy as np
import pytest

from quant_micro import execution as X
from quant_micro import qr
from quant_micro.errors import InvalidParameterError
from quant_micro.passive import ASK, BID
from quant_micro.tape import TapeData
from tests.test_passive import _book, _cols


def test_schedule_closed_form() -> None:
    assert X.schedule(4, 0.0) == pytest.approx([0.25] * 4)  # TWAP
    w = X.schedule(2, 3.0)
    assert w.sum() == pytest.approx(1.0)
    assert w[0] == pytest.approx(1 - 1 / (2 * np.cosh(1.5)))  # sinh(k/2) / sinh(k) = that
    assert np.all(np.diff(X.schedule(10, 2.0)) < 0)  # front-loaded
    with pytest.raises(InvalidParameterError):
        X.schedule(0, 1.0)


def test_taker_cost_by_hand() -> None:
    # bid 100, ask 102 until ts 10, then 104 x 106: start mid 101; buys at 102 then 106
    q = _cols([(1, 0, 100, 5, 102, 5), (2, 10, 104, 5, 106, 5)],
              ("seq", "ts", "bid", "bid_size", "ask", "ask_size"))  # fmt: skip
    t = _cols([], ("seq", "ts", "price", "shares", "sign", "hidden"))
    tape = TapeData("X", q, t, 0, 100)
    cost = X.taker_cost(tape, 0, 10, np.array([0.5, 0.5]), BID, 0)
    assert cost == pytest.approx((104 - 101) / 101 * 1e4)
    sell = X.taker_cost(tape, 0, 10, np.array([0.5, 0.5]), ASK, 0)  # sells at 100 then 104
    assert sell == pytest.approx(-(102 - 101) / 101 * 1e4)


def test_passive_slices_by_hand() -> None:
    tape, orders = _book()
    # a buy child resting from ts 4 to ts 9: it joins behind orders 1 and 2 and fills at ts 8
    price, passive = X.passive_slices(tape, "exact", BID, np.array([4]), 5, orders)
    assert price.tolist() == [100.0] and passive.tolist() == [True]
    # from ts 4 to ts 6: not filled; it crosses at the ask prevailing at its end (105)
    price, passive = X.passive_slices(tape, "exact", BID, np.array([4]), 2, orders)
    assert price.tolist() == [105.0] and passive.tolist() == [False]
    with pytest.raises(InvalidParameterError):
        X.passive_slices(tape, "exact", BID, np.array([4, 5]), 2, orders)


def _model() -> qr.Model:
    rates = np.zeros((3, 4))
    rates[:, 1:] = 1.0
    return qr.Model(1.0, 3, rates, 1.0, np.array([[2, 2]]), np.array([2]),
                    np.r_[0.0, np.ones(3) / 3])  # fmt: skip


def test_walking_the_simulated_book() -> None:
    # theta 1 and every restart at 2 units: buying 5 takes 2 at +0.5, 2 at +1.5, 1 at +2.5
    b = X._Book(qr.Chain(_model(), 1), bid=2, ask=2)
    b.buy_now(5)
    assert b.paid == pytest.approx(2 * 0.5 + 2 * 1.5 + 2.5) and b.mid == 2.0 and b.done == 5


def test_parent_orders_in_the_simulator() -> None:
    m = _model()
    cost, share = X.simulate_parent(m, 10, 5, 50.0, 0.0, passive=True, parents=30, seed=2)
    again, _ = X.simulate_parent(m, 10, 5, 50.0, 0.0, passive=True, parents=30, seed=2)
    assert np.array_equal(cost, again)  # seeded
    assert np.all((share >= 0) & (share <= 1)) and share.mean() > 0
    big, _ = X.simulate_parent(m, 40, 1, 50.0, 0.0, passive=False, parents=30, seed=2)
    small, _ = X.simulate_parent(m, 2, 1, 50.0, 0.0, passive=False, parents=30, seed=2)
    assert big.mean() > small.mean()  # a larger market order walks further up the book
