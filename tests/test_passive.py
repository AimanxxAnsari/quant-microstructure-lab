"""Passive orders on a hand-built book, worked by hand: the exact FIFO queue, the conservative
and probabilistic queue models on the same events (three different answers), trading through
our price, and the quoting rules (inventory limit, signal, latency)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest

from quant_micro import passive as PV
from quant_micro.errors import DataInputError, InvalidParameterError
from quant_micro.itch import ADD, CANCEL, EXEC
from quant_micro.tape import TapeData


def _cols(rows: Sequence[tuple[int, ...]], names: tuple[str, ...]) -> dict[str, np.ndarray]:
    a = np.array(rows, dtype=np.int64).reshape(-1, len(names))
    return {n: a[:, i] for i, n in enumerate(names)}


# One message per seq (= ts). Bid 100 holds orders 1 (300) and 2 (200); the ask is 110, then
# 105 (order 4). Quoting starts at ts 4, so our orders join at ts 5 behind orders 1, 2 (bid)
# and 4 (ask); order 5 joins the bid behind us.
ORDERS = [
    (1, 1, ADD, 1, 1, 100, 300),
    (2, 2, ADD, 2, 1, 100, 200),
    (3, 3, ADD, 3, -1, 110, 500),
    (4, 4, ADD, 4, -1, 105, 100),
    (5, 5, ADD, 5, 1, 100, 100),
    (6, 6, EXEC, 1, 1, 100, 300),  # order 1 executes: 200 left ahead of us
    (7, 7, CANCEL, 2, 1, 100, 200),  # order 2 cancels: nothing ahead
    (8, 8, EXEC, 5, 1, 100, 50),  # order 5, behind us, executes: we were first
    (9, 9, EXEC, 4, -1, 105, 100),
]  # the ask at 105 executes; the best ask goes to 110
QUOTES = [
    (1, 1, 100, 300, 0, 0),
    (2, 2, 100, 500, 0, 0),
    (3, 3, 100, 500, 110, 500),
    (4, 4, 100, 500, 105, 100),
    (5, 5, 100, 600, 105, 100),
    (6, 6, 100, 300, 105, 100),
    (7, 7, 100, 100, 105, 100),
    (8, 8, 100, 50, 105, 100),
    (9, 9, 100, 50, 110, 500),
]
TRADES = [(6, 6, 100, 300, -1, 0), (8, 8, 100, 50, -1, 0), (9, 9, 105, 100, 1, 0)]


def _book() -> tuple[TapeData, dict[str, np.ndarray]]:
    q = _cols(QUOTES, ("seq", "ts", "bid", "bid_size", "ask", "ask_size"))
    t = _cols(TRADES, ("seq", "ts", "price", "shares", "sign", "hidden"))
    o = _cols(ORDERS, ("seq", "ts", "kind", "ref", "side", "price", "shares"))
    return TapeData("X", q, t, 0, 100), o


def test_three_queue_models_on_the_same_events() -> None:
    tape, orders = _book()
    exact = PV.simulate(tape, "exact", PV.Rules(), orders, start_ns=4)
    assert (exact.ts, exact.side, exact.price) == ([8], [PV.BID], [100])
    # joins: bid (500 ahead, filled), ask (100 ahead, not), bid again behind order 5 (50,
    # not); the ask's rejoin after its level empties at ts 9 never comes (no later event)
    assert exact.join_level == [500, 100, 50]
    assert exact.join_filled == [True, False, False]
    # conservative: the cancel of order 2 is put behind us; 100 stays ahead, the 50 traded at
    # ts 8 is not enough
    assert PV.simulate(tape, "conservative", PV.Rules(), start_ns=4).ts == []
    # probabilistic: of the 200 cancelled, ahead 200 against behind 100 takes 200 * 0.8 = 160
    # off the queue ahead (40 left), so the 50 traded at ts 8 fills us
    prob = PV.simulate(tape, "probabilistic", PV.Rules(), start_ns=4)
    assert (prob.ts, prob.side) == ([8], [PV.BID])


def test_queue_models_by_hand() -> None:
    q = PV.Conservative(PV.BID, 100, 500)
    assert not q.trade(100, 300) and q.ahead == 200
    q.update(200)  # the trade's 300 removed: no cancel
    assert q.ahead == 200
    assert q.trade(99, 1)  # a sell at 99 went through our bid at 100
    p = PV.Probabilistic(PV.ASK, 105, 100)
    p.update(50)  # 50 cancelled with nothing behind: all of it ahead
    assert p.ahead == pytest.approx(50)
    e = PV.Exact(PV.BID, 100, {1: 10})
    assert not e.order(EXEC, 1, 1, 100, 4) and e.ahead == {1: 6}
    assert e.order(EXEC, 9, 1, 99, 5)  # a bid executed below ours: traded through us


def test_rules_inventory_signal_and_checks() -> None:
    tape, orders = _book()
    # an inventory limit of 1: after the bid fills, only the ask quotes
    r = PV.simulate(tape, "exact", PV.Rules(max_inventory=1), orders, start_ns=4)
    assert r.ts == [8]
    # a signal predicting +5 bps from ts 0: never quote the ask (it would be picked off)
    sig = PV.Rules(signal_ts=np.array([0]), signal=np.array([5.0]), threshold_bps=1.0)
    assert not sig.allowed(PV.ASK, 4, 0) and sig.allowed(PV.BID, 4, 0)
    s = PV.simulate(tape, "exact", sig, orders, start_ns=4)
    assert s.joins == 2  # the bid at ts 5 and again after its fill; no ask
    # a latency of 4 joins at ts 8, behind order 5: no fill
    slow = PV.simulate(tape, "exact", PV.Rules(latency_ns=4), orders, start_ns=4)
    assert slow.ts == []
    with pytest.raises(DataInputError):
        PV.simulate(tape, "exact", PV.Rules())
    with pytest.raises(InvalidParameterError):
        PV.Rules(latency_ns=-1)
    with pytest.raises(InvalidParameterError):
        PV.simulate(tape, "magic", PV.Rules())


def test_a_lone_order_stays_and_fills() -> None:
    # bid 100 holds order 1; we join behind it at ts 3; order 1 executes and the recorded
    # bid drops to 99 (order 2), but ours is still at 100, alone; a sell then trades at 99,
    # through our price: filled. Under every model.
    orders = _cols([(1, 1, ADD, 1, 1, 100, 10), (2, 2, ADD, 2, 1, 99, 10),
                    (3, 3, ADD, 3, -1, 101, 10), (4, 4, EXEC, 1, 1, 100, 10),
                    (5, 5, EXEC, 2, 1, 99, 4)],
                   ("seq", "ts", "kind", "ref", "side", "price", "shares"))  # fmt: skip
    quotes = _cols([(1, 1, 100, 10, 0, 0), (2, 2, 100, 10, 0, 0), (3, 3, 100, 10, 101, 10),
                    (4, 4, 99, 10, 101, 10), (5, 5, 99, 6, 101, 10)],
                   ("seq", "ts", "bid", "bid_size", "ask", "ask_size"))  # fmt: skip
    trades = _cols([(4, 4, 100, 10, -1, 0), (5, 5, 99, 4, -1, 0)],
                   ("seq", "ts", "price", "shares", "sign", "hidden"))  # fmt: skip
    tape = TapeData("X", quotes, trades, 0, 100)
    for model in ("exact", "conservative", "probabilistic"):
        f = PV.simulate(tape, model, PV.Rules(), orders if model == "exact" else None,
                        start_ns=3)  # fmt: skip
        assert (f.ts[:1], f.side[:1], f.price[:1]) == ([5], [PV.BID], [100]), model
