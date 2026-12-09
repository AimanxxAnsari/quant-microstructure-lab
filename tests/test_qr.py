"""The queue-reactive model: events classified by hand on a small tape, rates as counts over
time, the depletion outcomes, and the simulator against answers worked out exactly."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest

from quant_micro import qr
from quant_micro.errors import DataInputError, InvalidParameterError
from quant_micro.tape import TapeData


def _tape(quotes: Sequence[tuple[int, ...]], trades: Sequence[tuple[int, ...]]) -> TapeData:
    q = np.array(quotes, dtype=np.int64).reshape(-1, 6)
    t = np.array(trades, dtype=np.int64).reshape(-1, 6)
    qc = ("seq", "ts", "bid", "bid_size", "ask", "ask_size")
    tc = ("seq", "ts", "price", "shares", "sign", "hidden")
    return TapeData("X", {c: q[:, i] for i, c in enumerate(qc)},
                    {c: t[:, i] for i, c in enumerate(tc)}, 0, 10**12, tick=1)  # fmt: skip


S = 10**9
# one-tick book 100 x 101; times in seconds
QUOTES = [
    (1, 0, 100, 10, 101, 10),
    (2, 1 * S, 100, 14, 101, 10),  # bid +4: a limit order (bid at 10, for 1 s)
    (4, 3 * S, 100, 9, 101, 10),  # bid -5: 3 traded (market), 2 cancelled (at 14, 2 s)
    (6, 4 * S, 99, 7, 101, 10),  # bid emptied by a 9 trade: market depletion (at 9)
    (7, 5 * S, 99, 7, 100, 3),
]  # one tick again, mid down: the depletion moved the mid
TRADES = [(3, 2 * S, 100, 3, -1, 0), (5, 4 * S, 100, 9, -1, 0)]


def test_events_by_hand() -> None:
    ev = qr.events(_tape(QUOTES, TRADES))
    assert list(zip(ev.kind, ev.size, ev.queue, strict=True)) == [
        (0, 4, 10), (2, 3, 14), (1, 2, 14), (2, 9, 9)]  # fmt: skip
    # one-tick time: rows 1 to 3 (1 + 2 + 1 s); row 4 has a two-tick spread
    assert ev.one_tick_seconds == 4.0 and ev.seconds == 5.0
    assert ev.dwell == [(10, 1.0), (10, 1.0), (14, 2.0), (10, 2.0), (9, 1.0), (10, 1.0)]
    assert ev.moved == [(7, 3)] and ev.refilled == []
    assert ev.signs == [-1, -1]


def test_fit_rates_and_restarts() -> None:
    ev = qr.events(_tape(QUOTES, TRADES))
    m = qr.fit(ev, k_max=5)
    assert m.aes == pytest.approx(4.5)  # mean of 4, 3, 2, 9
    # sizes in units of 4.5: 10 -> 3, 14 -> 4, 9 -> 2 (capped at 5)
    # time at 3 units: 1 + 1 + 2 + 1 = 5 s; at 4: 2 s; at 2: 1 s
    assert m.rates[0, 3] == pytest.approx(1 / 5)  # one limit order at 3 units
    assert m.rates[2, 4] == pytest.approx(1 / 2) and m.rates[1, 4] == pytest.approx(1 / 2)
    assert m.rates[2, 2] == pytest.approx(1.0)  # the depletion, at 2 units
    assert m.theta == 1.0 and m.moved.tolist() == [[2, 1]]
    with pytest.raises(InvalidParameterError):
        qr.fit(ev, k_max=1)
    with pytest.raises(DataInputError):
        qr.fit(qr.Events())


def _model(limit: float, cancel: float, market: float, theta: float, k: int = 3) -> qr.Model:
    rates = np.zeros((3, k + 1))
    rates[:, 1:] = np.array([[limit], [cancel], [market]])
    return qr.Model(1.0, k, rates, theta, np.array([[1, 1]]), np.array([1]),
                    np.r_[0.0, np.ones(k) / k])  # fmt: skip


def test_fill_probability_exact_answer() -> None:
    # our side: market orders only, at rate 1; the ask: market orders only at rate 1 too, and
    # with one unit on the ask and theta 1 the first ask market order moves the mid. Each side
    # is equally likely to act next: we need ahead + 1 bid events before one ask event.
    m = _model(0.0, 0.0, 1.0, theta=1.0, k=1)
    for ahead, want in ((1, 0.25), (2, 0.125)):
        assert qr.fill_probability(m, ahead, trials=40_000, seed=1) == pytest.approx(want, abs=0.01)
    with pytest.raises(InvalidParameterError):
        qr.fill_probability(m, 0)


def test_simulation_moves_and_reversals() -> None:
    # symmetric, memoryless: about half of mid moves reverse; signs balanced
    m = _model(1.0, 0.5, 0.5, theta=1.0)
    p = qr.simulate(m, seconds=20_000, seed=3)
    assert p.mid_moves > 1_000 and p.reversals == pytest.approx(0.5, abs=0.03)
    assert abs(p.signs.mean()) < 0.03
    again = qr.simulate(m, seconds=20_000, seed=3)
    assert again.mid_moves == p.mid_moves  # seeded: reproduces exactly
