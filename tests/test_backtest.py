"""The taker backtest on a handmade tape worked by hand: entry at the ask after the latency,
exit at the bid, the spread paid both ways, trades that never overlap, trades skipped past the
known book, and fees per side and per share."""

from __future__ import annotations

import numpy as np
import pytest

from quant_micro import backtest as B
from quant_micro.errors import InvalidParameterError
from quant_micro.tape import TapeData
from tests.test_signs import _tape


def _book() -> TapeData:
    # one session over [0, 100), book known to 100; prices in Price(4) units (tick 100)
    quotes = [
        (1, 0, 10_000, 5, 10_100, 5),  # 1.00 x 1.01
        (2, 15, 10_200, 5, 10_300, 5),  # 1.02 x 1.03
        (3, 40, 9_900, 5, 10_000, 5),
    ]  # 0.99 x 1.00
    t = _tape(quotes, [])
    return TapeData("X", t.quotes, t.trades, 0, 100, known_until=np.array([100]))


def test_round_trips_by_hand() -> None:
    t = _book()
    ts = np.array([0, 5, 10, 30, 80])
    pred = np.array([2.0, 3.0, -0.5, -4.0, 9.0])
    tr = B.taker_trades(t, ts, np.zeros(5, np.int64), pred, horizon_ns=20, latency_ns=0,
                        threshold_bps=1.0)  # fmt: skip
    # t = 0: buy at 10,100 (ask at 0), sell at 20 at 10,200 (bid): +100 / 10,050
    # t = 5 is inside that trade; t = 10 is under the threshold
    # t = 30: sell at 10,200 (bid at 30), buy back at 50 at 10,000 (ask): +200 / 10,250
    # t = 80: exit at 100 is the last known moment: buy at 10,000, sell at 9,900
    assert tr.signal_ts.tolist() == [0, 30, 80]
    assert tr.gross_bps == pytest.approx([1e6 / 10_050, 2e6 / 10_250, -1e6 / 9_950])
    assert tr.mid_bps == pytest.approx([2e6 / 10_050, 3e6 / 10_250, 0.0])  # mids 10,050 -> 10,250
    assert tr.breakeven_fee_bps() == pytest.approx(np.mean(tr.gross_bps) / 2)
    assert tr.net_bps(1.0) == pytest.approx(np.mean(tr.gross_bps) - 2.0)


def test_latency_moves_the_entry_and_the_known_book_stops_trades() -> None:
    t = _book()
    ts, s = np.array([0, 85]), np.zeros(2, np.int64)
    tr = B.taker_trades(t, ts, s, np.array([5.0, 5.0]), horizon_ns=20, latency_ns=10,
                        threshold_bps=0.0)  # fmt: skip
    # t = 0: enter at 10 (ask 10,100), exit at 30 (bid 10,200); t = 85 would exit at 115: skip
    assert tr.n == 1 and tr.gross_bps[0] == pytest.approx(1e6 / 10_050)
    tr2 = B.taker_trades(t, np.array([0]), np.zeros(1, np.int64), np.array([5.0]), 20, 20, 0.0)
    # entering at 20 buys at 10,300 and exits at 40 at the bid 9,900
    assert tr2.gross_bps[0] == pytest.approx(-4e6 / 10_250)
    with pytest.raises(InvalidParameterError):
        B.taker_trades(t, ts, s, np.array([1.0, 1.0]), 0, 0, 0.0)


def test_fee_per_share_in_bps() -> None:
    assert B.per_share_fee_bps(0.003, np.array([200.0, 300.0])) == pytest.approx(
        np.mean([0.15, 0.1]))  # fmt: skip
    with pytest.raises(InvalidParameterError):
        B.per_share_fee_bps(-0.001, np.array([1.0]))
