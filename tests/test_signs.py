"""H2.1 on handmade tapes and a synthetic ITCH day: the true sign from the resting order, the
quote before each trade by message order (and with a lag), the three classification rules,
and spreads with known answers."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from quant_micro import signs
from quant_micro.tape import TapeData, extract, load
from tests.test_itch import add, directory, execute, system, write


def _tape(quotes: Sequence[tuple[int, ...]], trades: Sequence[tuple[int, ...]]) -> TapeData:
    q = np.array(quotes, dtype=np.int64).reshape(-1, 6)
    t = np.array(trades, dtype=np.int64).reshape(-1, 6)
    qc = ("seq", "ts", "bid", "bid_size", "ask", "ask_size")
    tc = ("seq", "ts", "price", "shares", "sign", "hidden")
    return TapeData("X", {c: q[:, i] for i, c in enumerate(qc)},
                    {c: t[:, i] for i, c in enumerate(tc)}, 0, 1_000)  # fmt: skip


def test_true_sign_and_quote_order_from_a_synthetic_day(tmp_path: Path) -> None:
    msgs = [system("Q", 1), directory(7, "AAPL")]
    msgs += [add(7, 1, "B", 100, "AAPL", 1_000_000), add(7, 2, "S", 100, "AAPL", 1_000_200)]
    msgs += [execute(7, 2, 40), execute(7, 1, 10), system("M", 9)]
    path = write(tmp_path / "d.gz", msgs)
    extract(path, ("AAPL",), tmp_path / "tape")
    t = load(tmp_path / "tape", "AAPL")
    # executing the resting sell is buyer-initiated (+1); the resting buy, seller-initiated (-1)
    assert t.trades["sign"].tolist() == [1, -1]
    assert t.trades["price"].tolist() == [1_000_200, 1_000_000]
    assert (t.open_ns, t.close_ns) == (1, 9)
    idx = signs.prevailing(t)
    # each trade sees the quote from before its own message: 100.00 x 100.02 (sizes 100, 100)
    q = t.quotes
    assert [(q["bid"][i], q["ask"][i], q["ask_size"][i]) for i in idx] == [
        (1_000_000, 1_000_200, 100), (1_000_000, 1_000_200, 60)]  # fmt: skip


def test_rules_on_known_cases() -> None:
    price = np.array([10.0, 10.0, 11.0, 11.0, 10.5, 10.5])
    assert signs.tick_rule(price).tolist() == [0, 0, 1, 1, -1, -1]
    mid = np.array([10.5, 10.5, 10.5, 11.0, 10.5, np.nan])
    assert signs.quote_rule(price, mid).tolist() == [-1, -1, 1, 0, 0, 0]
    # at the mid (or no quote), Lee-Ready falls back on the tick rule
    assert signs.lee_ready(price, mid).tolist() == [-1, -1, 1, 1, -1, -1]
    acc = signs.accuracy(np.array([1, -1, 0, 1]), np.array([1, 1, 1, 0]))
    assert acc.trades == 3 and acc.correct == pytest.approx(1 / 3)
    assert acc.decided == pytest.approx(2 / 3) and acc.correct_decided == pytest.approx(0.5)


def test_lagged_quotes_and_spreads_with_known_answers() -> None:
    # quotes: 99.99 x 100.01 at t=10, then 100.00 x 100.02 at t=100 (Price(4) integers)
    quotes = [(1, 10, 999_900, 1, 1_000_100, 1), (3, 100, 1_000_000, 1, 1_000_200, 1)]
    # a buy at 100.01 at t=50 (seq 2), and a sell at 100.00 at t=150 (seq 4)
    trades = [(2, 50, 1_000_100, 100, 1, 0), (4, 150, 1_000_000, 300, -1, 0)]
    tape = _tape(quotes, trades)
    assert signs.prevailing(tape).tolist() == [0, 1]
    assert signs.prevailing(tape, lag_ns=60).tolist() == [-1, 0]  # older quotes only
    s = signs.spreads_bps(tape, (40,))
    eff = [2 * 0.01 / 100.0 * 1e4, 2 * 0.01 / 100.01 * 1e4]  # each paid half the spread
    assert s["effective"] == pytest.approx(np.mean(eff))
    assert s["effective_share_weighted"] == pytest.approx((eff[0] * 100 + eff[1] * 300) / 400)
    # 40 ns after the buy the mid is still 100.00: no impact; the sell is the last quote too
    assert s["impact_40"] == pytest.approx(0.0)
    assert s["realised_40"] == pytest.approx(s["effective"])
    # time-weighted quoted spread: 0.02 wide on 100.00 for 90 ns, on 100.01 for the last 900 ns
    want = (0.02 / 100.00 * 1e4 * 90 + 0.02 / 100.01 * 1e4 * 900) / 990
    assert signs.quoted_spread_bps(tape) == pytest.approx(want)
