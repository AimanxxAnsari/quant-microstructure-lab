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


def _two_sessions() -> TapeData:
    # session 0 spans [0, 50), session 1 spans [100, 200); its book is known to 50 and 200
    quotes = [(1, 0, 10_000, 5, 10_100, 5), (5, 100, 10_200, 5, 10_400, 5)]
    trades = [(2, 10, 10_100, 1, 1, 0), (3, 40, 10_200, 1, 1, 0), (6, 110, 10_200, 1, -1, 0),
              (7, 120, 10_200, 1, -1, 0)]  # fmt: skip
    t = _tape(quotes, trades)
    return TapeData("X", {**t.quotes, "session": np.array([0, 1])},
                    {**t.trades, "session": np.array([0, 0, 1, 1])}, 0, 200,
                    spans=np.array([[0, 50], [100, 200]]),
                    known_until=np.array([50, 200]))  # fmt: skip


def test_nothing_crosses_a_session_break() -> None:
    t = _two_sessions()
    assert signs.prevailing(t).tolist() == [0, 0, 1, 1]
    # with a 95 ns lag, the trades of session 1 would see session 0's quote: refused instead
    assert signs.prevailing(t, 95).tolist() == [-1, -1, -1, -1]
    # the tick rule starts again: trade 3 is not an uptick from trade 2's price
    assert signs.tick_rule(t.trades["price"].astype(float)).tolist() == [0, 1, 1, 1]
    assert signs.tick_rule(t.trades["price"].astype(float), t.trades["session"]).tolist() == [
        0, 1, 0, 0]  # fmt: skip
    # quotes stand for 50 and 100 ns: spreads 100 / 10,050 and 200 / 10,300
    q = 1e4 * (50 * 100 / 10_050 + 100 * 200 / 10_300) / 150
    assert signs.quoted_spread_bps(t) == pytest.approx(q)
    assert signs.durations(t).tolist() == [50, 100]
    # 30 ns after the trade at 40 is past session 0's known book: no impact measured there
    sp = signs.spreads_bps(t, (30,))
    sell = -2e4 * (10_200 - 10_300) / 10_300  # sells at 10,200 under a mid of 10,300
    eff = [2e4 * (10_100 - 10_050) / 10_050, 2e4 * (10_200 - 10_050) / 10_050, sell, sell]
    assert sp["effective"] == pytest.approx(np.mean(eff))
    assert sp["impact_30"] == pytest.approx(0.0)  # trades at 10, 110, 120 only, mids unchanged


def test_tape_never_changes_the_callers_columns() -> None:
    q = {c: np.array([1, 0, 10_000, 5, 10_100, 5][i:i + 1]) for i, c in
         enumerate(("seq", "ts", "bid", "bid_size", "ask", "ask_size"))}  # fmt: skip
    t_cols = {c: np.zeros(0, np.int64) for c in ("seq", "ts", "price", "shares", "sign", "hidden")}
    t = TapeData("X", q, t_cols, 0, 10)
    assert "session" not in q and "session" not in t_cols
    assert t.quotes["session"].tolist() == [0] and t.trades["session"].size == 0
