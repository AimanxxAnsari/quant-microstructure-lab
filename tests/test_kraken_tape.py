"""The Kraken tape on a handmade recording: quotes only when the top of the book changes, true
signs from the taker side, prices in ticks, sessions at each snapshot, an untrusted book after
a checksum mismatch or a new connection, timestamps kept non-decreasing, and the window."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from quant_micro import kraken
from quant_micro import kraken_tape as KT
from quant_micro.book import Side
from quant_micro.errors import DataInputError, InvalidParameterError
from quant_micro.storage import ParquetSink
from tests.test_kraken import EXAMPLE

S = 1_000_000_000
T0 = 1_796_000_000 * S  # receive times
US = 1_000  # ns per microsecond


def _stamp(us: int) -> str:
    """Exchange time T0 + us microseconds as Kraken writes it."""
    ns = T0 + us * US
    sec, frac = divmod(ns, S)
    import datetime as dt

    t = dt.datetime.fromtimestamp(sec, tz=dt.UTC)
    return t.strftime("%Y-%m-%dT%H:%M:%S") + f".{frac // US:06d}Z"


class Feed:
    """Writes book messages with correct checksums, by tracking the book Kraken would have."""

    def __init__(self) -> None:
        self.book = kraken.KrakenBook("BTC/USD", KT.DEPTH)
        msg = kraken.parse(EXAMPLE)
        assert msg is not None
        self.book.on_message(msg)

    def update(self, bids: list[tuple[str, str]], asks: list[tuple[str, str]], us: int,
               crc_offset: int = 0) -> str:  # fmt: skip
        for book_side, levels in ((Side.BID, bids), (Side.ASK, asks)):
            for p, q in levels:
                self.book.book.apply(book_side, Decimal(p), Decimal(q))
        self.book.book.truncate(KT.DEPTH)
        crc = kraken.checksum(self.book.book) + crc_offset

        def side(rows: list[tuple[str, str]]) -> str:
            return ",".join(f'{{"price":{p},"qty":{q}}}' for p, q in rows)

        return (f'{{"channel":"book","type":"update","data":[{{"symbol":"BTC/USD",'
                f'"bids":[{side(bids)}],"asks":[{side(asks)}],"checksum":{crc},'
                f'"timestamp":"{_stamp(us)}"}}]}}')  # fmt: skip


def _trade(side: str, price: str, qty: str, us: int, tid: int, sym: str = "BTC/USD") -> str:
    return (f'{{"channel":"trade","type":"update","data":[{{"symbol":"{sym}","side":"{side}",'
            f'"price":{price},"qty":{qty},"ord_type":"market","trade_id":{tid},'
            f'"timestamp":"{_stamp(us)}"}}]}}')  # fmt: skip


SUBSCRIBE = json.dumps(
    {"method": "subscribe", "success": True,
     "result": {"channel": "book", "depth": 25, "symbol": "BTC/USD"}})  # fmt: skip
ETH = ('{"channel":"book","type":"update","data":[{"symbol":"ETH/USD","bids":[],"asks":[],'
       '"checksum":1,"timestamp":"2026-12-01T00:00:00.000000Z"}]}')  # fmt: skip


def _recording(root: Path) -> None:
    f = Feed()
    sink = ParquetSink(root, 3600)
    add = [0]

    def put(channel: str, payload: str) -> None:
        add[0] += 1
        sink.add("kraken", channel, payload, T0 + add[0] * S)

    put("control", SUBSCRIBE)  # seq 0
    put("book", EXAMPLE)  # seq 1: snapshot, best 45283.5 x 0.1 / 45285.2 x 0.001
    put("book", ETH)  # seq 2: another symbol, ignored
    put("trade", _trade("buy", "45285.2", "0.00100000", 100, 1))  # seq 3: takes the snapshot's
    put("book", f.update([], [("45285.2", "0.00000000")], 100))  # seq 4: best ask lifted
    put("book", f.update([("45270.0", "1.0")], [], 200))  # seq 5: deep level, top unchanged
    put("book", f.update([("45283.5", "0.3")], [], 150))  # seq 6: clock earlier: repaired
    put("book", f.update([("45283.5", "0.4")], [], 300, crc_offset=1))  # seq 7: mismatch
    put("book", f.update([("45283.5", "0.5")], [], 400))  # seq 8: skipped, book untrusted
    put("trade", _trade("sell", "45283.5", "0.2", 450, 2))  # seq 9: dropped
    put("book", EXAMPLE)  # seq 10: snapshot, session 1
    put("trade", _trade("sell", "45283.5", "0.05", 500, 3))  # seq 11
    put("control", SUBSCRIBE)  # seq 12: a new connection
    put("trade", _trade("buy", "45285.2", "0.1", 600, 4))  # seq 13: dropped, no snapshot yet
    sink.flush()


def test_tape_from_a_handmade_recording(tmp_path: Path) -> None:
    _recording(tmp_path / "raw")
    st = KT.build(tmp_path / "raw", "BTC/USD", T0, T0 + 3600 * S, tmp_path / "tape")
    t = KT.load(tmp_path / "tape", "BTC/USD")
    q, tr = t.quotes, t.trades
    # quotes: the snapshot (stamped by the trade after it), the lifted ask, the bigger bid,
    # and the second snapshot (stamped by the trade after it)
    assert q["seq"].tolist() == [1, 4, 6, 10]
    assert q["ts"].tolist() == [T0 + 100 * US, T0 + 100 * US, T0 + 200 * US, T0 + 500 * US]
    assert q["bid"].tolist() == [452835, 452835, 452835, 452835]  # ticks of 0.1
    assert q["ask"].tolist() == [452852, 452864, 452864, 452852]
    assert q["bid_size"].tolist() == pytest.approx([0.1, 0.1, 0.3, 0.1])
    assert q["session"].tolist() == [0, 0, 0, 1]
    assert tr["seq"].tolist() == [3, 11]
    assert tr["sign"].tolist() == [1, -1]  # the taker's side
    assert tr["price"].tolist() == [452852, 452835]
    assert tr["session"].tolist() == [0, 1]
    assert (t.tick, t.price_scale, t.tick_size) == (1, 0.1, pytest.approx(0.1))
    assert (st.snapshots, st.mismatched, st.skipped_updates) == (2, 1, 1)
    assert (st.trades, st.dropped_trades) == (4, 2)
    assert (st.ts_repairs, st.max_repair_ms) == (1, pytest.approx(0.05))
    # session 0 runs from its snapshot's quote to the last trusted message (the repaired one);
    # session 1 holds one trade, so its span is empty
    assert t.span_array.tolist() == [[T0 + 100 * US, T0 + 200 * US], [0, 0]]


def test_window_and_tick_grid(tmp_path: Path) -> None:
    _recording(tmp_path / "raw")
    # a window ending before the mismatch keeps only the first rows
    r = KT.replay(tmp_path / "raw", "BTC/USD", T0, T0 + 6 * S)
    assert np.frombuffer(r.quotes.data["seq"], dtype=np.int64).tolist() == [1, 4]
    assert KT.to_ticks(Decimal("45285.2"), Decimal("0.1")) == 452852
    assert KT.to_ticks(Decimal("1676.67"), Decimal("0.01")) == 167667
    with pytest.raises(DataInputError):
        KT.to_ticks(Decimal("1676.675"), Decimal("0.01"))
    with pytest.raises(InvalidParameterError):
        KT.replay(tmp_path / "raw", "SOL/USD", T0, T0 + S)
    with pytest.raises(InvalidParameterError):
        KT.replay(tmp_path / "raw", "BTC/USD", T0, T0)


def test_off_grid_price_in_the_book_is_refused(tmp_path: Path) -> None:
    sink = ParquetSink(tmp_path / "raw", 3600)
    sink.add("kraken", "book", EXAMPLE.replace("45276.6", "45276.65"), T0)
    sink.flush()
    with pytest.raises(DataInputError):
        KT.replay(tmp_path / "raw", "BTC/USD", T0 - S, T0 + S)


def _lv(*levels: tuple[int, float, int, float]) -> KT.Levels:
    pad = [(0, 0.0, 0, 0.0)] * (KT.LEVELS - len(levels))
    return tuple(list(levels) + pad)


def test_level_bins_by_hand() -> None:
    r = KT._Replay("BTC/USD", Decimal("0.1"), KT.BuildStats("BTC/USD", "0.1", 0, 10 * S),
                   kraken.KrakenBook("BTC/USD", KT.DEPTH))  # fmt: skip
    r.session, r.origin = 0, 1_000
    r.prev_levels = _lv((100, 5.0, 101, 7.0), (99, 2.0, 102, 1.0))
    # level 1: bid queue grows by 3 (+3); level 2: ask queue grows by 4 (-4)
    r.add_levels(1_500, _lv((100, 8.0, 101, 7.0), (99, 2.0, 102, 5.0)))
    # one second later: level 1 bid falls (-8, the old queue left); level 2 unchanged (0)
    r.add_levels(1_000 + S + 1, _lv((99, 2.0, 101, 7.0), (99, 2.0, 102, 5.0)))
    r.add_levels(1_000 + S + 2, _lv((99, 2.0, 101, 7.0), (99, 2.0, 102, 5.0)))  # no change
    r.add_levels(1_000, _lv((99, 3.0, 101, 7.0), (99, 2.0, 102, 5.0)))  # at the origin: out
    b0, b1 = r.bins[(0, 0)], r.bins[(0, 1)]
    assert (b0[0], b0[1], b0[-1]) == (3.0, -4.0, 1.0)
    assert (b0[KT.LEVELS], b0[KT.LEVELS + 1]) == (7.5, 3.5)  # depths after the event
    # level 2 after the bid fell: the old level 1 (99 x 2) is now level 1, level 2 is 99 x 2
    assert (b1[0], b1[1], b1[-1]) == (-8.0, 0.0, 1.0)
    assert set(r.bins) == {(0, 0), (0, 1)}
