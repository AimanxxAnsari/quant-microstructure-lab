"""Binance diff-depth sync on handmade sequences: the documented procedure, every gap caught,
stale events ignored, and the snapshot comparison that finds stale levels."""

from __future__ import annotations

import json
from decimal import Decimal

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from quant_micro.binance import (
    BinanceBook,
    DepthEvent,
    Snapshot,
    compare,
    parse_event,
    parse_snapshot,
)
from quant_micro.book import L2Book, Side
from quant_micro.errors import DataInputError, SequenceGapError

D = Decimal


def ev(first: int, final: int, bids: dict[str, str] | None = None,
       asks: dict[str, str] | None = None) -> DepthEvent:  # fmt: skip
    return DepthEvent("BTCUSDT", first, final, 0,
                      tuple((D(p), D(q)) for p, q in (bids or {}).items()),
                      tuple((D(p), D(q)) for p, q in (asks or {}).items()))  # fmt: skip


SNAP = Snapshot(100, ((D("99"), D("1")), (D("98"), D("2"))), ((D("101"), D("1")),))


def test_documented_sync_drops_old_events_and_applies_the_rest() -> None:
    bb = BinanceBook("BTCUSDT")
    bb.on_event(ev(95, 99, {"99": "5"}))  # wholly before the snapshot: dropped
    bb.on_event(ev(100, 103, {"97": "3"}))  # straddles 101: applied
    bb.on_event(ev(104, 104, asks={"101": "0"}))  # deletes the ask
    assert not bb.synced
    assert bb.on_snapshot(SNAP)
    assert bb.last_id == 104
    assert bb.book.top(Side.BID) == [(D("99"), D("1")), (D("98"), D("2")), (D("97"), D("3"))]
    assert bb.book.top(Side.ASK) == []


def test_snapshot_older_than_the_buffer_must_be_fetched_again() -> None:
    bb = BinanceBook("BTCUSDT")
    bb.on_event(ev(150, 160))
    assert bb.on_snapshot(SNAP) is False  # L = 100 < U = 150
    assert not bb.synced


def test_first_event_must_straddle_the_snapshot() -> None:
    bb = BinanceBook("BTCUSDT")
    bb.on_event(ev(90, 95))
    bb.on_event(ev(103, 110))  # 101 and 102 missing
    with pytest.raises(SequenceGapError, match="does not cover"):
        bb.on_snapshot(SNAP)


def test_snapshot_before_any_event_is_refused() -> None:
    # found live: a snapshot taken before the stream's first event made a false gap
    bb = BinanceBook("BTCUSDT")
    assert bb.on_snapshot(SNAP) is False
    bb.on_event(ev(150, 160))  # the stream starts after the snapshot
    assert bb.on_snapshot(SNAP) is False  # too old: fetch again, not a gap


def test_gaps_are_loud_and_old_events_are_ignored() -> None:
    bb = BinanceBook("BTCUSDT")
    bb.on_event(ev(101, 101))
    assert bb.on_snapshot(SNAP)
    bb.on_event(ev(95, 100, {"99": "9"}))  # already in the snapshot: ignored
    assert dict(bb.book.top(Side.BID))[D("99")] == D("1")
    bb.on_event(ev(101, 105))
    with pytest.raises(SequenceGapError, match="106 to 107 missing"):
        bb.on_event(ev(108, 110))
    assert not bb.synced
    bb.reset()
    assert bb.book.depth(Side.BID) == 0 and not bb.buffer


@settings(max_examples=200, deadline=None)
@given(st.lists(st.tuples(st.integers(1, 4), st.integers(0, 3), st.integers(0, 3)),
                min_size=2, max_size=40), st.data())  # fmt: skip
def test_random_streams_rebuild_exactly_and_any_dropped_event_is_caught(
    steps: list[tuple[int, int, int]], data: st.DataObject
) -> None:
    # build a contiguous event stream with random level changes and a reference book
    events, ref, next_id = [], L2Book(), 101
    for size, price, qty in steps:
        bids = {str(90 + price): str(qty)}
        events.append(ev(next_id, next_id + size - 1, bids))
        ref.apply(Side.BID, D(str(90 + price)), D(str(qty)))
        next_id += size
    bb = BinanceBook("BTCUSDT")
    for e in events:  # buffered, then synced from the snapshot
        bb.on_event(e)
    assert bb.on_snapshot(Snapshot(100, (), ()))
    assert bb.book.top(Side.BID) == ref.top(Side.BID)
    # dropping the first event leaves a hole before the stream: the snapshot must be refused
    first_missing = BinanceBook("BTCUSDT")
    for e in events[1:]:
        first_missing.on_event(e)
    assert first_missing.on_snapshot(Snapshot(100, (), ())) is False
    # dropping any later event (not the last) must raise a gap
    drop = data.draw(st.integers(1, len(events) - 2)) if len(events) > 2 else None
    if drop is not None:
        bb2 = BinanceBook("BTCUSDT")
        bb2.on_event(events[0])
        assert bb2.on_snapshot(Snapshot(100, (), ()))
        with pytest.raises(SequenceGapError):
            for e in events[1:drop] + events[drop + 1 :]:
                bb2.on_event(e)


def test_compare_finds_stale_levels_and_skips_touched_ones() -> None:
    book = L2Book()
    for p, q in (("99", "1"), ("98", "2"), ("97", "4")):
        book.apply(Side.BID, D(p), D(q))
    snap = Snapshot(200, ((D("99"), D("1")), (D("98"), D("3"))), ())
    c = compare(book, snap)
    assert c.compared == 2 and c.mismatched == 1  # 97 is outside the snapshot's range
    assert "98" in c.examples[0]
    ok = compare(book, snap, {Side.BID: {D("98")}, Side.ASK: set()})
    assert ok.compared == 1 and ok.mismatched == 0
    book.apply(Side.BID, D("98.5"), D("1"))  # a level the snapshot does not have: stale
    assert compare(book, snap).mismatched == 2


def test_levels_beyond_the_sync_snapshot_are_not_compared() -> None:
    bb = BinanceBook("BTCUSDT")
    bb.on_event(ev(101, 101))
    assert bb.on_snapshot(Snapshot(100, ((D("99"), D("1")), (D("98"), D("2"))),
                                   ((D("101"), D("1")),)))  # fmt: skip
    assert (bb.bid_floor, bb.ask_ceiling) == (D("98"), D("101"))
    # a later, deeper snapshot shows a bid at 97 that never changed, so was never sent
    deeper = Snapshot(200, ((D("99"), D("1")), (D("98"), D("2")), (D("97"), D("5"))), ())
    assert compare(bb.book, deeper).mismatched == 1
    windowed = compare(bb.book, deeper, None, bb.bid_floor, bb.ask_ceiling)
    assert windowed.mismatched == 0
    assert windowed.compared == 2  # 97 is excluded from both sides, not counted as missing


def test_parsing() -> None:
    raw = json.dumps({"e": "depthUpdate", "E": 1700000000123, "s": "BTCUSDT", "U": 5, "u": 7,
                      "b": [["60614.30000000", "0.00100000"]], "a": []})  # fmt: skip
    e = parse_event(raw)
    assert e is not None and e.exchange_ns == 1_700_000_000_123_000_000
    assert e.bids == ((D("60614.30000000"), D("0.00100000")),)
    assert parse_event('{"result": null, "id": 1}') is None
    s = parse_snapshot('{"lastUpdateId": 9, "bids": [["1.0", "2.0"]], "asks": []}')
    assert s.last_id == 9 and s.bids == ((D("1.0"), D("2.0")),)
    with pytest.raises(DataInputError):
        parse_event(json.dumps({"e": "depthUpdate", "E": 1, "s": "X", "U": 9, "u": 7,
                                "b": [], "a": []}))  # fmt: skip
    with pytest.raises(DataInputError):
        BinanceBook("ETHUSDT").on_event(ev(1, 2))
