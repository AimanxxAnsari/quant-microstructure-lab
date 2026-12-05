"""Kraken v2 book: the checksum on Kraken's own worked example, parsing that keeps every digit,
book maintenance (deletes, truncation) and failures that must be loud."""

from __future__ import annotations

import json
from decimal import Decimal

import pytest

from quant_micro.book import L2Book, Side
from quant_micro.errors import ChecksumMismatchError, DataInputError, InvalidParameterError
from quant_micro.kraken import KrakenBook, _digits, checksum, iso_ns, parse

# Kraken's worked example (docs: guides/websockets/book-checksum-v2), expected 3310070434
EXAMPLE = """{"channel": "book", "type": "snapshot", "data": [{"symbol": "BTC/USD",
 "bids": [{"price": 45283.5, "qty": 0.10000000}, {"price": 45283.4, "qty": 1.54582015},
  {"price": 45282.1, "qty": 0.10000000}, {"price": 45281.0, "qty": 0.10000000},
  {"price": 45280.3, "qty": 1.54592586}, {"price": 45279.0, "qty": 0.07990000},
  {"price": 45277.6, "qty": 0.03310103}, {"price": 45277.5, "qty": 0.30000000},
  {"price": 45277.3, "qty": 1.54602737}, {"price": 45276.6, "qty": 0.15445238}],
 "asks": [{"price": 45285.2, "qty": 0.00100000}, {"price": 45286.4, "qty": 1.54571953},
  {"price": 45286.6, "qty": 1.54571109}, {"price": 45289.6, "qty": 1.54560911},
  {"price": 45290.2, "qty": 0.15890660}, {"price": 45291.8, "qty": 1.54553491},
  {"price": 45294.7, "qty": 0.04454749}, {"price": 45296.1, "qty": 0.35380000},
  {"price": 45297.5, "qty": 0.09945542}, {"price": 45299.5, "qty": 0.18772827}],
 "checksum": 3310070434}]}"""


def _update(bids: list[tuple[str, str]], asks: list[tuple[str, str]], crc: int) -> str:
    def side(rows: list[tuple[str, str]]) -> str:
        return ", ".join(f'{{"price": {p}, "qty": {q}}}' for p, q in rows)

    return (f'{{"channel": "book", "type": "update", "data": [{{"symbol": "BTC/USD", '
            f'"bids": [{side(bids)}], "asks": [{side(asks)}], "checksum": {crc}, '
            f'"timestamp": "2026-12-01T19:57:36.225788Z"}}]}}')  # fmt: skip


def _synced() -> KrakenBook:
    kb = KrakenBook("BTC/USD")
    msg = parse(EXAMPLE)
    assert msg is not None
    kb.on_message(msg)
    return kb


def test_checksum_on_krakens_worked_example() -> None:
    kb = _synced()  # raises if the checksum disagrees
    assert checksum(kb.book) == 3310070434


def test_parsing_keeps_trailing_zeros_and_never_uses_exponents() -> None:
    msg = parse(EXAMPLE)
    assert msg is not None and msg.asks[0] == (Decimal("45285.2"), Decimal("0.00100000"))
    assert _digits(Decimal("0.00100000")) == "100000"
    assert _digits(Decimal("45281.0")) == "452810"
    assert _digits(Decimal("1E-8")) == "1"  # str() would give "1E-8"
    assert _digits(Decimal("0.00000001")) == "1"


def _crc_after(change: tuple[Side, str, str], depth: int = 10) -> int:
    """Expected checksum after one change, from an independent rebuild of the book."""
    msg = parse(EXAMPLE)
    assert msg is not None
    book = L2Book()
    for side, levels in ((Side.BID, msg.bids), (Side.ASK, msg.asks)):
        for p, q in levels:
            book.apply(side, p, q)
    book.apply(change[0], Decimal(change[1]), Decimal(change[2]))
    book.truncate(depth)
    return checksum(book)


def test_update_delete_and_truncation() -> None:
    kb = _synced()
    # a new best bid pushes the 10th bid out of the depth-10 book (no delete is sent for it)
    crc = _crc_after((Side.BID, "45284.0", "0.50000000"))  # same digits as the message
    kb.on_message(parse(_update([("45284.0", "0.50000000")], [], crc)))  # type: ignore[arg-type]
    assert kb.book.best(Side.BID) == (Decimal("45284.0"), Decimal("0.50000000"))
    assert kb.book.depth(Side.BID) == 10
    assert Decimal("45276.6") not in dict(kb.book.top(Side.BID))
    # qty 0 deletes the best ask
    book = L2Book()
    for side in Side:
        for p, q in kb.book.top(side):
            book.apply(side, p, q)
    book.apply(Side.ASK, Decimal("45285.2"), Decimal("0"))
    kb.on_message(parse(_update([], [("45285.2", "0.00000000")], checksum(book))))  # type: ignore[arg-type]
    assert kb.book.best(Side.ASK)[0] == Decimal("45286.4")  # type: ignore[index]


def test_wrong_checksum_is_loud_and_unsyncs_the_book() -> None:
    kb = _synced()
    with pytest.raises(ChecksumMismatchError):
        kb.on_message(parse(_update([("45283.5", "0.20000000")], [], 1)))  # type: ignore[arg-type]
    assert not kb.synced
    with pytest.raises(DataInputError, match="before the first snapshot"):
        kb.on_message(parse(_update([], [], 0)))  # type: ignore[arg-type]


def test_other_messages_and_bad_input() -> None:
    assert parse('{"method": "subscribe", "success": true}') is None
    assert parse('{"channel": "heartbeat"}') is None
    with pytest.raises(DataInputError):
        KrakenBook("ETH/USD").on_message(parse(EXAMPLE))  # type: ignore[arg-type]
    with pytest.raises(InvalidParameterError):
        KrakenBook("BTC/USD", depth=7)
    with pytest.raises(DataInputError):
        L2Book().apply(Side.BID, 1.0, Decimal(1))  # type: ignore[arg-type]
    with pytest.raises(DataInputError):
        L2Book().apply(Side.BID, Decimal("-1"), Decimal(1))


def test_timestamps_to_nanoseconds() -> None:
    assert iso_ns("1970-01-01T00:00:01.000001Z") == 1_000_001_000
    assert iso_ns("2026-12-01T19:57:36.225788Z") % 1_000 == 0
    with pytest.raises(DataInputError):
        iso_ns("2026-12-01T19:57:36")


def test_book_ordering_and_crossing() -> None:
    b = L2Book()
    for p in ("100", "102", "101"):
        b.apply(Side.BID, Decimal(p), Decimal("1"))
        b.apply(Side.ASK, Decimal(p) + 10, Decimal("1"))
    assert [p for p, _ in b.top(Side.BID)] == [Decimal("102"), Decimal("101"), Decimal("100")]
    assert [p for p, _ in b.top(Side.ASK)] == [Decimal("110"), Decimal("111"), Decimal("112")]
    assert not b.crossed()
    b.apply(Side.BID, Decimal("115"), Decimal("1"))
    assert b.crossed()
    assert json.dumps(str(b.best(Side.BID)[0])) == '"115"'  # type: ignore[index]
