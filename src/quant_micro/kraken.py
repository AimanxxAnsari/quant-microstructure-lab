"""Kraken WebSocket v2 ``book`` channel: parsing, book maintenance and the CRC32 checksum.

Messages are JSON with numbers written at full fixed precision (``0.00006000``); parse them
with ``json.loads(raw, parse_float=Decimal)`` so trailing zeros survive, because the checksum
is computed on the digits.

Checksum (Kraken's guide, v2): over the top 10 levels whatever the subscribed depth. For each
ask low to high, then each bid high to low: the price and the size as fixed-point text with
the decimal point and leading zeros removed, concatenated; CRC32 of asks + bids as an unsigned
32-bit integer.

Book maintenance: apply every level in a message, then truncate to the subscribed depth
(Kraken does not send deletes for levels that fall out of scope), then compare checksums.
"""

from __future__ import annotations

import datetime as dt
import json
import zlib
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from quant_micro.book import L2Book, Level, Side
from quant_micro.errors import ChecksumMismatchError, DataInputError, InvalidParameterError

CHECKSUM_LEVELS = 10
URL = "wss://ws.kraken.com/v2"


@dataclass(frozen=True)
class BookMessage:
    kind: str  # "snapshot" or "update"
    symbol: str
    bids: tuple[Level, ...]
    asks: tuple[Level, ...]
    checksum: int
    exchange_ns: int | None  # update timestamp (snapshots have none)


def _digits(x: Decimal) -> str:
    # format(x, "f") keeps trailing zeros and never uses exponent notation (str() would
    # print 0.00000001 as 1E-8)
    return format(x, "f").replace(".", "").lstrip("0")


def checksum(book: L2Book) -> int:
    asks = "".join(_digits(p) + _digits(q) for p, q in book.top(Side.ASK, CHECKSUM_LEVELS))
    bids = "".join(_digits(p) + _digits(q) for p, q in book.top(Side.BID, CHECKSUM_LEVELS))
    return zlib.crc32((asks + bids).encode()) & 0xFFFFFFFF


def iso_ns(stamp: str) -> int:
    """ISO 8601 UTC timestamp (Kraken's format, microseconds) to integer nanoseconds."""
    t = dt.datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    if t.tzinfo is None:
        raise DataInputError(f"timestamp without a time zone: {stamp}")
    epoch = dt.datetime(1970, 1, 1, tzinfo=dt.UTC)
    delta = t - epoch
    return (delta.days * 86_400 + delta.seconds) * 1_000_000_000 + delta.microseconds * 1_000


def _levels(rows: Any) -> tuple[Level, ...]:
    out = []
    for row in rows:
        p, q = row.get("price"), row.get("qty")
        if not isinstance(p, Decimal) or not isinstance(q, Decimal):
            raise DataInputError("price and qty must be parsed as Decimal")
        out.append((p, q))
    return tuple(out)


def parse(raw: str | bytes) -> BookMessage | None:
    """A ``book`` snapshot or update, or None for any other message (acks, heartbeats)."""
    m = json.loads(raw, parse_float=Decimal)
    if m.get("channel") != "book" or m.get("type") not in ("snapshot", "update"):
        return None
    data = m.get("data")
    if not isinstance(data, list) or len(data) != 1:
        raise DataInputError("a book message carries exactly one symbol")
    d = data[0]
    stamp = d.get("timestamp")
    return BookMessage(m["type"], d["symbol"], _levels(d.get("bids", [])),
                       _levels(d.get("asks", [])), int(d["checksum"]),
                       iso_ns(stamp) if stamp else None)  # fmt: skip


class KrakenBook:
    """One symbol's book kept in step with the feed; every message is checksum-verified."""

    def __init__(self, symbol: str, depth: int = 10) -> None:
        if depth not in (10, 25, 100, 500, 1000):
            raise InvalidParameterError("Kraken book depth is 10, 25, 100, 500 or 1000")
        self.symbol, self.depth, self.book = symbol, depth, L2Book()
        self.synced = False

    def on_message(self, msg: BookMessage) -> None:
        """Apply a snapshot or update; raises ChecksumMismatchError if the result disagrees
        with Kraken's checksum (the caller must resubscribe for a fresh snapshot)."""
        if msg.symbol != self.symbol:
            raise DataInputError(f"message for {msg.symbol}, book for {self.symbol}")
        if msg.kind == "snapshot":
            self.book.clear()
            self.synced = True
        elif not self.synced:
            raise DataInputError("update before the first snapshot")
        for side, levels in ((Side.BID, msg.bids), (Side.ASK, msg.asks)):
            for price, size in levels:
                self.book.apply(side, price, size)
        self.book.truncate(self.depth)
        got = checksum(self.book)
        if got != msg.checksum:
            self.synced = False
            raise ChecksumMismatchError(f"{self.symbol}: local {got}, Kraken {msg.checksum}")
