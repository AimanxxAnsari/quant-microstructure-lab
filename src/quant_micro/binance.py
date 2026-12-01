"""Binance spot diff-depth stream: snapshot plus diff sync, gap detection, snapshot checks.

Stream ``<symbol>@depth@100ms`` sends ``depthUpdate`` events: first and last update ids
``U`` and ``u``, event time ``E`` (ms), and changed levels as ``[price, size]`` strings (size
0 deletes). The REST snapshot ``/api/v3/depth`` carries ``lastUpdateId``. Sync (Binance's
"how to manage a local order book correctly", spot):

1. buffer stream events; fetch a snapshot;
2. if no event is buffered yet, or the snapshot's ``lastUpdateId`` L leaves a hole before the
   first buffered ``U`` (L + 1 < U), fetch again;
3. drop buffered events with ``u <= L``; the first kept event must straddle,
   ``U <= L + 1 <= u``;
4. from then on each event must start at most one after the book's id (``U <= id + 1``);
   events wholly in the past (``u <= id``) are ignored; a jump is a gap and the book must be
   rebuilt from a new snapshot.

A book can pass every sequence check and still hold stale levels, so ``compare`` checks it
against a fresh snapshot: every level the straddling event did not touch must match exactly.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from quant_micro.book import L2Book, Level, Side
from quant_micro.errors import DataInputError, SequenceGapError

STREAM_URL = "wss://stream.binance.com:9443/ws"
REST_URL = "https://api.binance.com/api/v3/depth"


@dataclass(frozen=True)
class DepthEvent:
    symbol: str
    first_id: int  # U
    final_id: int  # u
    exchange_ns: int  # E, ms in the feed
    bids: tuple[Level, ...]
    asks: tuple[Level, ...]

    def prices(self, side: Side) -> set[Decimal]:
        return {p for p, _ in (self.bids if side is Side.BID else self.asks)}


@dataclass(frozen=True)
class Snapshot:
    last_id: int
    bids: tuple[Level, ...]
    asks: tuple[Level, ...]


def _levels(rows: Any) -> tuple[Level, ...]:
    try:
        return tuple((Decimal(p), Decimal(q)) for p, q in rows)
    except (TypeError, ValueError, ArithmeticError) as e:
        raise DataInputError(f"bad level list: {rows!r:.80}") from e


def parse_event(raw: str | bytes) -> DepthEvent | None:
    """A ``depthUpdate`` event, or None for any other message."""
    m = json.loads(raw)
    if not isinstance(m, dict) or m.get("e") != "depthUpdate":
        return None
    first, final = int(m["U"]), int(m["u"])
    if first > final:
        raise DataInputError(f"event ids out of order: U {first} > u {final}")
    return DepthEvent(m["s"], first, final, int(m["E"]) * 1_000_000, _levels(m["b"]),
                      _levels(m["a"]))  # fmt: skip


def parse_snapshot(raw: str | bytes) -> Snapshot:
    m = json.loads(raw)
    return Snapshot(int(m["lastUpdateId"]), _levels(m["bids"]), _levels(m["asks"]))


@dataclass
class BinanceBook:
    """One symbol's book, synced from a snapshot and kept by contiguous events.

    Before a snapshot is accepted, events are buffered. ``on_snapshot`` returns False when the
    snapshot is older than the buffered events (fetch again). After a gap the book is unsynced
    and ``SequenceGapError`` is raised; start again with ``reset`` and a new snapshot.
    """

    symbol: str
    book: L2Book = field(default_factory=L2Book)
    last_id: int | None = None
    buffer: list[DepthEvent] = field(default_factory=list)
    # the depth the sync snapshot reached: below its lowest bid and above its highest ask the
    # book only knows levels that changed since, so it is incomplete there
    bid_floor: Decimal | None = None
    ask_ceiling: Decimal | None = None

    @property
    def synced(self) -> bool:
        return self.last_id is not None

    def reset(self) -> None:
        self.book.clear()
        self.last_id = None
        self.buffer.clear()
        self.bid_floor = self.ask_ceiling = None

    def on_event(self, ev: DepthEvent) -> None:
        if ev.symbol != self.symbol:
            raise DataInputError(f"event for {ev.symbol}, book for {self.symbol}")
        if self.last_id is None:
            self.buffer.append(ev)
            return
        if ev.final_id <= self.last_id:
            return  # already in the book
        if ev.first_id > self.last_id + 1:
            missing = (self.last_id + 1, ev.first_id - 1)
            self.last_id = None
            raise SequenceGapError(f"{self.symbol}: updates {missing[0]} to {missing[1]} missing")
        self._apply(ev)

    def on_snapshot(self, snap: Snapshot) -> bool:
        """Sync from a snapshot and the buffered events; False if it cannot be used yet: no
        event buffered (the stream may start after the snapshot, which would look like a
        gap), or the snapshot older than the first buffered event. Fetch again."""
        # Binance's text refetches when L < U; L = U - 1 joins up exactly (nothing missing),
        # so the test is L + 1 < U, and the straddle check below still guarantees continuity
        if not self.buffer or snap.last_id + 1 < self.buffer[0].first_id:
            return False
        self.book.clear()
        for side, levels in ((Side.BID, snap.bids), (Side.ASK, snap.asks)):
            for price, size in levels:
                self.book.apply(side, price, size)
        self.bid_floor = min((p for p, _ in snap.bids), default=None)
        self.ask_ceiling = max((p for p, _ in snap.asks), default=None)
        pending = [e for e in self.buffer if e.final_id > snap.last_id]
        self.buffer.clear()
        if pending and not pending[0].first_id <= snap.last_id + 1 <= pending[0].final_id:
            raise SequenceGapError(
                f"{self.symbol}: first event [{pending[0].first_id}, {pending[0].final_id}]"
                f" does not cover snapshot id {snap.last_id} + 1"
            )
        self.last_id = snap.last_id
        for ev in pending:
            self.on_event(ev)
        return True

    def _apply(self, ev: DepthEvent) -> None:
        for side, levels in ((Side.BID, ev.bids), (Side.ASK, ev.asks)):
            for price, size in levels:
                self.book.apply(side, price, size)
        self.last_id = ev.final_id


@dataclass(frozen=True)
class Comparison:
    compared: int  # levels checked (inside the snapshot's price range, untouched)
    mismatched: int  # sizes differ, or a level is on one side only
    examples: tuple[str, ...]


def compare(book: L2Book, snap: Snapshot, touched: dict[Side, set[Decimal]] | None = None,
            bid_floor: Decimal | None = None, ask_ceiling: Decimal | None = None,
            max_examples: int = 5) -> Comparison:  # fmt: skip
    """Check a book against a snapshot taken at an id inside the book's last event: every
    level the event did not touch must match exactly (levels it touched may legitimately
    differ), inside the price range both cover. A diff-built book only knows the depth its
    sync snapshot reached (``bid_floor``, ``ask_ceiling`` from ``BinanceBook``): deeper levels
    that never changed were never sent, so they are not compared."""
    skip = touched or {Side.BID: set(), Side.ASK: set()}
    compared = mismatched = 0
    examples: list[str] = []
    for side, levels in ((Side.BID, snap.bids), (Side.ASK, snap.asks)):
        theirs = dict(levels)
        if not theirs:
            continue
        lo, hi = min(theirs), max(theirs)
        if side is Side.BID and bid_floor is not None:
            lo = max(lo, bid_floor)
        if side is Side.ASK and ask_ceiling is not None:
            hi = min(hi, ask_ceiling)
        ours = {p: q for p, q in book.top(side) if lo <= p <= hi}
        theirs = {p: q for p, q in theirs.items() if lo <= p <= hi}  # same window for both
        for price in _union(ours, theirs):
            if price in skip.get(side, set()):
                continue
            compared += 1
            if ours.get(price) != theirs.get(price):
                mismatched += 1
                if len(examples) < max_examples:
                    examples.append(f"{side} {price}: ours {ours.get(price)}, "
                                    f"snapshot {theirs.get(price)}")  # fmt: skip
    return Comparison(compared, mismatched, tuple(examples))


def _union(a: dict[Decimal, Decimal], b: dict[Decimal, Decimal]) -> Iterable[Decimal]:
    return sorted(set(a) | set(b))


@dataclass
class Tracker:
    """A ``BinanceBook`` plus the live snapshot checks, with no I/O: the caller fetches
    snapshots and passes them in.

    Sync: ``needs_snapshot`` until ``on_snapshot`` accepts one. Check: ``begin_check`` holds
    incoming events while a fresh snapshot downloads; ``on_snapshot`` then applies the held
    events up to the one straddling the snapshot's id, compares every level that event did not
    touch, and applies the rest. Gaps raise ``SequenceGapError`` (call ``reset``, then sync).
    """

    symbol: str
    bb: BinanceBook = field(init=False)
    held: list[DepthEvent] | None = None

    def __post_init__(self) -> None:
        self.bb = BinanceBook(self.symbol)

    @property
    def needs_snapshot(self) -> bool:
        return not self.bb.synced

    def reset(self) -> None:
        self.bb.reset()
        self.held = None

    def begin_check(self) -> None:
        if self.bb.synced and self.held is None:
            self.held = []

    def on_event(self, ev: DepthEvent) -> None:
        if self.held is not None:
            self.held.append(ev)
        else:
            self.bb.on_event(ev)

    def on_snapshot(self, snap: Snapshot) -> str | Comparison:
        """'synced' or 'stale' (fetch again) when syncing; a Comparison, or 'skipped' when the
        snapshot is older than the book, when checking."""
        if self.held is None:
            return "synced" if self.bb.on_snapshot(snap) else "stale"
        held, self.held = self.held, None
        if self.bb.last_id is None or snap.last_id < self.bb.last_id:
            for e in held:
                self.bb.on_event(e)
            return "skipped"
        touched: dict[Side, set[Decimal]] = {Side.BID: set(), Side.ASK: set()}
        rest = []
        for e in held:
            if self.bb.last_id is not None and self.bb.last_id >= snap.last_id:
                rest.append(e)
                continue
            self.bb.on_event(e)
            if e.first_id <= snap.last_id < e.final_id:
                touched = {Side.BID: e.prices(Side.BID), Side.ASK: e.prices(Side.ASK)}
        result: str | Comparison = "skipped"
        if self.bb.last_id is not None and self.bb.last_id >= snap.last_id:
            result = compare(self.bb.book, snap, touched, self.bb.bid_floor, self.bb.ask_ceiling)
        for e in rest:
            self.bb.on_event(e)
        return result
