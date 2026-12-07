"""A cached tape for one Kraken symbol, built once from the raw recording (H2 on crypto).

The raw rows are replayed in the order they were written, which is the order they arrived.
They are never sorted by receive time: that is wall-clock time, which steps back when the
clock syncs. Every book message goes through ``KrakenBook``, so the checksum is verified again
on the way. The tape keeps, like the ITCH tape:

* quotes: a row whenever the best bid or ask (price or size) changes: ``seq`` (row number in
  arrival order), ``ts`` (exchange time), best bid and size, best ask and size, ``session``;
* trades: ``seq``, ``ts``, price, size (``shares``, in coins), the taker's side as the true sign
  (+1 buy, -1 sell), ``hidden`` (always 0), ``session``.

Prices are whole ticks (BTC/USD 0.1, ETH/USD 0.01), checked on every level; a price off the
tick grid raises. Sizes are floats (coins).

Times are Kraken's own timestamps (microseconds), which are the same clock for books and
trades, so the local clock's offset does not enter. They are made non-decreasing per symbol in
arrival order (a later row never goes back in time; the number and size of such repairs are
kept). A snapshot has no timestamp, so its quote takes the time of the symbol's next
timestamped message.

Levels: for multi-level order-flow imbalance (Xu, Gould and Howison 2019) the replay also
adds up, for each of the best ``LEVELS`` levels m, the Cont-Kukanov-Stoikov contribution e^m
of every book event (the formula applied to the m-th best bid and ask), and the depth
(bid size + ask size) / 2 at that level after the event, into 1-second bins. Bins start at
each session's span start, the same origin as the OFI study's interval grid, so 1, 10 and
60-second intervals are exact sums of bins; an event at time t falls in the bin (a, a + 1 s]
that holds it, as in ``ofi.intervals``. Level 1 matches the OFI computed from the quotes.
Storing every level of every event instead would take gigabytes.

Sessions: every book snapshot starts a new session (Kraken sends one on each subscribe, and
the recorder resubscribes after every reconnect or checksum mismatch). From a book subscribe
acknowledgement (a new connection) or a checksum mismatch until the next snapshot the book is
not trusted: updates are skipped and trades are dropped (both counted). A session's span runs
from its snapshot to its last message, clipped to the window. Studies never compute a return,
an OFI sum or a lag across two sessions.
"""

from __future__ import annotations

import json
from array import array
from dataclasses import asdict, dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from quant_micro import kraken
from quant_micro.book import Side
from quant_micro.errors import ChecksumMismatchError, DataInputError, InvalidParameterError
from quant_micro.quality import rows
from quant_micro.tape import QUOTE_COLS, TRADE_COLS, TapeData

TICKS = {"BTC/USD": Decimal("0.1"), "ETH/USD": Decimal("0.01")}
DEPTH = 25
LEVELS = 10  # levels kept for multi-level OFI
BIN_NS = 1_000_000_000
Levels = tuple[tuple[int, float, int, float], ...]  # per level: bid, bid size, ask, ask size


def file_stem(symbol: str) -> str:
    return symbol.replace("/", "-")


def to_ticks(price: Decimal, tick: Decimal) -> int:
    """A price as a whole number of ticks; raises if it is off the tick grid."""
    q, r = divmod(price, tick)
    if r != 0:
        raise DataInputError(f"price {price} is not a multiple of the tick {tick}")
    return int(q)


@dataclass
class BuildStats:
    """What the replay saw, kept next to the tape and reported by the studies."""

    symbol: str
    tick: str
    start_ns: int
    end_ns: int
    rows: int = 0  # rows of this symbol (book, trade, control)
    book_messages: int = 0
    snapshots: int = 0
    verified: int = 0
    mismatched: int = 0
    skipped_updates: int = 0  # updates while the book was not trusted
    trades: int = 0
    dropped_trades: int = 0  # trades while the book was not trusted
    ts_repairs: int = 0  # timestamps raised to keep them non-decreasing
    max_repair_ms: float = 0.0
    spans: list[list[int]] = field(default_factory=list)  # per session: [start, end) ns


class _Columns:
    """Growing int64 / float64 columns (array.array keeps tens of millions of rows small)."""

    def __init__(self, cols: tuple[str, ...], floats: tuple[str, ...]) -> None:
        self.data = {c: array("d" if c in floats else "q") for c in cols}

    def add(self, **values: Any) -> None:
        for c, v in values.items():
            self.data[c].append(v)

    def table(self) -> pa.Table:
        return pa.table({c: np.frombuffer(a, dtype=np.float64 if a.typecode == "d" else np.int64)
                         for c, a in self.data.items()})  # fmt: skip


@dataclass
class _Replay:
    symbol: str
    tick: Decimal
    stats: BuildStats
    book: kraken.KrakenBook
    quotes: _Columns = field(default_factory=lambda: _Columns(
        (*QUOTE_COLS, "session"), ("bid_size", "ask_size")))  # fmt: skip
    trades: _Columns = field(default_factory=lambda: _Columns(
        (*TRADE_COLS, "session", "trade_id"), ("shares",)))  # fmt: skip
    trusted: bool = False
    session: int = -1
    last_ts: int | None = None
    pending: tuple[int, tuple[int, float, int, float]] | None = None  # snapshot quote, no ts
    top: tuple[int, float, int, float] | None = None
    prev_levels: Levels | None = None
    origin: int | None = None  # this session's bin origin (its span start)
    bins: dict[tuple[int, int], list[float]] = field(default_factory=dict)

    def stamp(self, ts: int) -> int:
        """Exchange time made non-decreasing in arrival order."""
        if self.last_ts is not None and ts < self.last_ts:
            self.stats.ts_repairs += 1
            self.stats.max_repair_ms = max(self.stats.max_repair_ms, (self.last_ts - ts) / 1e6)
            ts = self.last_ts
        self.last_ts = ts
        if self.pending is not None:  # the snapshot's quote takes this first timestamp
            seq, (b, bs, a, as_) = self.pending
            self.pending = None
            self._quote(seq, ts, b, bs, a, as_)
        if self.trusted:
            self.stats.spans[self.session][1] = ts
        return ts

    def _quote(self, seq: int, ts: int, b: int, bs: float, a: int, as_: float) -> None:
        if not self.stats.spans[self.session][0]:
            self.stats.spans[self.session][0] = ts
            self.origin = max(ts, self.stats.start_ns)  # the span start, after clipping
        self.quotes.add(seq=seq, ts=ts, bid=b, bid_size=bs, ask=a, ask_size=as_,
                        session=self.session)  # fmt: skip

    def best(self) -> tuple[int, float, int, float]:
        bid, ask = self.book.book.best(Side.BID), self.book.book.best(Side.ASK)
        b = (to_ticks(bid[0], self.tick), float(bid[1])) if bid else (0, 0.0)
        a = (to_ticks(ask[0], self.tick), float(ask[1])) if ask else (0, 0.0)
        return b[0], b[1], a[0], a[1]

    def levels(self) -> Levels:
        """The best ``LEVELS`` levels each side in ticks (0 where a side has fewer)."""
        bids = self.book.book.top(Side.BID, LEVELS)
        asks = self.book.book.top(Side.ASK, LEVELS)
        out = []
        for m in range(LEVELS):
            b = (int(bids[m][0] / self.tick), float(bids[m][1])) if m < len(bids) else (0, 0.0)
            a = (int(asks[m][0] / self.tick), float(asks[m][1])) if m < len(asks) else (0, 0.0)
            out.append((b[0], b[1], a[0], a[1]))
        return tuple(out)

    def add_levels(self, ts: int, lv: Levels) -> None:
        """Each level's e^m against the previous event, and its depth, into ts's bin."""
        prev, self.prev_levels = self.prev_levels, lv
        if prev is None or lv == prev or self.origin is None or ts <= self.origin:
            return
        k = (ts - self.origin - 1) // BIN_NS
        row = self.bins.setdefault((self.session, k), [0.0] * (2 * LEVELS + 1))
        for m, ((bp, bq, ap, aq), (bp0, bq0, ap0, aq0)) in enumerate(zip(lv, prev, strict=True)):
            if bp and bp0 and ap and ap0:  # a missing level carries no queue
                row[m] += ((bp >= bp0) * bq - (bp <= bp0) * bq0
                           - (ap <= ap0) * aq + (ap >= ap0) * aq0)  # fmt: skip
            row[LEVELS + m] += (bq + aq) / 2
        row[-1] += 1

    def on_book(self, seq: int, msg: kraken.BookMessage) -> None:
        self.stats.book_messages += 1
        if msg.kind == "snapshot":
            self.stats.snapshots += 1
            self.session += 1
            self.stats.spans.append([0, 0])
            self.trusted, self.top, self.pending = True, None, None
            self.prev_levels, self.origin = None, None
        elif not self.trusted:
            self.stats.skipped_updates += 1
            return
        for levels in (msg.bids, msg.asks):
            for price, _size in levels:
                to_ticks(price, self.tick)  # every level on the grid, not only the best
        try:
            self.book.on_message(msg)
            self.stats.verified += 1
        except ChecksumMismatchError:
            self.stats.mismatched += 1
            self.trusted = False  # the recorder resubscribed; wait for its snapshot
            return
        top = self.best()
        lv = self.levels()
        if msg.exchange_ns is None:  # a snapshot: its quote waits for the next timestamp
            self.pending, self.top, self.prev_levels = (seq, top), top, lv
            return
        ts = self.stamp(msg.exchange_ns)
        if top != self.top:
            self.top = top
            self._quote(seq, ts, *top)
        self.add_levels(ts, lv)

    def on_trade(self, seq: int, t: dict[str, Any]) -> None:
        self.stats.trades += 1
        ts = self.stamp(kraken.iso_ns(t["timestamp"]))
        if not self.trusted:
            self.stats.dropped_trades += 1
            return
        side = t["side"]
        if side not in ("buy", "sell"):
            raise DataInputError(f"unknown taker side {side!r}")
        price, qty = t["price"], t["qty"]
        if not isinstance(price, Decimal) or not isinstance(qty, Decimal) or qty <= 0:
            raise DataInputError(f"bad trade price or size: {price}, {qty}")
        self.trades.add(seq=seq, ts=ts, price=to_ticks(price, self.tick), shares=float(qty),
                        sign=1 if side == "buy" else -1, hidden=0, session=self.session,
                        trade_id=int(t["trade_id"]))  # fmt: skip


def _is_book_subscribe(m: dict[str, Any], symbol: str) -> bool:
    res = m.get("result")
    return (m.get("method") == "subscribe" and isinstance(res, dict)
            and res.get("channel") == "book" and res.get("symbol") == symbol)  # fmt: skip


def replay(raw: Path, symbol: str, start_ns: int, end_ns: int) -> _Replay:
    """Replay one symbol's rows received in [start_ns, end_ns), in arrival order."""
    if symbol not in TICKS:
        raise InvalidParameterError(f"no tick size known for {symbol}")
    if end_ns <= start_ns:
        raise InvalidParameterError("the window must end after it starts")
    stats = BuildStats(symbol, str(TICKS[symbol]), start_ns, end_ns)
    r = _Replay(symbol, TICKS[symbol], stats, kraken.KrakenBook(symbol, DEPTH))
    # a cheap text filter before parsing (the recorder stores Kraken's compact JSON as sent)
    needles = (f'"symbol":"{symbol}"', f'"symbol": "{symbol}"')
    for seq, (ns, channel, payload) in enumerate(rows(raw, "kraken", end_ns)):
        if ns < start_ns or not any(n in payload for n in needles):
            continue
        stats.rows += 1
        if channel == "control":
            if _is_book_subscribe(json.loads(payload), symbol):
                r.trusted = False  # a new connection: nothing is trusted until the snapshot
        elif channel == "book":
            msg = kraken.parse(payload)
            if msg is not None and msg.symbol == symbol:
                r.on_book(seq, msg)
        elif channel == "trade":
            m = json.loads(payload, parse_float=Decimal)
            if m.get("type") == "update":
                for t in m.get("data", []):
                    if t.get("symbol") == symbol:
                        r.on_trade(seq, t)
    _clip_spans(stats)
    return r


def _clip_spans(stats: BuildStats) -> None:
    for span in stats.spans:
        span[0] = max(span[0], stats.start_ns)
        span[1] = min(span[1], stats.end_ns)
        if span[1] <= span[0]:  # a session with no timestamped message: nothing to analyse
            span[0] = span[1] = 0


def levels_table(r: _Replay) -> pa.Table:
    """The bins as columns: session, bin, e1..eM, d1..dM (depth sums), n (events)."""
    keys = sorted(r.bins)
    vals = np.array([r.bins[k] for k in keys], dtype=float).reshape(-1, 2 * LEVELS + 1)
    cols: dict[str, np.ndarray] = {
        "session": np.array([k[0] for k in keys], dtype=np.int64),
        "bin": np.array([k[1] for k in keys], dtype=np.int64),
    }
    for m in range(LEVELS):
        cols[f"e{m + 1}"] = vals[:, m]
        cols[f"d{m + 1}"] = vals[:, LEVELS + m]
    cols["n"] = vals[:, -1]
    return pa.table(cols)


def load_levels(out: Path, symbol: str) -> dict[str, np.ndarray]:
    """The level bins of a built tape (``levels_table``'s columns)."""
    t = pq.read_table(out / f"{file_stem(symbol)}_levels.parquet")
    return {c: t[c].to_numpy() for c in t.column_names}


def build(raw: Path, symbol: str, start_ns: int, end_ns: int, out: Path) -> BuildStats:
    """Replay and write ``<out>/<SYM>_quotes.parquet``, ``_trades.parquet`` and ``_meta.json``."""
    r = replay(raw, symbol, start_ns, end_ns)
    out.mkdir(parents=True, exist_ok=True)
    stem = file_stem(symbol)
    pq.write_table(r.quotes.table(), out / f"{stem}_quotes.parquet", compression="zstd")
    pq.write_table(r.trades.table(), out / f"{stem}_trades.parquet", compression="zstd")
    pq.write_table(levels_table(r), out / f"{stem}_levels.parquet", compression="zstd")
    (out / f"{stem}_meta.json").write_text(json.dumps(asdict(r.stats), indent=2) + "\n")
    return r.stats


def load(out: Path, symbol: str) -> TapeData:
    """A built tape as ``TapeData``: prices in ticks (tick = 1), one span per session, and
    each session's book known only up to the end of its span."""
    stem = file_stem(symbol)
    meta = json.loads((out / f"{stem}_meta.json").read_text())
    q = pq.read_table(out / f"{stem}_quotes.parquet")
    t = pq.read_table(out / f"{stem}_trades.parquet")
    spans = np.array(meta["spans"], dtype=np.int64).reshape(-1, 2)
    return TapeData(symbol, {c: q[c].to_numpy() for c in q.column_names},
                    {c: t[c].to_numpy() for c in t.column_names}, meta["start_ns"],
                    meta["end_ns"], tick=1, price_scale=float(meta["tick"]), spans=spans,
                    known_until=spans[:, 1].copy())  # fmt: skip


def stats(out: Path, symbol: str) -> dict[str, Any]:
    meta: dict[str, Any] = json.loads((out / f"{file_stem(symbol)}_meta.json").read_text())
    return meta
