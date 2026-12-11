"""Nasdaq TotalView-ITCH 5.0: a streaming parser and an order-by-order book.

Files (``MMDDYYYY.NASDAQ_ITCH50.gz``) are a sequence of messages, each preceded by a 2-byte
big-endian length. Integers are big-endian and unsigned; prices are Price(4) (integer, 4
implied decimals; kept as integers here, so exact); timestamps are 6-byte nanoseconds since
midnight (US Eastern). Layouts follow the Nasdaq TotalView-ITCH 5.0 specification; a message of
a parsed type with the wrong length raises, never guesses.

``scan`` reads the file once, learns each symbol's stock locate from the Stock Directory, and
passes only the chosen symbols' messages to an ``OrderBook``, which tracks every order (side,
price, remaining shares) and the displayed size per price level, and checks as it goes:

* every execute, cancel, delete and replace refers to an order on the book;
* no order goes below zero shares;
* the displayed book never crosses (best bid >= best ask) during market hours.
"""

from __future__ import annotations

import gzip
import heapq
import struct
from array import array
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, Literal

from quant_micro.book_stats import BookStats
from quant_micro.errors import DataInputError, InvalidParameterError

if TYPE_CHECKING:
    from quant_micro import _cpp

PRICE_SCALE = 10_000  # Price(4)
ADD, EXEC, CANCEL = 1, 2, 3  # kinds of order event in Tape.orders
ORDER_COLS = ("seq", "ts", "kind", "ref", "side", "price", "shares")
CHUNK = 1 << 24

# message type -> total length in bytes (TotalView-ITCH 5.0)
LENGTHS = {b"S": 12, b"R": 39, b"A": 36, b"F": 40, b"E": 31, b"C": 36, b"X": 23, b"D": 19,
           b"U": 35, b"P": 44, b"Q": 40, b"B": 19}  # fmt: skip

_HEADER = struct.Struct(">cHH6s")  # type, stock locate, tracking number, timestamp
_ADD = struct.Struct(">QcI8sI")  # ref, side, shares, stock, price (from offset 11)
_EXEC = struct.Struct(">QIQ")  # ref, shares, match
_EXEC_PRICE = struct.Struct(">QIQcI")  # ref, shares, match, printable, price
_CANCEL = struct.Struct(">QI")  # ref, cancelled shares
_DELETE = struct.Struct(">Q")
_REPLACE = struct.Struct(">QQII")  # old ref, new ref, shares, price
_TRADE = struct.Struct(">QcI8sIQ")  # ref (0), side, shares, stock, price, match
_CROSS = struct.Struct(">Q8sIQc")  # shares, stock, price, match, cross type


def timestamp(raw: bytes) -> int:
    return int.from_bytes(raw, "big")


def messages(stream: BinaryIO) -> Iterator[bytes]:
    """Every message (without its length prefix), in order, read in large chunks."""
    buf = b""
    while True:
        chunk = stream.read(CHUNK)
        if not chunk:
            break
        buf = buf + chunk if buf else chunk
        pos, n = 0, len(buf)
        while pos + 2 <= n:
            length = (buf[pos] << 8) | buf[pos + 1]
            if pos + 2 + length > n:
                break
            yield buf[pos + 2 : pos + 2 + length]
            pos += 2 + length
        buf = buf[pos:]
    if buf:
        raise DataInputError(f"file ends inside a message ({len(buf)} bytes left)")


def _check_length(msg: bytes) -> None:
    want = LENGTHS.get(msg[:1])
    if want is not None and len(msg) != want:
        raise DataInputError(f"message {msg[:1]!r} has {len(msg)} bytes, spec says {want}")


@dataclass
class Order:
    side: str  # "B" or "S"
    price: int  # Price(4)
    shares: int


@dataclass
class Tape:
    """What H2 needs from a day, in message order. Every row carries the symbol's message
    sequence number, so "the quote before a trade" is decided by order, not by timestamps
    (many messages share a nanosecond).

    quotes: (seq, ts, bid, bid size, ask, ask size) each time the top of the book changes
        (prices Price(4); 0 when a side is empty).
    trades: (seq, ts, price, shares, sign, hidden). ``sign`` is the true aggressor: an
        execution of a resting buy order is seller-initiated (-1), of a resting sell order
        buyer-initiated (+1). Hidden-order trades (``P``) carry no usable side (the field is
        always "B" since 2014): sign 0, hidden 1. Crosses and non-printable executions are
        left out.
    orders: every change to a displayed order, for exact queue positions (H4), as columns
        ``ORDER_COLS``: seq, ts, kind (``ADD``, ``EXEC`` for any execution, printable or not,
        ``CANCEL`` for a cancel, delete or the old side of a replace), ref, side (+1 buy,
        -1 sell), price and shares (added, executed or removed). A replace is a cancel of the
        old order and an add of the new one, so the new order goes to the back of the queue.
    """

    quotes: list[tuple[int, int, int, int, int, int]] = field(default_factory=list)
    trades: list[tuple[int, int, int, int, int, int]] = field(default_factory=list)
    orders: dict[str, array[int]] = field(
        default_factory=lambda: {c: array("q") for c in ORDER_COLS}
    )
    seq: int = 0
    _top: tuple[int, int, int, int] = (0, 0, 0, 0)

    def order_event(self, ts: int, kind: int, ref: int, side: str, price: int,
                    shares: int) -> None:  # fmt: skip
        for c, v in zip(ORDER_COLS, (self.seq, ts, kind, ref, 1 if side == "B" else -1, price,
                                     shares), strict=True):  # fmt: skip
            self.orders[c].append(v)


@dataclass(eq=False)  # compared by identity, never field by field
class OrderBook:
    """One symbol's order-by-order book with displayed size per level, checked as it goes."""

    symbol: str
    orders: dict[int, Order] = field(default_factory=dict)
    levels: dict[str, dict[int, int]] = field(default_factory=lambda: {"B": {}, "S": {}})
    in_market_hours: bool = False
    counts: Counter[str] = field(default_factory=Counter)
    problems: Counter[str] = field(default_factory=Counter)
    crossed_events: int = 0
    executed_shares: int = 0  # displayed executions (E, printable C)
    hidden_shares: int = 0  # non-displayed trades (P)
    crosses: list[tuple[str, int, int]] = field(default_factory=list)  # (type, price, shares)
    tape: Tape | None = None
    stats: BookStats | None = None  # whole-market statistics (H6), off unless asked for
    _now: int = 0  # timestamp of the message being applied
    _heaps: dict[str, list[int]] = field(default_factory=lambda: {"B": [], "S": []})

    # ---------------------------------------------------------------- levels

    def _add_level(self, side: str, price: int, shares: int) -> None:
        lv = self.levels[side]
        if price not in lv:
            heapq.heappush(self._heaps[side], -price if side == "B" else price)
        lv[price] = lv.get(price, 0) + shares

    def _remove_level(self, side: str, price: int, shares: int) -> None:
        lv = self.levels[side]
        left = lv.get(price, 0) - shares
        if left < 0:
            self.problems["level below zero"] += 1
        if left <= 0:
            lv.pop(price, None)
        else:
            lv[price] = left

    def best(self, side: str) -> int | None:
        """Best displayed price (heap with lazy deletion of empty levels)."""
        heap, lv = self._heaps[side], self.levels[side]
        while heap:
            price = -heap[0] if side == "B" else heap[0]
            if price in lv:
                return price
            heapq.heappop(heap)
        return None

    def _check_cross(self) -> None:
        if not self.in_market_hours:
            return
        bid, ask = self.best("B"), self.best("S")
        if bid is not None and ask is not None and bid >= ask:
            self.crossed_events += 1

    # ---------------------------------------------------------------- orders

    def _reduce(self, ref: int, shares: int, kind: str) -> Order | None:
        order = self.orders.get(ref)
        if order is None:
            self.problems[f"{kind} of an unknown order"] += 1
            return None
        if shares > order.shares:
            self.problems[f"{kind} of more shares than the order has"] += 1
            shares = order.shares
        if self.tape is not None and shares > 0:
            self.tape.order_event(self._now, EXEC if kind == "execution" else CANCEL, ref,
                                  order.side, order.price, shares)  # fmt: skip
        order.shares -= shares
        self._remove_level(order.side, order.price, shares)
        if order.shares == 0:
            del self.orders[ref]
        return order

    def add(self, ref: int, side: str, shares: int, price: int) -> None:
        if ref in self.orders:
            self.problems["add of an order already on the book"] += 1
            return
        self.orders[ref] = Order(side, price, shares)
        if self.tape is not None:
            self.tape.order_event(self._now, ADD, ref, side, price, shares)
        self._add_level(side, price, shares)
        self._check_cross()

    def _record_trade(self, ts: int, ref: int, shares: int, price: int | None) -> None:
        """Before an execution changes the book: price (the order's own unless given) and the
        true sign from the resting order's side."""
        if self.tape is None and self.stats is None:
            return
        order = self.orders.get(ref)
        if order is None:
            return
        sign = -1 if order.side == "B" else 1
        at = order.price if price is None else price
        if self.tape is not None:
            self.tape.trades.append((self.tape.seq, ts, at, shares, sign, 0))
        if self.stats is not None:
            self.stats.on_execution(ts, at, shares, sign, self.in_market_hours)

    def top(self) -> tuple[int, int, int, int]:
        """(bid, bid size, ask, ask size); 0 for an empty side."""
        bid, ask = self.best("B"), self.best("S")
        return (bid or 0, self.levels["B"].get(bid, 0) if bid else 0,
                ask or 0, self.levels["S"].get(ask, 0) if ask else 0)  # fmt: skip

    def _record_top(self, ts: int) -> None:
        if self.tape is None:
            return
        top = self.top()
        if top != self.tape._top:
            self.tape._top = top
            self.tape.quotes.append((self.tape.seq, ts, *top))

    def on_message(self, msg: bytes) -> None:
        kind = msg[:1].decode()
        self.counts[kind] += 1
        body = msg[11:]
        ts = int.from_bytes(msg[5:11], "big")
        self._now = ts
        if self.tape is not None:
            self.tape.seq += 1
        self._apply(kind, body, ts)
        self._record_top(ts)
        if self.stats is not None:
            self.stats.on_top(ts, self.top(), self.in_market_hours)

    def _apply(self, kind: str, body: bytes, ts: int) -> None:
        if kind in "AF":
            ref, side, shares, _, price = _ADD.unpack_from(body)
            self.add(ref, side.decode(), shares, price)
        elif kind == "E":
            ref, shares, _ = _EXEC.unpack_from(body)
            self._record_trade(ts, ref, shares, None)
            if self._reduce(ref, shares, "execution") is not None:
                self.executed_shares += shares
        elif kind == "C":
            ref, shares, _, printable, exec_price = _EXEC_PRICE.unpack_from(body)
            if printable == b"Y":
                self._record_trade(ts, ref, shares, exec_price)
            if self._reduce(ref, shares, "execution") is not None and printable == b"Y":
                self.executed_shares += shares
        elif kind == "X":
            ref, shares = _CANCEL.unpack_from(body)
            self._reduce(ref, shares, "cancel")
        elif kind == "D":
            (ref,) = _DELETE.unpack_from(body)
            order = self.orders.get(ref)
            self._reduce(ref, order.shares if order else 0, "delete")
        elif kind == "U":
            old, new, shares, price = _REPLACE.unpack_from(body)
            order = self.orders.get(old)
            if self._reduce(old, order.shares if order else 0, "replace") is not None:
                assert order is not None
                self.add(new, order.side, shares, price)
        elif kind == "P":
            _, _, shares, _, trade_price, _ = _TRADE.unpack_from(body)
            self.hidden_shares += shares
            if self.tape is not None:
                self.tape.trades.append((self.tape.seq, ts, trade_price, shares, 0, 1))
            if self.stats is not None:
                self.stats.on_print(trade_price, shares, self.in_market_hours, hidden=True)
        elif kind == "Q":
            shares, _, price, _, cross_type = _CROSS.unpack_from(body)
            self.crosses.append((cross_type.decode(), price, shares))


@dataclass
class ScanResult:
    books: dict[str, OrderBook]
    messages: int  # all messages in the file
    by_type: Counter[str]
    system_events: list[tuple[int, str]]  # (timestamp ns, event code)
    # per book, from the Stock Directory: (issue classification, ETP flag), spaces if unlisted
    directory: dict[str, tuple[str, str]] = field(default_factory=dict)


Backend = Literal["python", "cpp", "cpp-reference"]
BACKENDS: tuple[Backend, ...] = ("python", "cpp", "cpp-reference")


def scan(path: Path | str, symbols: tuple[str, ...], tape: bool = False,
         backend: Backend = "python", workers: int = 0,
         stats: bool = False) -> ScanResult:  # fmt: skip
    """Read a whole ITCH file and build an order book for each of ``symbols``, or with no
    symbols for every symbol in the Stock Directory (named without padding, in directory
    order); with ``tape``, each book also records its quotes and trades (``Tape``).

    ``backend`` picks the book: ``"python"`` (this module), or the C++ port in
    ``quant_micro._cpp`` (H5, ADR-0021) with its fast storage (``"cpp"``) or its plain
    reference storage (``"cpp-reference"``). All three give the same result, checked message
    by message in tests/test_cpp_book.py and on a full day by scripts/cpp_check.py.

    ``workers`` (C++ only): with 0 the books run on one thread; with n >= 1 one thread reads
    and n threads run the books, each book on one of them, with the same result (H5.4,
    ADR-0022).

    ``stats``: every book also collects the H6 statistics (``book_stats.BookStats``), finished
    at the end of the file.
    """
    if workers < 0 or (workers and backend == "python"):
        raise InvalidParameterError(
            f"workers must be 0 for the Python book and 0 or more for C++, got {workers}"
        )
    if backend == "python":
        return _scan_python(path, symbols, tape, stats)
    if backend in ("cpp", "cpp-reference"):
        return _scan_cpp(path, symbols, tape, fast=backend == "cpp", workers=workers, stats=stats)
    raise InvalidParameterError(f"backend must be one of {BACKENDS}, got {backend!r}")


def _scan_cpp(path: Path | str, symbols: tuple[str, ...], tape: bool, fast: bool,
              workers: int, stats: bool) -> ScanResult:  # fmt: skip
    from quant_micro import _cpp

    if not Path(path).is_file():
        raise FileNotFoundError(path)
    run = _cpp.scan_fast if fast else _cpp.scan_reference
    raw = run(str(path), list(symbols), tape, workers, stats)
    books = {s: from_cpp(b) for s, b in raw["books"].items()}
    return ScanResult(books, raw["messages"], Counter(raw["by_type"]), raw["system_events"],
                      raw["directory"])  # fmt: skip


def from_cpp(cpp: _cpp.CppBook) -> OrderBook:
    """The C++ book's state as an ``OrderBook``, so callers never see which book ran."""
    book = OrderBook(cpp.symbol, in_market_hours=cpp.in_market_hours)
    book.orders = {ref: Order(*o) for ref, o in cpp.orders.items()}
    for side in ("B", "S"):
        book.levels[side] = cpp.levels(side)
        book._heaps[side] = [-p if side == "B" else p for p in book.levels[side]]
        heapq.heapify(book._heaps[side])
    book.counts = Counter(cpp.counts)
    book.problems = Counter(cpp.problems)
    book.crossed_events = cpp.crossed_events
    book.executed_shares = cpp.executed_shares
    book.hidden_shares = cpp.hidden_shares
    book.crosses = cpp.crosses
    if cpp.has_stats:
        book.stats = BookStats.from_state(cpp.stats_state())
    if cpp.has_tape:
        t = Tape(seq=cpp.tape_seq)
        t.quotes = [tuple(r) for r in cpp.tape_quotes().tolist()]
        t.trades = [tuple(r) for r in cpp.tape_trades().tolist()]
        cols = cpp.tape_orders()
        t.orders = {c: array("q", cols[:, i].tolist()) for i, c in enumerate(ORDER_COLS)}
        if t.quotes:
            t._top = t.quotes[-1][2:]
        book.tape = t
    return book


def _scan_python(path: Path | str, symbols: tuple[str, ...], tape: bool,
                 stats: bool) -> ScanResult:  # fmt: skip
    want = {s.ljust(8).encode(): s for s in symbols}
    locate: dict[int, OrderBook] = {}

    def new_book(name: str, market_open: bool) -> OrderBook:
        return OrderBook(name, in_market_hours=market_open, tape=Tape() if tape else None,
                         stats=BookStats() if stats else None)  # fmt: skip

    books = {s: new_book(s, False) for s in symbols}
    directory = {s: (" ", " ") for s in symbols}
    by_type: Counter[str] = Counter()
    events: list[tuple[int, str]] = []
    found: set[str] = set()
    market_open = False
    n = 0
    with gzip.open(path, "rb") as f:
        for msg in messages(f):  # type: ignore[arg-type]
            n += 1
            kind = msg[:1]
            by_type[kind.decode()] += 1
            if kind == b"S":
                _check_length(msg)
                _, _, _, ts = _HEADER.unpack_from(msg)
                code = msg[11:12].decode()
                events.append((timestamp(ts), code))
                if code in ("Q", "M"):  # start and end of market hours
                    market_open = code == "Q"
                    for b in books.values():
                        b.in_market_hours = market_open
            elif kind == b"R":
                _check_length(msg)
                stock = msg[11:19]
                if not symbols:  # the whole market
                    name = stock.decode().rstrip(" ")
                    if name not in books:
                        books[name] = new_book(name, market_open)
                    locate[int.from_bytes(msg[1:3], "big")] = books[name]
                    directory[name] = (msg[26:27].decode(), msg[33:34].decode())
                elif stock in want:
                    locate[int.from_bytes(msg[1:3], "big")] = books[want[stock]]
                    found.add(want[stock])
                    directory[want[stock]] = (msg[26:27].decode(), msg[33:34].decode())
            else:
                target = locate.get(int.from_bytes(msg[1:3], "big"))
                if target is not None:
                    _check_length(msg)
                    target.on_message(msg)
    missing = [s for s in symbols if s not in found]
    if missing:
        raise DataInputError(f"symbols not in the Stock Directory: {missing}")
    for b in books.values():
        if b.stats is not None:
            b.stats.finish()
    return ScanResult(books, n, by_type, events, directory)
