"""Quotes and trades for one symbol, cached as Parquet: the tape every H2 study runs on.

``TapeData`` is shared by both sources. A tape is split into sessions, stretches over which
the book is continuous; each session has a span, the part of it the studies analyse, and no
study computes a return, an OFI sum or a lag across two sessions.

* Nasdaq ITCH (this module): one session, whose span is market hours (ns since midnight).
  ``extract`` reads the ITCH file once (about 2.5 minutes for a day) and writes, per symbol,
  ``<out>/<SYMBOL>_quotes.parquet``, ``_trades.parquet`` and ``_orders.parquet`` (every
  change to a displayed order, for exact queue positions) plus ``hours.json``; ``load`` and
  ``load_orders`` read them back. Prices stay in Price(4) integers (tick 100).
* Kraken (``kraken_tape``): one session per connection, ns since the epoch, prices in ticks.

Everything lives under the git-ignored ``data/``.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from quant_micro.errors import DataInputError
from quant_micro.itch import ORDER_COLS, Tape, scan

QUOTE_COLS = ("seq", "ts", "bid", "bid_size", "ask", "ask_size")
TRADE_COLS = ("seq", "ts", "price", "shares", "sign", "hidden")


@dataclass(frozen=True)
class TapeData:
    """``quotes`` and ``trades`` are columns (``QUOTE_COLS``, ``TRADE_COLS`` and ``session``)
    in arrival order. ``open_ns`` and ``close_ns`` bound the window (ITCH: market hours).
    ``tick``: price units per tick; ``price_scale``: currency per price unit. ``spans``: one
    [start, end) row per session; without it, one session spanning [open_ns, close_ns). A
    missing ``session`` column means every row is in session 0 (added to a copy of the
    columns; the caller's dicts are never changed). ``known_until``: per session,
    the time after which its book is unknown (Kraken: the last message before a break); None:
    never (ITCH, whose book runs on past market hours)."""

    symbol: str
    quotes: dict[str, np.ndarray]
    trades: dict[str, np.ndarray]
    open_ns: int
    close_ns: int
    tick: int = 100
    price_scale: float = 1e-4
    spans: np.ndarray | None = None
    known_until: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.tick <= 0 or self.price_scale <= 0:
            raise DataInputError("tick and price scale must be positive")
        if self.spans is None:
            object.__setattr__(self, "spans", np.array([[self.open_ns, self.close_ns]]))
        for name in ("quotes", "trades"):
            cols: dict[str, np.ndarray] = getattr(self, name)
            if "session" not in cols:
                cols = {**cols, "session": np.zeros(cols["ts"].size, dtype=np.int64)}
                object.__setattr__(self, name, cols)
            s = cols["session"]
            if s.size and (s.min() < 0 or s.max() >= len(self.span_array)):
                raise DataInputError("a row belongs to a session with no span")
            if np.any(np.diff(cols["ts"]) < 0):
                raise DataInputError(f"{self.symbol}: times must not decrease")

    @property
    def span_array(self) -> np.ndarray:
        assert self.spans is not None  # set in __post_init__
        return self.spans

    @property
    def tick_size(self) -> float:
        """One tick in currency."""
        return self.tick * self.price_scale

    def in_span(self, ts: np.ndarray, session: np.ndarray) -> np.ndarray:
        """True where a time lies inside its own session's span, [start, end)."""
        sp = self.span_array
        out: np.ndarray = (ts >= sp[session, 0]) & (ts < sp[session, 1])
        return out

    def known(self, ts: np.ndarray, session: np.ndarray) -> np.ndarray:
        """True where a time lies before its session's book becomes unknown."""
        if self.known_until is None:
            return np.ones(np.shape(ts), bool)
        out: np.ndarray = np.asarray(ts) <= self.known_until[session]
        return out

    def analysed_ns(self) -> int:
        """Total length of the spans."""
        sp = self.span_array
        return int(np.sum(np.maximum(sp[:, 1] - sp[:, 0], 0)))


def _write(rows: Sequence[tuple[int, ...]], cols: tuple[str, ...], path: Path) -> None:
    arr = np.array(rows, dtype=np.int64).reshape(-1, len(cols))
    pq.write_table(pa.table({c: arr[:, i] for i, c in enumerate(cols)}), path,
                   compression="zstd")  # fmt: skip


def extract(itch_path: Path, symbols: tuple[str, ...], out: Path) -> None:
    """Write each symbol's quotes and trades (skips the scan if all files exist)."""
    files = [out / f"{s}_{k}.parquet" for s in symbols for k in ("quotes", "trades", "orders")]
    if all(f.exists() for f in files) and (out / "hours.json").exists():
        return
    res = scan(itch_path, symbols, tape=True)
    codes = dict((c, ns) for ns, c in res.system_events)
    if "Q" not in codes or "M" not in codes:
        raise DataInputError("the file has no start or end of market hours")
    out.mkdir(parents=True, exist_ok=True)
    for s, book in res.books.items():
        tape: Tape | None = book.tape
        assert tape is not None
        _write(tape.quotes, QUOTE_COLS, out / f"{s}_quotes.parquet")
        _write(tape.trades, TRADE_COLS, out / f"{s}_trades.parquet")
        pq.write_table(pa.table({c: np.frombuffer(tape.orders[c], dtype=np.int64)
                                 for c in ORDER_COLS}),
                       out / f"{s}_orders.parquet", compression="zstd")  # fmt: skip
    (out / "hours.json").write_text(json.dumps({"open_ns": codes["Q"], "close_ns": codes["M"]}))


def load(out: Path, symbol: str) -> TapeData:
    hours = json.loads((out / "hours.json").read_text())
    q = pq.read_table(out / f"{symbol}_quotes.parquet")
    t = pq.read_table(out / f"{symbol}_trades.parquet")
    return TapeData(symbol, {c: q[c].to_numpy() for c in QUOTE_COLS},
                    {c: t[c].to_numpy() for c in TRADE_COLS}, hours["open_ns"],
                    hours["close_ns"])  # fmt: skip


def load_orders(out: Path, symbol: str) -> dict[str, np.ndarray]:
    """A symbol's order events (``itch.ORDER_COLS``) as numpy arrays, in message order."""
    t = pq.read_table(out / f"{symbol}_orders.parquet")
    return {c: t[c].to_numpy() for c in ORDER_COLS}
