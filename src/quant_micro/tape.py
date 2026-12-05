"""Quotes and trades for one symbol-day, extracted once from ITCH and cached as Parquet.

``extract`` reads the ITCH file once (about 2.5 minutes for a day) and writes, per symbol,
``<out>/<SYMBOL>_quotes.parquet`` and ``<out>/<SYMBOL>_trades.parquet`` plus ``hours.json``
(start and end of market hours, ns since midnight). ``load`` reads them back as numpy arrays.
Prices stay in Price(4) integers. Everything lives under the git-ignored ``data/``.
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
from quant_micro.itch import Tape, scan

QUOTE_COLS = ("seq", "ts", "bid", "bid_size", "ask", "ask_size")
TRADE_COLS = ("seq", "ts", "price", "shares", "sign", "hidden")


@dataclass(frozen=True)
class TapeData:
    symbol: str
    quotes: dict[str, np.ndarray]
    trades: dict[str, np.ndarray]
    open_ns: int  # start of market hours, ns since midnight
    close_ns: int


def _write(rows: Sequence[tuple[int, ...]], cols: tuple[str, ...], path: Path) -> None:
    arr = np.array(rows, dtype=np.int64).reshape(-1, len(cols))
    pq.write_table(pa.table({c: arr[:, i] for i, c in enumerate(cols)}), path,
                   compression="zstd")  # fmt: skip


def extract(itch_path: Path, symbols: tuple[str, ...], out: Path) -> None:
    """Write each symbol's quotes and trades (skips the scan if all files exist)."""
    files = [out / f"{s}_{k}.parquet" for s in symbols for k in ("quotes", "trades")]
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
    (out / "hours.json").write_text(json.dumps({"open_ns": codes["Q"], "close_ns": codes["M"]}))


def load(out: Path, symbol: str) -> TapeData:
    hours = json.loads((out / "hours.json").read_text())
    q = pq.read_table(out / f"{symbol}_quotes.parquet")
    t = pq.read_table(out / f"{symbol}_trades.parquet")
    return TapeData(symbol, {c: q[c].to_numpy() for c in QUOTE_COLS},
                    {c: t[c].to_numpy() for c in TRADE_COLS}, hours["open_ns"],
                    hours["close_ns"])  # fmt: skip
