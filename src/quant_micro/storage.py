"""Raw feed storage: every message as received, in compressed Parquet, plus an event log.

Rows are ``(recv_ns, venue, channel, payload)``: local receive time (UTC ns), the venue, a
channel tag (``book``, ``trade``, ``depth``, ``snapshot``) and the message text exactly as
received. Books and statistics are rebuilt later by replaying them, so every check can be run
again. ``ParquetSink`` writes a file every ``flush_seconds`` (zstd) under
``root/<venue>/<YYYY-MM-DD>/<HH>/<HHMMSS>-<n>.parquet``, so a crash loses at most one interval.

``EventLog`` appends one JSON line per event (connects, disconnects, gaps, checksum
mismatches, resyncs, snapshot checks) to ``root/events-<YYYY-MM-DD>.jsonl``.
"""

from __future__ import annotations

import datetime as dt
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from quant_micro.errors import InvalidParameterError

SCHEMA = pa.schema([("recv_ns", pa.int64()), ("venue", pa.string()), ("channel", pa.string()),
                    ("payload", pa.string())])  # fmt: skip


def now_ns() -> int:
    return time.time_ns()


def _utc(ns: int) -> dt.datetime:
    return dt.datetime.fromtimestamp(ns / 1e9, tz=dt.UTC)


@dataclass
class ParquetSink:
    root: Path
    flush_seconds: float = 600.0
    rows: dict[str, list[tuple[int, str, str]]] = field(default_factory=dict)
    written: list[Path] = field(default_factory=list)
    _last_flush: float = field(default_factory=time.monotonic)
    _seq: int = 0

    def __post_init__(self) -> None:
        if self.flush_seconds <= 0:
            raise InvalidParameterError("flush_seconds must be positive")

    def add(self, venue: str, channel: str, payload: str, recv_ns: int | None = None) -> None:
        self.rows.setdefault(venue, []).append((recv_ns or now_ns(), channel, payload))
        if time.monotonic() - self._last_flush >= self.flush_seconds:
            self.flush()

    def flush(self) -> None:
        """Write one file per venue holding the buffered rows (nothing if empty)."""
        self._last_flush = time.monotonic()
        for venue, rows in self.rows.items():
            if not rows:
                continue
            first = _utc(rows[0][0])
            folder = self.root / venue / f"{first:%Y-%m-%d}" / f"{first:%H}"
            folder.mkdir(parents=True, exist_ok=True)
            self._seq += 1
            path = folder / f"{first:%H%M%S}-{self._seq}.parquet"
            table = pa.table({"recv_ns": [r[0] for r in rows], "venue": [venue] * len(rows),
                              "channel": [r[1] for r in rows], "payload": [r[2] for r in rows]},
                             schema=SCHEMA)  # fmt: skip
            pq.write_table(table, path, compression="zstd")
            self.written.append(path)
            rows.clear()


@dataclass
class EventLog:
    root: Path
    events: list[dict[str, Any]] = field(default_factory=list)  # also kept in memory

    def log(self, venue: str, kind: str, symbol: str = "", **detail: Any) -> None:
        ns = now_ns()
        event = {"ns": ns, "utc": _utc(ns).isoformat(), "venue": venue, "symbol": symbol,
                 "kind": kind, **detail}  # fmt: skip
        self.events.append(event)
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / f"events-{_utc(ns):%Y-%m-%d}.jsonl").open("a") as f:
            f.write(json.dumps(event, default=str) + "\n")

    def count(self, kind: str) -> int:
        return sum(e["kind"] == kind for e in self.events)


def read_raw(paths: list[Path]) -> pa.Table:
    """All rows of the given files, ordered by receive time."""
    if not paths:
        empty: pa.Table = SCHEMA.empty_table()
        return empty
    table: pa.Table = pa.concat_tables([pq.read_table(p) for p in paths]).sort_by("recv_ns")
    return table
