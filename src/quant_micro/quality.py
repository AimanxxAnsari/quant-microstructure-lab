"""Data quality of a recording: coverage, re-verification, missing trades and delay.

Reads the raw rows back (file by file, so memory stays flat over days) and checks them again
offline instead of trusting the recorder's verdicts:

* coverage: first and last message, message counts by venue and channel, per-minute counts,
  and every silence longer than ``silence_seconds``;
* Kraken: every book message replayed through ``KrakenBook``, checksum verified again;
  connections are split at each snapshot (Kraken sends one on every subscribe);
* Binance: every depth event replayed through ``BinanceBook`` from the recorded snapshots,
  sessions split at the recorder's connect events; gaps counted;
* trades: trade ids are consecutive per symbol on both venues, so a skipped id is a missed
  trade (ids skipped across a disconnect or restart are reported separately);
* delay: local receive time minus the exchange's timestamp, signed, in 1 ms bins, corrected by
  the recorder's logged clock offsets (the local clock can be tens of ms off; a Mac was 93 ms
  behind in testing). Delays before the first clock entry are counted as uncorrected.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from quant_micro import binance, kraken
from quant_micro.errors import ChecksumMismatchError, SequenceGapError

DELAY_EDGES_MS = np.arange(-1000.0, 10001.0, 1.0)  # signed, 1 ms resolution


def raw_files(root: Path, venue: str) -> list[Path]:
    """A venue's files in time order (folders are date/hour, names start with HHMMSS)."""
    return sorted((root / venue).rglob("*.parquet"),
                  key=lambda p: (p.parent.parent.name, p.parent.name, p.name))  # fmt: skip


def rows(root: Path, venue: str, until_ns: int | None = None) -> Iterator[tuple[int, str, str]]:
    """(recv_ns, channel, payload) for a venue, in the order the rows were written, which is
    the order they arrived. Never sorted by recv_ns: that is wall-clock time, which can step
    backwards when the clock syncs, and sorting would reorder book updates (issue #5).
    ``until_ns``: only rows received before it, so a study covers a fixed window."""
    for path in raw_files(root, venue):
        t = pq.read_table(path, columns=["recv_ns", "channel", "payload"])
        if until_ns is not None:
            if t.num_rows and t["recv_ns"][0].as_py() >= until_ns:
                return  # files are in time order
            t = t.filter(pc.less(t["recv_ns"], until_ns))
        yield from zip(t["recv_ns"].to_pylist(), t["channel"].to_pylist(),
                       t["payload"].to_pylist(), strict=True)  # fmt: skip


def events(root: Path, until_ns: int | None = None) -> list[dict[str, Any]]:
    out = []
    for path in sorted(root.glob("events-*.jsonl")):
        out += [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return sorted((e for e in out if until_ns is None or e["ns"] < until_ns),
                  key=lambda e: e["ns"])  # fmt: skip


@dataclass
class Coverage:
    silence_seconds: float = 5.0
    first_ns: int | None = None
    last_ns: int | None = None
    by_channel: Counter[str] = field(default_factory=Counter)
    clock_steps_back: int = 0  # rows whose wall-clock receive time is earlier than the last
    max_step_back_ms: float = 0.0
    per_minute: Counter[int] = field(default_factory=Counter)  # minute index -> messages
    silences: list[tuple[int, int]] = field(default_factory=list)  # (start ns, end ns)

    def add(self, ns: int, channel: str) -> None:
        if self.last_ns is not None and ns - self.last_ns > self.silence_seconds * 1e9:
            self.silences.append((self.last_ns, ns))
        if self.last_ns is not None and ns < self.last_ns:
            self.clock_steps_back += 1
            self.max_step_back_ms = max(self.max_step_back_ms, (self.last_ns - ns) / 1e6)
        self.first_ns = ns if self.first_ns is None else min(self.first_ns, ns)
        self.last_ns = ns if self.last_ns is None else max(self.last_ns, ns)
        self.by_channel["snapshot" if channel.startswith("snapshot") else channel] += 1
        self.per_minute[ns // 60_000_000_000] += 1


@dataclass
class Clock:
    """Logged local clock offsets (ms, positive: the local clock is behind) by time; each delay
    is corrected with the latest offset at or before its receive time."""

    times: list[int] = field(default_factory=list)
    offsets: list[float] = field(default_factory=list)

    @classmethod
    def from_events(cls, evs: list[dict[str, Any]], max_abs_ms: float = 1000.0) -> Clock:
        """Logged readings, ignoring any larger than ``max_abs_ms``: no synced clock is a
        second off, and an early recorder logged 6000 ms when sntp failed (issue #3)."""
        pts = [(e["ns"], float(e["offset_ms"])) for e in evs if e.get("kind") == "clock"
               and abs(float(e["offset_ms"])) <= max_abs_ms]  # fmt: skip
        return cls([t for t, _ in pts], [o for _, o in pts])

    def at(self, ns: int) -> float | None:
        i = int(np.searchsorted(self.times, ns, side="right")) - 1
        return self.offsets[i] if i >= 0 else None


@dataclass
class Delays:
    """Signed delays (receive time minus exchange time, ms) in 1 ms bins from -1 s to +10 s,
    with counts below and above; corrected by the logged clock offset where one exists."""

    counts: np.ndarray = field(default_factory=lambda: np.zeros(len(DELAY_EDGES_MS) + 1,
                                                                  np.int64))  # fmt: skip
    corrected: int = 0
    uncorrected: int = 0

    def add(self, raw_ms: float, offset_ms: float | None) -> None:
        if offset_ms is None:
            self.uncorrected += 1
            value = raw_ms
        else:
            self.corrected += 1
            value = raw_ms + offset_ms
        self.counts[int(np.searchsorted(DELAY_EDGES_MS, value, side="right"))] += 1

    def quantile(self, q: float) -> float | None:
        """Lower edge of the bin holding the q-quantile (1 ms resolution)."""
        total = int(self.counts.sum())
        if total == 0:
            return None
        # the first bin whose cumulative count reaches q of the total (at least one sample,
        # so q = 0 gives the smallest occupied bin, not an empty one)
        rank = max(int(np.ceil(q * total)), 1)
        i = int(np.searchsorted(np.cumsum(self.counts), rank))
        # bin i holds values in [edge[i - 1], edge[i]); bin 0 is below the first edge
        return float(DELAY_EDGES_MS[max(min(i, len(DELAY_EDGES_MS)) - 1, 0)])

    @property
    def n(self) -> int:
        return int(self.counts.sum())


@dataclass
class TradeIds:
    """Consecutive trade ids per symbol; skips inside a session vs across a break."""

    last: dict[str, int] = field(default_factory=dict)
    trades: int = 0
    missing: int = 0
    missing_across_breaks: int = 0
    out_of_order: int = 0

    def add(self, symbol: str, trade_id: int, after_break: bool) -> None:
        self.trades += 1
        prev = self.last.get(symbol)
        if prev is not None:
            if trade_id <= prev:
                self.out_of_order += 1
                return
            skipped = trade_id - prev - 1
            if after_break:
                self.missing_across_breaks += skipped
            else:
                self.missing += skipped
        self.last[symbol] = trade_id


@dataclass
class KrakenReport:
    coverage: Coverage = field(default_factory=Coverage)
    delays: Delays = field(default_factory=Delays)
    trades: TradeIds = field(default_factory=TradeIds)
    verified: int = 0
    mismatched: int = 0
    unverified: int = 0  # updates between a mismatch and the next snapshot
    snapshots: int = 0


def kraken_quality(root: Path, clock: Clock | None = None, depth: int = 25,
                   connects: list[int] | None = None,
                   until_ns: int | None = None) -> KrakenReport:  # fmt: skip
    """``connects``: receive-time ns of each recorder connect to Kraken (event log); every
    symbol's next trade after one may skip ids across the break (issue #7)."""
    clock = clock or Clock()
    rep = KrakenReport()
    books: dict[str, kraken.KrakenBook] = {}
    broke: set[str] = set()  # symbols whose next trade follows a reconnect
    starts, next_start = sorted(connects or []), 0  # with connects, breaks come only from them
    for ns, channel, payload in rows(root, "kraken", until_ns):
        while next_start < len(starts) and ns >= starts[next_start]:
            broke |= set(rep.trades.last)
            next_start += 1
        rep.coverage.add(ns, channel)
        if channel == "book":
            msg = kraken.parse(payload)
            if msg is None:
                continue
            if msg.kind == "snapshot":
                rep.snapshots += 1
                if connects is None:  # no event log: a snapshot is the best sign of a reconnect
                    broke.add(msg.symbol)
            book = books.setdefault(msg.symbol, kraken.KrakenBook(msg.symbol, depth))
            if msg.kind == "update" and not book.synced:
                rep.unverified += 1  # the recorder resubscribed; wait for its snapshot
                continue
            try:
                book.on_message(msg)
                rep.verified += 1
            except ChecksumMismatchError:
                rep.mismatched += 1
            if msg.exchange_ns is not None:
                rep.delays.add((ns - msg.exchange_ns) / 1e6, clock.at(ns))
        elif channel == "trade":
            m = json.loads(payload)
            if m.get("type") != "update":
                continue
            for t in m.get("data", []):
                rep.trades.add(t["symbol"], int(t["trade_id"]), t["symbol"] in broke)
                broke.discard(t["symbol"])
    return rep


@dataclass
class BinanceReport:
    coverage: Coverage = field(default_factory=Coverage)
    delays: Delays = field(default_factory=Delays)
    trades: TradeIds = field(default_factory=TradeIds)
    applied: int = 0
    gaps: int = 0
    syncs: int = 0
    sessions: int = 0


def binance_quality(root: Path, connects: list[int], clock: Clock | None = None,
                    until_ns: int | None = None) -> BinanceReport:  # fmt: skip
    """``connects``: receive-time ns of each recorder connect to Binance (from the event log);
    the replay starts a fresh book at each one, as the recorder did."""
    clock = clock or Clock()
    rep = BinanceReport()
    starts = sorted(connects)
    books: dict[str, binance.BinanceBook] = {}
    broke: set[str] = set()
    next_start = 0
    for ns, channel, payload in rows(root, "binance", until_ns):
        while next_start < len(starts) and ns >= starts[next_start]:
            # new session: fresh books; each symbol's next trade id may jump over the break
            books, broke = {}, set(rep.trades.last)
            rep.sessions += 1
            next_start += 1
        rep.coverage.add(ns, channel)
        if channel.startswith("snapshot:"):
            sym = channel.split(":", 1)[1]
            bb = books.setdefault(sym, binance.BinanceBook(sym))
            if not bb.synced:
                try:
                    rep.syncs += int(bb.on_snapshot(binance.parse_snapshot(payload)))
                except SequenceGapError:
                    rep.gaps += 1
                    bb.reset()
            continue
        data = json.loads(payload).get("data", {})
        if channel == "depth":
            ev = binance.parse_event(json.dumps(data))
            if ev is None:
                continue
            bb = books.setdefault(ev.symbol, binance.BinanceBook(ev.symbol))
            try:
                was = bb.synced
                bb.on_event(ev)
                rep.applied += int(was)
            except SequenceGapError:
                rep.gaps += 1
                bb.reset()
            rep.delays.add((ns - ev.exchange_ns) / 1e6, clock.at(ns))
        elif channel == "trade":
            sym = data["s"]
            rep.trades.add(sym, int(data["t"]), sym in broke)
            broke.discard(sym)
    return rep


def connects(evs: list[dict[str, Any]], venue: str) -> list[int]:
    """Receive-time ns of each connect to ``venue`` logged by the recorder."""
    return [e["ns"] for e in evs if e["venue"] == venue and e["kind"] == "connect"]


def per_minute_series(cov: Coverage) -> tuple[np.ndarray, np.ndarray]:
    """Minutes (as ns) from the first to the last, with zero-filled message counts."""
    if not cov.per_minute:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)
    lo, hi = min(cov.per_minute), max(cov.per_minute)
    minutes = np.arange(lo, hi + 1)
    counts = np.array([cov.per_minute.get(int(m), 0) for m in minutes])
    return minutes * 60_000_000_000, counts


def event_summary(evs: list[dict[str, Any]]) -> dict[str, Any]:
    kinds: Counter[str] = Counter(f"{e['venue']} {e['kind']}" for e in evs)
    checks = [e for e in evs if e["kind"] == "check"]
    disconnects = [{"utc": e["utc"], "venue": e["venue"],
                    "silent_seconds": e.get("seconds_since_last_message"),
                    "error": e.get("error", "")[:80]}
                   for e in evs if e["kind"] == "disconnect"]  # fmt: skip
    return {
        "kinds": dict(kinds),
        "checks": len(checks),
        "levels_compared": sum(e.get("compared", 0) for e in checks),
        "levels_mismatched": sum(e.get("mismatched", 0) for e in checks),
        "disconnects": disconnects,
        "runs": sum(e["kind"] == "start" for e in evs) or None,
    }


def silences_by_cause(
    cov: Coverage, evs: list[dict[str, Any]], venue: str,
    other: list[tuple[int, int]] | None = None,
) -> list[dict[str, Any]]:  # fmt: skip
    """Each silence, labelled by what the event log says happened inside it. ``other``: the
    other venue's silences; when both venues went quiet for most of the same stretch, the
    cause is local (network or machine), whatever each socket logged."""
    out = []
    for a, b in cov.silences:
        inside = [e["kind"] for e in evs if a <= e["ns"] <= b and e["venue"] in (venue, "recorder")]
        shared = sum(max(0, min(b, d) - max(a, c)) for c, d in other or [])
        cause = ("restart" if "start" in inside or (not inside and _restart_like(evs, a, b))
                 else "both venues" if shared > 0.5 * (b - a)
                 else "disconnect" if "disconnect" in inside else "unexplained")  # fmt: skip
        out.append({"start_ns": a, "seconds": (b - a) / 1e9, "cause": cause})
    return out


def _restart_like(evs: list[dict[str, Any]], a: int, b: int) -> bool:
    """Before start/stop events existed, a restart shows only as a new connect after the
    silence with no disconnect logged."""
    return any(a <= e["ns"] <= b + 5_000_000_000 and e["kind"] == "connect" for e in evs)
