"""The live recorder: Kraken and Binance books and trades, verified while recorded.

    uv run python -m quant_micro.recorder [--hours H] [--root data/raw]   (or make record)

Every message is stored raw (``storage.ParquetSink``) so books can be replayed and checked
again. While recording:

* Kraken: ``book`` (depth 25) and ``trade`` for each symbol; the CRC32 checksum is verified on
  every book message. A mismatch is logged and the connection is reopened, which brings a
  fresh snapshot.
* Binance: ``@depth@100ms`` and ``@trade``; books synced from REST snapshots (recorded too) and
  checked against a fresh snapshot every ``check_seconds``. A gap is logged and the book
  resynced.

A dropped connection is logged with the time since the last message and reopened with
backoff; nothing is ever filled in. Every 10 minutes the local clock's offset from an NTP
server is logged, so delays against exchange timestamps can be corrected. The connection, the
snapshot fetch and the clock probe are injected, so tests run offline.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
import urllib.request
from collections.abc import Awaitable, Callable, Coroutine
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import websockets

from quant_micro import binance, kraken
from quant_micro.errors import ChecksumMismatchError, DataInputError, SequenceGapError
from quant_micro.storage import EventLog, ParquetSink, now_ns

KRAKEN_SYMBOLS = ("BTC/USD", "ETH/USD")
BINANCE_SYMBOLS = ("BTCUSDT", "ETHUSDT")
RECV_TIMEOUT = 60.0  # seconds without any message counts as a dead connection
DISCONNECTS = (OSError, TimeoutError, websockets.ConnectionClosed)


class Socket(Protocol):
    async def send(self, message: str) -> None: ...
    async def recv(self) -> str | bytes: ...


Connect = Callable[[str], AbstractAsyncContextManager[Socket]]
Fetch = Callable[[str], Coroutine[Any, Any, bytes]]
ClockProbe = Callable[[], Coroutine[Any, Any, float | None]]
SNTP = ("sntp", "-t", "2", "time.apple.com")


async def sntp_offset_ms() -> float | None:
    """The local clock's offset from an NTP server in ms (positive: the local clock is behind),
    via macOS's ``sntp``; None if it is unavailable or fails."""
    try:
        proc = await asyncio.create_subprocess_exec(
            *SNTP, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL
        )
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=10)
    except (OSError, TimeoutError):
        return None
    return parse_sntp(out.decode(errors="replace"))


_SNTP_OFFSET = re.compile(r"^([+-]\d+\.\d+) \+/- ")


def parse_sntp(text: str) -> float | None:
    """The offset in ms from sntp's result line (``+0.025517 +/- 0.005371 host addr``); None
    for anything else, such as an error message that happens to contain a number."""
    for line in text.splitlines():
        m = _SNTP_OFFSET.match(line.strip())
        if m:
            return float(m.group(1)) * 1000.0
    return None


def _default_connect(url: str) -> AbstractAsyncContextManager[Socket]:
    return websockets.connect(url, max_size=2**24, ping_interval=20)


def _fetch_sync(symbol: str) -> bytes:
    url = f"{binance.REST_URL}?symbol={symbol}&limit=1000"
    req = urllib.request.Request(url, headers={"User-Agent": "quant-microstructure-lab"})
    with urllib.request.urlopen(req, timeout=10) as r:  # noqa: S310 (fixed https URL)
        body: bytes = r.read()
        return body


async def _default_fetch(symbol: str) -> bytes:
    return await asyncio.to_thread(_fetch_sync, symbol)


def _text(raw: str | bytes) -> str:
    return raw if isinstance(raw, str) else raw.decode()


@dataclass
class Recorder:
    sink: ParquetSink
    log: EventLog
    connect: Connect = _default_connect
    fetch: Fetch = _default_fetch
    kraken_symbols: tuple[str, ...] = KRAKEN_SYMBOLS
    binance_symbols: tuple[str, ...] = BINANCE_SYMBOLS
    kraken_depth: int = 25
    check_seconds: float = 600.0
    clock_seconds: float = 600.0
    clock_probe: ClockProbe = sntp_offset_ms
    max_backoff: float = 60.0
    stop: asyncio.Event = field(default_factory=asyncio.Event)
    last_recv: dict[str, int] = field(default_factory=dict)

    async def run(self) -> None:
        # start and stop are logged so a deliberate restart is never mistaken for a dropout
        self.log.log("recorder", "start")
        try:
            await asyncio.gather(
                self._forever("kraken", self._kraken),
                self._forever("binance", self._binance),
                self._clock(),
            )
        finally:
            self.sink.flush()
            self.log.log("recorder", "stop")

    async def _clock(self) -> None:
        """Log the local clock's offset every ``clock_seconds``: receive times are local, so
        delays against exchange timestamps need it (a Mac was 93 ms behind in testing)."""
        while not self.stop.is_set():
            offset = await self.clock_probe()
            if offset is not None:
                self.log.log("recorder", "clock", offset_ms=offset)
            await self._sleep(self.clock_seconds)

    async def _forever(self, venue: str, session: Callable[[], Awaitable[None]]) -> None:
        """Run sessions until stopped, reconnecting with backoff and logging each drop."""
        failures = 0
        while not self.stop.is_set():
            try:
                await session()
                failures = 0
            except DISCONNECTS as e:
                failures += 1
                since = self.last_recv.get(venue)
                silent = None if since is None else (now_ns() - since) / 1e9
                self.log.log(venue, "disconnect", error=repr(e)[:200],
                             seconds_since_last_message=silent)  # fmt: skip
            if not self.stop.is_set():
                await self._sleep(min(self.max_backoff, 2.0 ** min(failures, 6)) if failures else 0)

    async def _sleep(self, seconds: float) -> None:
        try:
            await asyncio.wait_for(self.stop.wait(), timeout=seconds)
        except TimeoutError:
            pass

    async def _recv(self, ws: Socket, venue: str) -> str | None:
        """Next message, or None once stopped; raises TimeoutError on a silent connection."""
        stop = asyncio.create_task(self.stop.wait())
        recv = asyncio.create_task(ws.recv())
        done, _ = await asyncio.wait({stop, recv}, timeout=RECV_TIMEOUT,
                                     return_when=asyncio.FIRST_COMPLETED)  # fmt: skip
        stop.cancel()
        if recv not in done:
            recv.cancel()
            if self.stop.is_set():
                return None
            raise TimeoutError(f"{venue}: no message for {RECV_TIMEOUT:g} s")
        self.last_recv[venue] = now_ns()
        return _text(recv.result())

    # ---------------------------------------------------------------- Kraken

    async def _kraken(self) -> None:
        async with self.connect(kraken.URL) as ws:
            self.log.log("kraken", "connect")
            for channel, extra in (("book", {"depth": self.kraken_depth}), ("trade", {})):
                params = {"channel": channel, "symbol": list(self.kraken_symbols), **extra}
                await ws.send(json.dumps({"method": "subscribe", "params": params}))
            books = {s: kraken.KrakenBook(s, self.kraken_depth) for s in self.kraken_symbols}
            while (raw := await self._recv(ws, "kraken")) is not None:
                channel = json.loads(raw).get("channel", "control")
                if channel in ("heartbeat", "status"):
                    continue
                self.sink.add("kraken", channel, raw, self.last_recv["kraken"])
                msg = kraken.parse(raw) if channel == "book" else None
                if msg is None:
                    continue
                try:
                    books[msg.symbol].on_message(msg)
                except (ChecksumMismatchError, DataInputError) as e:
                    self.log.log("kraken", "checksum_mismatch", msg.symbol, error=str(e))
                    return  # reconnect: Kraken sends a fresh snapshot on subscribe

    # ---------------------------------------------------------------- Binance

    async def _binance(self) -> None:
        streams = "/".join(f"{s.lower()}@depth@100ms/{s.lower()}@trade"
                           for s in self.binance_symbols)  # fmt: skip
        url = binance.STREAM_URL.replace("/ws", "/stream") + f"?streams={streams}"
        async with self.connect(url) as ws:
            self.log.log("binance", "connect")
            trackers = {s: binance.Tracker(s) for s in self.binance_symbols}
            tasks: dict[str, asyncio.Task[bytes] | None] = {
                s: asyncio.create_task(self.fetch(s)) for s in self.binance_symbols
            }
            next_check = time.monotonic() + self.check_seconds
            while (raw := await self._recv(ws, "binance")) is not None:
                self._binance_message(raw, trackers, tasks)
                for s, task in tasks.items():
                    if task is not None and task.done():
                        tasks[s] = self._binance_snapshot(s, task, trackers[s])
                if time.monotonic() >= next_check:
                    next_check = time.monotonic() + self.check_seconds
                    for s, tr in trackers.items():
                        if not tr.needs_snapshot and tasks[s] is None:
                            tr.begin_check()
                            tasks[s] = asyncio.create_task(self.fetch(s))

    def _binance_message(self, raw: str, trackers: dict[str, binance.Tracker],
                         tasks: dict[str, asyncio.Task[bytes] | None]) -> None:  # fmt: skip
        data = json.loads(raw).get("data", {})
        kind = data.get("e")
        channel = "depth" if kind == "depthUpdate" else "trade" if kind == "trade" else "control"
        self.sink.add("binance", channel, raw, self.last_recv["binance"])
        if channel != "depth":
            return
        ev = binance.parse_event(json.dumps(data))
        if ev is None:
            return
        tr = trackers[ev.symbol]
        try:
            tr.on_event(ev)
        except SequenceGapError as e:
            self.log.log("binance", "gap", ev.symbol, error=str(e))
            tr.reset()
            if tasks[ev.symbol] is None:
                tasks[ev.symbol] = asyncio.create_task(self.fetch(ev.symbol))

    def _binance_snapshot(self, symbol: str, task: asyncio.Task[bytes],
                          tr: binance.Tracker) -> asyncio.Task[bytes] | None:  # fmt: skip
        """Handle a finished snapshot fetch; returns a new fetch task if one is needed."""
        try:
            raw = task.result()
        except (OSError, ValueError) as e:
            self.log.log("binance", "snapshot_error", symbol, error=repr(e)[:200])
            tr.reset()
            return asyncio.create_task(self.fetch(symbol))
        self.sink.add("binance", f"snapshot:{symbol}", _text(raw))
        try:
            result = tr.on_snapshot(binance.parse_snapshot(raw))
        except SequenceGapError as e:
            self.log.log("binance", "gap", symbol, error=str(e))
            tr.reset()
            return asyncio.create_task(self.fetch(symbol))
        if result == "stale":
            return asyncio.create_task(self.fetch(symbol))
        if isinstance(result, binance.Comparison):
            self.log.log("binance", "check", symbol, compared=result.compared,
                         mismatched=result.mismatched, examples=list(result.examples))  # fmt: skip
        else:
            self.log.log("binance", result, symbol)
        return None


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Record Kraken and Binance books and trades.")
    ap.add_argument("--hours", type=float, default=None, help="stop after this many hours")
    ap.add_argument("--root", type=Path, default=Path("data/raw"))
    ap.add_argument("--flush-minutes", type=float, default=10.0)
    args = ap.parse_args(argv)

    async def go() -> None:
        rec = Recorder(ParquetSink(args.root, args.flush_minutes * 60), EventLog(args.root))
        if args.hours is not None:
            asyncio.get_running_loop().call_later(args.hours * 3600, rec.stop.set)
        print(f"recording to {args.root} (Ctrl-C to stop)")
        await rec.run()

    try:
        asyncio.run(go())
    except KeyboardInterrupt:
        print("stopped")


if __name__ == "__main__":
    main()
