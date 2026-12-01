"""Keep Binance books live and check them against fresh snapshots.

    uv run python scripts/binance_live_check.py [seconds] [check_every_seconds]

A manual check against the real feed (not run in CI, which is offline). Syncs BTCUSDT and
ETHUSDT from the diff-depth stream and a REST snapshot, then every few seconds pauses applying
events, fetches a new snapshot, applies events up to the one that straddles its id, and
compares every level that event did not touch. Prints events applied, gaps and mismatches;
exits non-zero on a mismatch or gap.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
import urllib.request
from decimal import Decimal

import websockets

from quant_micro.binance import (
    REST_URL,
    STREAM_URL,
    BinanceBook,
    DepthEvent,
    compare,
    parse_event,
    parse_snapshot,
)
from quant_micro.book import Side
from quant_micro.errors import SequenceGapError

SYMBOLS = ("BTCUSDT", "ETHUSDT")
LIMIT = 1000  # snapshot levels per side


def fetch(symbol: str) -> bytes:
    url = f"{REST_URL}?symbol={symbol}&limit={LIMIT}"
    req = urllib.request.Request(url, headers={"User-Agent": "quant-microstructure-lab"})
    with urllib.request.urlopen(req, timeout=10) as r:  # noqa: S310 (fixed https URL)
        body: bytes = r.read()
        return body


class Checker:
    def __init__(self, symbol: str) -> None:
        self.bb = BinanceBook(symbol)
        self.events = self.checks = self.compared = self.mismatched = self.gaps = 0
        self.paused: list[DepthEvent] | None = None  # events held during a check
        self.task: asyncio.Task[bytes] | None = None

    def start_check(self) -> None:
        self.paused = []
        self.task = asyncio.create_task(asyncio.to_thread(fetch, self.bb.symbol))

    def on_event(self, e: DepthEvent) -> None:
        if self.paused is not None:
            self.paused.append(e)
            return
        self.bb.on_event(e)
        self.events += 1

    def finish_check(self) -> None:
        assert self.task is not None and self.paused is not None
        snap = parse_snapshot(self.task.result())
        held, self.paused, self.task = self.paused, None, None
        if self.bb.last_id is None or snap.last_id < self.bb.last_id:
            for e in held:  # the snapshot is older than our book: no exact comparison
                self.on_event(e)
            return
        touched: dict[Side, set[Decimal]] = {Side.BID: set(), Side.ASK: set()}
        rest = []
        for e in held:
            if self.bb.last_id is not None and self.bb.last_id >= snap.last_id:
                rest.append(e)
                continue
            self.on_event(e)
            if e.first_id <= snap.last_id <= e.final_id and e.final_id > snap.last_id:
                touched = {Side.BID: e.prices(Side.BID), Side.ASK: e.prices(Side.ASK)}
        if self.bb.last_id is None or self.bb.last_id < snap.last_id:
            rest_ids = [e.final_id for e in rest]
            print(f"{self.bb.symbol}: snapshot {snap.last_id} beyond held events {rest_ids[:3]}")
        else:
            c = compare(self.bb.book, snap, touched, self.bb.bid_floor, self.bb.ask_ceiling)
            self.checks += 1
            self.compared += c.compared
            self.mismatched += c.mismatched
            for x in c.examples:
                print(f"{self.bb.symbol} MISMATCH {x}")
        for e in rest:
            self.on_event(e)


async def run(seconds: float, every: float) -> int:
    checkers = {s: Checker(s) for s in SYMBOLS}
    streams = "/".join(f"{s.lower()}@depth@100ms" for s in SYMBOLS)
    url = STREAM_URL.replace("/ws", "/stream") + f"?streams={streams}"
    end, next_check = time.monotonic() + seconds, time.monotonic() + every
    async with websockets.connect(url, max_size=2**24) as ws:
        for s in SYMBOLS:  # sync: buffer, then snapshot
            checkers[s].task = asyncio.create_task(asyncio.to_thread(fetch, s))
        while time.monotonic() < end:
            raw = await asyncio.wait_for(ws.recv(), timeout=30)
            e = parse_event(json.dumps(json.loads(raw)["data"]))
            if e is None:
                continue
            c = checkers[e.symbol]
            try:
                c.on_event(e)
                if not c.bb.synced and c.task is not None and c.task.done():
                    if not c.bb.on_snapshot(parse_snapshot(c.task.result())):
                        c.task = asyncio.create_task(asyncio.to_thread(fetch, e.symbol))
                    else:
                        c.task = None
                elif c.paused is not None and c.task is not None and c.task.done():
                    c.finish_check()
            except SequenceGapError as err:
                c.gaps += 1
                print("GAP", err)
                c.bb.reset()
                c.task = asyncio.create_task(asyncio.to_thread(fetch, e.symbol))
            if time.monotonic() > next_check:
                for ch in checkers.values():
                    if ch.bb.synced and ch.paused is None and ch.task is None:
                        ch.start_check()
                next_check = time.monotonic() + every
    bad = 0
    for s, c in checkers.items():
        crossed = c.bb.book.crossed()
        print(
            f"{s}: {c.events:,} events applied, {c.gaps} gaps, {c.checks} snapshot checks, "
            f"{c.compared:,} levels compared, {c.mismatched} mismatched, crossed {crossed}"
        )
        bad += c.gaps + c.mismatched + int(crossed)
    return 1 if bad else 0


if __name__ == "__main__":
    secs = float(sys.argv[1]) if len(sys.argv) > 1 else 90.0
    every = float(sys.argv[2]) if len(sys.argv) > 2 else 20.0
    sys.exit(asyncio.run(run(secs, every)))
