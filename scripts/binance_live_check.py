"""Keep Binance books live and check them against fresh snapshots.

    uv run python scripts/binance_live_check.py [seconds] [check_every_seconds]

A manual check against the real feed (not run in CI, which is offline), using the same
``binance.Tracker`` as the recorder: sync BTCUSDT and ETHUSDT, then every few seconds compare
each book with a fresh snapshot (exactly, by holding events while it downloads). Prints events,
gaps and mismatches; exits non-zero on a gap, a mismatch or a crossed book.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time

import websockets

from quant_micro import binance
from quant_micro.errors import SequenceGapError
from quant_micro.recorder import _default_fetch

SYMBOLS = ("BTCUSDT", "ETHUSDT")


async def run(seconds: float, every: float) -> int:
    trackers = {s: binance.Tracker(s) for s in SYMBOLS}
    tasks: dict[str, asyncio.Task[bytes] | None] = {
        s: asyncio.create_task(_default_fetch(s)) for s in SYMBOLS
    }
    stats = {s: {"events": 0, "gaps": 0, "checks": 0, "compared": 0, "mismatched": 0}
             for s in SYMBOLS}  # fmt: skip
    streams = "/".join(f"{s.lower()}@depth@100ms" for s in SYMBOLS)
    url = binance.STREAM_URL.replace("/ws", "/stream") + f"?streams={streams}"
    end, next_check = time.monotonic() + seconds, time.monotonic() + every
    async with websockets.connect(url, max_size=2**24) as ws:
        while time.monotonic() < end:
            raw = await asyncio.wait_for(ws.recv(), timeout=30)
            ev = binance.parse_event(json.dumps(json.loads(raw)["data"]))
            if ev is None:
                continue
            tr, st = trackers[ev.symbol], stats[ev.symbol]
            try:
                tr.on_event(ev)
                st["events"] += 1
            except SequenceGapError as e:
                st["gaps"] += 1
                print("GAP", e)
                tr.reset()
                tasks[ev.symbol] = asyncio.create_task(_default_fetch(ev.symbol))
            for s, task in tasks.items():
                if task is None or not task.done():
                    continue
                tasks[s] = None
                result = trackers[s].on_snapshot(binance.parse_snapshot(task.result()))
                if result == "stale":
                    tasks[s] = asyncio.create_task(_default_fetch(s))
                elif isinstance(result, binance.Comparison):
                    stats[s]["checks"] += 1
                    stats[s]["compared"] += result.compared
                    stats[s]["mismatched"] += result.mismatched
                    for x in result.examples:
                        print(f"{s} MISMATCH {x}")
            if time.monotonic() > next_check:
                next_check = time.monotonic() + every
                for s, tr in trackers.items():
                    if not tr.needs_snapshot and tasks[s] is None:
                        tr.begin_check()
                        tasks[s] = asyncio.create_task(_default_fetch(s))
    bad = 0
    for s, st in stats.items():
        crossed = trackers[s].bb.book.crossed()
        print(f"{s}: {st['events']:,} events, {st['gaps']} gaps, {st['checks']} snapshot checks, "
              f"{st['compared']:,} levels compared, {st['mismatched']} mismatched, "
              f"crossed {crossed}")  # fmt: skip
        bad += st["gaps"] + st["mismatched"] + int(crossed)
    return 1 if bad else 0


if __name__ == "__main__":
    secs = float(sys.argv[1]) if len(sys.argv) > 1 else 90.0
    every = float(sys.argv[2]) if len(sys.argv) > 2 else 20.0
    sys.exit(asyncio.run(run(secs, every)))
