"""Keep Kraken books live for a while and verify the checksum on every message.

    uv run python scripts/kraken_live_check.py [seconds] [depth]

A manual check against the real feed (not run in CI, which is offline). Prints the number of
messages verified per symbol and any checksum mismatches; exits non-zero on a mismatch.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time

import websockets

from quant_micro.errors import ChecksumMismatchError
from quant_micro.kraken import URL, KrakenBook, parse

SYMBOLS = ("BTC/USD", "ETH/USD")


async def check(seconds: float, depth: int) -> int:
    books = {s: KrakenBook(s, depth) for s in SYMBOLS}
    counts = dict.fromkeys(SYMBOLS, 0)
    mismatches = 0
    sub = {"method": "subscribe", "params": {"channel": "book", "symbol": list(SYMBOLS),
                                             "depth": depth}}  # fmt: skip
    end = time.monotonic() + seconds
    async with websockets.connect(URL) as ws:
        await ws.send(json.dumps(sub))
        while time.monotonic() < end:
            raw = await asyncio.wait_for(ws.recv(), timeout=30)
            msg = parse(raw)
            if msg is None:
                continue
            try:
                books[msg.symbol].on_message(msg)
                counts[msg.symbol] += 1
            except ChecksumMismatchError as e:
                mismatches += 1
                print("MISMATCH", e)
                return 1
    for s in SYMBOLS:
        b = books[s].book
        print(f"{s}: {counts[s]:,} messages verified; crossed book: {b.crossed()}")
    print(f"mismatches: {mismatches}")
    return 0


if __name__ == "__main__":
    secs = float(sys.argv[1]) if len(sys.argv) > 1 else 60.0
    depth = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    sys.exit(asyncio.run(check(secs, depth)))
