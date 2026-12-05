"""Rebuild order books from a Nasdaq ITCH 5.0 day and report the integrity checks.

    uv run python scripts/itch_check.py data/itch/07302019.NASDAQ_ITCH50.gz AAPL MSFT

Reads the whole file once (it streams; nothing is held but the chosen symbols' books), then
prints, per symbol: messages by type, problems (orders referenced but not on the book, sizes
below zero), crossed-book events during market hours, displayed and hidden executed volume,
the opening and closing cross, and the orders still on the book. Writes the same summary to
reports/itch_check.json (statistics only; the ITCH file itself is never committed).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from quant_micro.itch import PRICE_SCALE, scan


def main(path: str, symbols: tuple[str, ...]) -> int:
    t0 = time.perf_counter()
    res = scan(path, symbols)
    seconds = time.perf_counter() - t0
    out = {"file": Path(path).name, "messages": res.messages, "seconds": seconds,
           "by_type": dict(res.by_type.most_common()),
           "system_events": [{"ns": ns, "code": c} for ns, c in res.system_events],
           "symbols": {}}  # fmt: skip
    print(f"{Path(path).name}: {res.messages:,} messages in {seconds:,.0f} s "
          f"({res.messages / seconds / 1e6:.2f} million a second)")  # fmt: skip
    bad = 0
    for s, b in res.books.items():
        crosses = {k: {"price": p / PRICE_SCALE, "shares": n} for k, p, n in b.crosses}
        summary = {"by_type": dict(b.counts.most_common()), "problems": dict(b.problems),
                   "crossed_events": b.crossed_events, "displayed_executed": b.executed_shares,
                   "hidden_executed": b.hidden_shares, "crosses": crosses,
                   "orders_left": len(b.orders)}  # fmt: skip
        out["symbols"][s] = summary
        print(f"{s}: {sum(b.counts.values()):,} messages; problems {dict(b.problems) or 'none'}; "
              f"crossed in market hours {b.crossed_events}; executed {b.executed_shares:,} "
              f"displayed + {b.hidden_shares:,} hidden; crosses {crosses}; "
              f"orders left {len(b.orders):,}")  # fmt: skip
        bad += sum(b.problems.values()) + b.crossed_events
    Path("reports").mkdir(exist_ok=True)
    Path("reports/itch_check.json").write_text(json.dumps(out, indent=2) + "\n")
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit("usage: itch_check.py FILE SYMBOL [SYMBOL ...]")
    sys.exit(main(sys.argv[1], tuple(sys.argv[2:])))
