"""Check the C++ ITCH book against the Python book on a full day, and time both.

    uv run python scripts/cpp_check.py data/itch/07302019.NASDAQ_ITCH50.gz AAPL MSFT
    uv run python scripts/cpp_check.py data/itch/07302019.NASDAQ_ITCH50.gz   # whole market

Reads the file several times: once only to decompress and frame it (the floor under any
scan), then a scan with each book. With symbols, each book runs with and without the tape,
and the fast book once more with worker threads; all must end the day with the same orders,
levels, counters and crosses and record identical quotes, trades and order events, row for
row (reports/cpp_check.json). With no symbols, every symbol in the Stock Directory gets a book,
without the tape; the fast book also runs with 1 to 10 worker threads, and every book's
end-of-day state in every run must agree with the Python book
(reports/cpp_check_market.json; the Python run takes about 12 minutes). Reports hold
statistics only; the ITCH file itself is never committed. Exits 1 if anything differs.
"""

from __future__ import annotations

import json
import platform
import sys
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from quant_micro import _cpp
from quant_micro.itch import ORDER_COLS, OrderBook, from_cpp, scan

BACKENDS = {"reference": _cpp.scan_reference, "fast": _cpp.scan_fast}
WORKERS = (1, 2, 3, 4, 6, 8, 10)  # whole market: the fast book with this many book threads
TWO_SYMBOL_WORKERS = 4


def timed[T](label: str, f: Callable[[], T], log: dict[str, float]) -> T:
    t0 = time.perf_counter()
    out = f()
    log[label] = time.perf_counter() - t0
    print(f"  {label}: {log[label]:,.1f} s", flush=True)
    return out


def book_state(b: OrderBook) -> dict[str, Any]:
    return {"orders": {r: (o.side, o.price, o.shares) for r, o in b.orders.items()},
            "levels": {s: dict(b.levels[s]) for s in "BS"}, "counts": dict(b.counts),
            "problems": dict(b.problems), "crossed": b.crossed_events,
            "executed": b.executed_shares, "hidden": b.hidden_shares,
            "crosses": list(b.crosses)}  # fmt: skip


def python_tape(b: OrderBook) -> dict[str, np.ndarray]:
    t = b.tape
    assert t is not None
    return {"quotes": np.array(t.quotes, dtype=np.int64).reshape(-1, 6),
            "trades": np.array(t.trades, dtype=np.int64).reshape(-1, 6),
            "orders": np.column_stack([np.frombuffer(t.orders[c], dtype=np.int64)
                                       for c in ORDER_COLS]).reshape(-1, 7)}  # fmt: skip


def cpp_tape(b: _cpp.CppBook) -> dict[str, np.ndarray]:
    return {"quotes": b.tape_quotes(), "trades": b.tape_trades(), "orders": b.tape_orders()}


def compare(py: OrderBook, cpp: _cpp.CppBook) -> dict[str, Any]:
    """Which parts of one symbol's day agree, with row counts."""
    out: dict[str, Any] = {"state_equal": book_state(from_cpp(cpp)) == book_state(py)}
    a, b = python_tape(py), cpp_tape(cpp)
    for k in a:
        out[f"{k}_rows"] = len(a[k])
        out[f"{k}_equal"] = bool(a[k].shape == b[k].shape and np.array_equal(a[k], b[k]))
    return out


def market(path: str) -> int:
    """Every symbol: end-of-day state of each C++ book against the Python book."""
    times: dict[str, float] = {}
    print(f"{Path(path).name}, whole market")
    n = timed("read only (C++: decompress and frame)", lambda: _cpp.count_messages(path), times)
    runs = {name: timed(f"C++ {name} book", partial(f, path, [], False), times)
            for name, f in BACKENDS.items()}  # fmt: skip
    parallel: dict[str, dict[str, float]] = {}
    for w in WORKERS:
        name = f"fast, {w} workers"
        r = timed(f"C++ {name}", partial(_cpp.scan_fast, path, [], False, w), times)
        load = r["worker_messages"]
        parallel[str(w)] = {
            "reader_seconds": r["reader_seconds"],
            "reader_wait_seconds": r["reader_wait_seconds"],
            "busiest_worker_vs_even": max(load) * len(load) / sum(load),
        }
        runs[name] = r
    py = timed("Python book", lambda: scan(path, ()), times)
    names = list(py.books)
    agree = {name: sum(book_state(from_cpp(r["books"][s])) == book_state(py.books[s])
                       for s in names)
             for name, r in runs.items()}  # fmt: skip
    same = all(list(r["books"]) == names and r["messages"] == n for r in runs.values())
    ok = same and py.messages == n and all(v == len(names) for v in agree.values())
    books = py.books.values()
    out = {"file": Path(path).name, "messages": n, "books": len(names),
           "machine": f"{platform.machine()} {platform.system()} {platform.release()}",
           "python": platform.python_version(), "seconds": times,
           "million_messages_a_second": {k: n / v / 1e6 for k, v in times.items()},
           "books_agreeing_with_python": agree, "workers": parallel,
           "totals": {"orders_left": sum(len(b.orders) for b in books),
                      "problems": sum(sum(b.problems.values()) for b in books),
                      "crossed_in_market_hours": sum(b.crossed_events for b in books),
                      "displayed_executed": sum(b.executed_shares for b in books),
                      "hidden_executed": sum(b.hidden_shares for b in books)},
           "all_equal": ok}  # fmt: skip
    print(f"books agreeing with Python out of {len(names)}: {agree}; totals {out['totals']}")
    print("ALL EQUAL" if ok else "MISMATCH")
    Path("reports").mkdir(exist_ok=True)
    Path("reports/cpp_check_market.json").write_text(json.dumps(out, indent=2) + "\n")
    return 0 if ok else 1


def main(path: str, symbols: tuple[str, ...]) -> int:
    if not symbols:
        return market(path)
    times: dict[str, float] = {}
    print(f"{Path(path).name}, symbols {', '.join(symbols)}")
    n = timed("read only (C++: decompress and frame)", lambda: _cpp.count_messages(path), times)
    runs: dict[str, Any] = {}
    for name, f in BACKENDS.items():
        timed(f"C++ {name} book", partial(f, path, list(symbols), False), times)
        runs[name] = timed(f"C++ {name} book with tape", partial(f, path, list(symbols), True),
                           times)  # fmt: skip
    name = f"fast, {TWO_SYMBOL_WORKERS} workers"
    runs[name] = timed(f"C++ {name}, with tape",
                       partial(_cpp.scan_fast, path, list(symbols), True, TWO_SYMBOL_WORKERS),
                       times)  # fmt: skip
    timed("Python book", lambda: scan(path, symbols), times)
    py = timed("Python book with tape", lambda: scan(path, symbols, tape=True), times)
    timed("convert C++ result to Python objects",
          lambda: {s: from_cpp(b) for s, b in runs["fast"]["books"].items()},
          times)  # fmt: skip

    checks = {name: {s: compare(py.books[s], r["books"][s]) for s in symbols}
              for name, r in runs.items()}  # fmt: skip
    same_file = all(r["messages"] == py.messages == n for r in runs.values())
    ok = same_file and all(v for c in checks.values() for s in c.values() for k, v in s.items()
                           if k.endswith("_equal"))  # fmt: skip
    out = {"file": Path(path).name, "symbols": list(symbols), "messages": n,
           "machine": f"{platform.machine()} {platform.system()} {platform.release()}",
           "python": platform.python_version(), "seconds": times,
           "million_messages_a_second": {k: n / v / 1e6 for k, v in times.items()},
           "same_message_count": same_file, "checks": checks, "all_equal": ok}  # fmt: skip
    for name, c in checks.items():
        for s, r in c.items():
            print(f"{name} {s}: " + ", ".join(f"{k} {v}" for k, v in r.items()))
    print("ALL EQUAL" if ok else "MISMATCH")
    Path("reports").mkdir(exist_ok=True)
    Path("reports/cpp_check.json").write_text(json.dumps(out, indent=2) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: cpp_check.py FILE [SYMBOL ...]")
    sys.exit(main(sys.argv[1], tuple(sys.argv[2:])))
