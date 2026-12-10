"""The H5 report: benchmark output is reduced to timings only (the raw file names the host),
and the README text follows the numbers rather than fixed wording."""

from __future__ import annotations

from typing import Any

import pytest

from quant_micro.errors import DataInputError
from quant_micro.studies import cpp_study as C


def _raw() -> dict[str, Any]:
    rows = [("Std", 100, 17e6), ("Std", 10000, 15e6), ("Fast", 100, 28e6), ("Fast", 10000, 27e6)]
    bench = [{"name": f"BM_Book<qml::{s}Storage>/{d}_median", "items_per_second": v,
              "repetitions": 5} for s, d, v in rows]  # fmt: skip
    bench.append({"name": "BM_Book<qml::FastStorage>/100_mean", "items_per_second": 1.0})
    return {"context": {"host_name": "someones-mac", "library_build_type": "release"},
            "benchmarks": bench}  # fmt: skip


def _check(read: float, ref: float, fast: float, py: float, books: int) -> dict[str, Any]:
    seconds = {C.READ: read, "C++ reference book": ref, "C++ fast book": fast,
               "Python book": py}  # fmt: skip
    return {"messages": 282_000_000, "books": books, "seconds": seconds, "all_equal": True,
            "machine": "arm64 Darwin", "python": "3.12"}  # fmt: skip


def _res(market_fast: float) -> dict[str, Any]:
    two = _check(11.4, 12.0, 11.9, 138.0, 2)
    rows = {"quotes_rows": 10, "trades_rows": 5, "orders_rows": 20}
    two["checks"] = {"fast": {"AAPL": rows, "MSFT": rows}}
    market = _check(11.6, 106.0, market_fast, 700.0, 8849)
    market["books_agreeing_with_python"] = {"reference": 8849, "fast": 8849}
    market["totals"] = {"orders_left": 0, "problems": 0, "crossed_in_market_hours": 485}
    return {"two": two, "market": market, "bench": C.bench_summary(_raw())}


def test_benchmark_summary_keeps_timings_only() -> None:
    s = C.bench_summary(_raw())
    assert s["million_messages_a_second"] == {"std": {"100": 17.0, "10000": 15.0},
                                              "fast": {"100": 28.0, "10000": 27.0}}  # fmt: skip
    assert "someones-mac" not in str(s) and s["repetitions"] == 5
    with pytest.raises(DataInputError):
        C.bench_summary({"benchmarks": [{"name": "other"}]})


def test_summary_follows_the_numbers() -> None:
    text = "\n".join(C._summary(_res(market_fast=41.4)))
    assert "Identical" in text and "8,849 of 8,849" in text
    assert "11.6 times faster" in text  # 138.0 / 11.9
    assert "94.4 s with the reference storage to 29.8 s" in text  # 106.0 - 11.6, 41.4 - 11.6
    assert "A smaller gain than on the whole market" in text  # 1.6 to 1.8 times < 3.2 times
    # if the whole-market gain were smaller than the benchmark's, the sentence goes
    assert "A smaller gain" not in "\n".join(C._summary(_res(market_fast=80.0)))
