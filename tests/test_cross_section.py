"""Per-stock rows (H6): units converted correctly from the collector's sums, and the universe
filters applied as agreed."""

from __future__ import annotations

import math
from pathlib import Path

import pyarrow as pa
import pytest

from quant_micro.book_stats import OPEN_NS, BookStats
from quant_micro.cross_section import Universe, day_table, row, universe
from quant_micro.errors import InvalidParameterError
from tests.test_itch import add, directory, execute, system, write

T0 = OPEN_NS + 10**9


def _stats() -> BookStats:
    s = BookStats()
    s.on_top(T0, (100_000, 1, 100_100, 1), True)  # $10.00 / $10.01 for 2 s
    s.on_top(T0 + 2 * 10**9, (100_000, 1, 100_300, 1), True)  # 3 ticks for 2 s
    s.on_execution(T0 + 4 * 10**9, 100_300, 10, +1, True)
    s.on_top(T0 + 4 * 10**9 + 1, (100_100, 1, 100_300, 1), True)  # mid up a tick
    s.on_execution(T0 + 5 * 10**9, 100_100, 10, -1, True)
    s.finish()
    return s


def test_units() -> None:
    r = row("X", ("C", "Y"), _stats().state())
    assert r["etp"] and r["classification"] == "C"
    assert r["spread"] == pytest.approx(2.0)  # (1 tick x 2 s + 3 ticks x 2 s) / 4 s
    assert r["one_tick_share"] == pytest.approx(0.5)
    assert r["mid"] == pytest.approx((10.005 * 2 + 10.015 * 2) / 4)
    assert r["rel_spread_bps"] == pytest.approx((0.01 / 10.005 * 2 + 0.03 / 10.015 * 2) / 4 * 1e4)
    # orders: a buy at mid 10.015, then a sell at mid 10.02 -> one pair, +0.5 tick
    assert (r["orders"], r["pairs"]) == (2, 1)
    assert r["sigma1"] == pytest.approx(0.5) and r["impact1"] == pytest.approx(0.5)
    assert r["dollar_volume"] == pytest.approx(10.03 * 10 + 10.01 * 10)
    assert math.isnan(r["eta"])  # no alternations


def test_universe_filters() -> None:
    rows = [{"mid": 0.5, "orders": 900, "pairs": 10}, {"mid": 20.0, "orders": 499, "pairs": 10},
            {"mid": 20.0, "orders": 500, "pairs": 10}, {"mid": math.nan, "orders": 900, "pairs": 9},
            {"mid": 5.0, "orders": 600, "pairs": 0}]  # fmt: skip
    assert universe(pa.Table.from_pylist(rows)).tolist() == [False, False, True, False, False]
    with pytest.raises(InvalidParameterError):
        Universe(min_price=0)


def test_day_table(tmp_path: Path) -> None:
    msgs = [system("Q", T0 - 1), directory(1, "AAA", etp="Y"), directory(2, "BBB"),
            add(1, 1, "B", 100, "AAA", 100_000, ts=T0), add(1, 2, "S", 100, "AAA", 100_100, ts=T0),
            execute(1, 2, 10, ts=T0 + 10**9)]  # fmt: skip
    t = day_table(write(tmp_path / "d.gz", msgs), workers=2)
    assert t.column("symbol").to_pylist() == ["AAA", "BBB"]
    assert t.column("etp").to_pylist() == [True, False]
    assert t.column("orders").to_pylist() == [1, 0]
    with pytest.raises(FileNotFoundError):
        day_table(tmp_path / "missing.gz")


def test_only_checked_downloads_are_used(tmp_path: Path) -> None:
    from quant_micro.cross_section import build_tables

    itch = tmp_path / "itch"
    itch.mkdir()
    msgs = [system("Q", T0 - 1), directory(1, "AAA")]
    write(itch / "07302019.NASDAQ_ITCH50.gz", msgs)
    (itch / "07302019.NASDAQ_ITCH50.gz.ok").touch()
    (itch / "01302019.NASDAQ_ITCH50.gz").write_bytes(b"half a download")  # no .ok
    built = build_tables(itch, tmp_path / "h6", workers=1)
    assert [p.name for p in built] == ["2019-07-30.parquet"]
