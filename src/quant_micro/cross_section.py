"""One row per stock per ITCH day, from the H6 statistics (docs/design/cross_section.md).

``day_table`` scans a whole day with the C++ book (every symbol, statistics on) and turns each
book's sums into per-stock measures in readable units. ``universe`` applies the H6 filters.
The tables are built from Nasdaq's data, so they stay in ``data/`` (git-ignored); only
statistics across stocks are published.

Units: spreads, mid changes and impact in ticks (one cent); prices in dollars; times in
seconds; the relative spread in basis points.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa

from quant_micro import _cpp
from quant_micro.book_stats import TICK
from quant_micro.errors import InvalidParameterError

NS = 1e9
PRICE = 1e4  # Price(4) units in a dollar


@dataclass(frozen=True)
class Universe:
    """Which stock-days count (H6 brainstorm, 2026-12-11)."""

    min_price: float = 1.0  # dollars, time-weighted mid
    min_orders: int = 500  # market orders in market hours

    def __post_init__(self) -> None:
        if self.min_price <= 0 or self.min_orders < 2:
            raise InvalidParameterError(f"min_price must be > 0 and min_orders >= 2: {self}")


def _ratio(num: float, den: float) -> float:
    return num / den if den else math.nan


def row(symbol: str, directory: tuple[str, str], s: Mapping[str, Any]) -> dict[str, Any]:
    """One stock's measures from its statistics (``BookStats.state()``)."""
    t = s["time_two_sided"]
    pairs, n_alt = s["pairs"], s["alternations"]
    return {
        "symbol": symbol,
        "classification": directory[0],
        "etp": directory[1] == "Y",
        "seconds_two_sided": t / NS,
        "mid": _ratio(s["mid_time"], t) / PRICE,  # dollars, time-weighted
        "spread": _ratio(s["spread_time"], t) / TICK,  # ticks, time-weighted
        "rel_spread_bps": _ratio(s["rel_spread_time"], t) * 1e4,
        "one_tick_share": _ratio(s["time_one_tick"], t),
        "orders": s["orders"],
        "shares": s["order_shares"],
        "dollar_volume": s["order_dollars"],
        "spread_at_orders": _ratio(s["spread_at_orders"], s["counted"]) / TICK,
        # mid changes are kept in units of half a Price(4) unit (mid x 2)
        "sigma1": math.sqrt(_ratio(s["sum_d2"], pairs)) / (2 * TICK) if pairs else math.nan,
        "impact1": _ratio(s["impact_sum"], s["impact_n"]) / (2 * TICK),
        "pairs": pairs,
        "eta": _ratio(s["continuations"], 2 * n_alt),  # every print
        "alternations": n_alt,
        "continuations": s["continuations"],
        "jumps": s["jumps"],
        "eta_lit": _ratio(s["lit_continuations"], 2 * s["lit_alternations"]),  # displayed only
        "lit_alternations": s["lit_alternations"],
        "lit_continuations": s["lit_continuations"],
        "lit_jumps": s["lit_jumps"],
        # one move per market order (a sweep through several levels counts once)
        "eta_order": _ratio(s["order_continuations"], 2 * s["order_alternations"]),
        "order_alternations": s["order_alternations"],
        "order_continuations": s["order_continuations"],
        "hidden_shares": s["hidden_shares"],
        "impact_by_size_n": list(s["impact_by_size_n"]),
        "impact_by_size_sum": list(s["impact_by_size_sum"]),
        "b_seconds": [x / NS for x in s["b_time_two_sided"]],
        "b_spread_time": list(s["b_spread_time"]),
        "b_rel_spread_time": list(s["b_rel_spread_time"]),
        "b_orders": list(s["b_orders"]),
        "b_shares": list(s["b_shares"]),
        "b_pairs": list(s["b_pairs"]),
        "b_sum_d2": list(s["b_sum_d2"]),
    }


def day_table(path: Path | str, workers: int = 4) -> pa.Table:
    """Every symbol on the day, one row each (C++ fast book, ``workers`` book threads)."""
    if not Path(path).is_file():
        raise FileNotFoundError(path)
    raw = _cpp.scan_fast(str(path), [], False, workers, True)
    rows = [row(sym, raw["directory"][sym], book.stats_state())
            for sym, book in raw["books"].items()]  # fmt: skip
    return pa.Table.from_pylist(rows)


def universe(table: pa.Table, u: Universe = Universe()) -> np.ndarray:
    """Boolean mask of the rows that count."""
    mid = np.asarray(table.column("mid").to_numpy(zero_copy_only=False), dtype=float)
    orders = np.asarray(table.column("orders").to_numpy(), dtype=float)
    pairs = np.asarray(table.column("pairs").to_numpy(), dtype=float)
    return (np.nan_to_num(mid) >= u.min_price) & (orders >= u.min_orders) & (pairs > 0)


def build_tables(itch_dir: Path, out_dir: Path, workers: int = 4) -> list[Path]:
    """A table per downloaded ITCH day (``MMDDYYYY.NASDAQ_ITCH50.gz``) into ``out_dir`` as
    ``YYYY-MM-DD.parquet``; days already built are skipped. Only complete downloads count:
    ``make itch-days`` marks a file with ``.ok`` once its length and gzip check pass, so a
    file still downloading is never read."""
    import pyarrow.parquet as pq

    out_dir.mkdir(parents=True, exist_ok=True)
    done = []
    for f in sorted(itch_dir.glob("*.NASDAQ_ITCH50.gz")):
        if not f.with_name(f.name + ".ok").exists():
            continue
        mmddyyyy = f.name[:8]
        day = f"{mmddyyyy[4:]}-{mmddyyyy[:2]}-{mmddyyyy[2:4]}"
        target = out_dir / f"{day}.parquet"
        if not target.exists():
            pq.write_table(day_table(f, workers), target, compression="zstd")
        done.append(target)
    return done


if __name__ == "__main__":
    import sys

    repo = Path.cwd()
    built = build_tables(repo / "data" / "itch", repo / "data" / "h6")
    print("\n".join(str(p) for p in built), file=sys.stdout)
