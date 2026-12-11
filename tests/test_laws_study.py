"""The H6 study on synthetic stock-days with known answers: a spread exactly proportional to
sigma_1 for small-tick stocks, impact growing as a known power of size, a known intraday shape,
and commentary that follows the numbers (including days that fail the stability rule)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pyarrow as pa
import pytest

from quant_micro.book_stats import N_BUCKETS, N_SIZES, TICK
from quant_micro.studies import laws_study as L


def _table(n_stocks: int = 60, days: int = 3, seed: int = 4) -> pa.Table:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for d in range(days):
        for k in range(n_stocks):
            sigma1 = float(np.exp(rng.uniform(0.0, 2.5)))
            large = k % 4 == 0
            orders, avg = 2_000, 100.0
            n_b, s_b = [0] * N_SIZES, [0] * N_SIZES
            for b in range(3, 12):  # impact = 0.5 sigma_1 (size / average) ** 0.4
                size = 1.5 * 2.0**b
                resp = 0.5 * sigma1 * (size / avg) ** 0.4  # ticks
                n_b[b] = 100
                s_b[b] = round(resp * 2 * TICK * 100)
            secs = [100.0] * N_BUCKETS
            rows.append({
                "symbol": f"S{k}", "day": f"2019-0{d + 1}-30", "etp": k % 10 == 0,
                "mid": 20.0, "orders": orders, "shares": orders * avg, "sigma1": sigma1,
                "spread": 2.0, "spread_at_orders": 1.0 if large else 1.3 * sigma1,
                "one_tick_share": 0.95 if large else 0.05,
                "eta": 0.8, "eta_lit": 0.6 if large else 0.9, "eta_order": 0.6 if large else 0.9,
                "impact_by_size_n": n_b, "impact_by_size_sum": s_b, "b_seconds": secs,
                # the spread is twice the day's level in the first bucket, the day's level after
                "b_spread_time": [s * 2.0 * TICK * 1e9 * (2.0 if i == 0 else 1.0)
                                  for i, s in enumerate(secs)],
                "b_shares": [3.0 if i == N_BUCKETS - 1 else 1.0 for i in range(N_BUCKETS)],
                "b_pairs": [10] * N_BUCKETS,
                "b_sum_d2": [10 * (2 * TICK * sigma1) ** 2] * N_BUCKETS,
            })  # fmt: skip
    return pa.Table.from_pylist(rows)


def test_spread_law_recovers_proportionality_for_small_tick_stocks() -> None:
    sl = L.spread_law(_table())
    small, large = sl["classes"]["small tick"], sl["classes"]["large tick"]
    assert small["slope"] == pytest.approx(1.0) and small["r2"] == pytest.approx(1.0)
    assert small["median_ratio"] == pytest.approx(1.3)
    assert large["slope"] == pytest.approx(0.0, abs=1e-9)  # pinned at one tick
    assert np.isnan(large["r2"])  # nothing varies: R^2 undefined
    assert np.isnan(sl["classes"]["between"]["slope"])  # no such stocks here
    assert set(sl["days"]) == {"2019-01-30", "2019-02-30", "2019-03-30"}


def test_impact_exponent_and_level() -> None:
    im = L.impact(_table())
    assert im["beta"] == pytest.approx(0.4, abs=0.01)
    assert im["stocks"] == 60


def test_intraday_shape() -> None:
    iday = L.intraday(_table())
    assert iday["spread"][0] == pytest.approx(2.0) and iday["spread"][5] == pytest.approx(1.0)
    assert iday["volatility"][3] == pytest.approx(1.0)
    assert iday["volume"][-1] == pytest.approx(3.0 * N_BUCKETS / (N_BUCKETS + 2))


def test_tick_summary() -> None:
    tk = L.tick(_table())
    assert tk["large_share"] == pytest.approx(0.25)
    assert tk["eta"]["large tick"]["eta_lit"][1] == pytest.approx(0.6)
    assert tk["spearman_one_tick_eta_lit"] < -0.5


def _res() -> dict[str, Any]:
    t = _table()
    return {"days": ["a", "b"], "stock_days": t.num_rows, "stocks": 60, "etp_share": 0.1,
            "spread_law": L.spread_law(t), "tick": L.tick(t), "impact": L.impact(t),
            "intraday": L.intraday(t)}  # fmt: skip


def test_commentary_follows_the_numbers() -> None:
    res = _res()
    sl = res["spread_law"]
    sl["slope"], sl["slope_ci"] = 0.95, [0.93, 0.96]
    for v in sl["days"].values():
        v["stable"] = True
    text = "\n".join(L._summary(res))
    assert "Strict proportionality (slope 1) is outside the interval" in text
    assert "3 of 3 days pass" in text and "do not" not in text
    sl["slope_ci"] = [0.9, 1.02]
    first = next(iter(sl["days"]))
    sl["days"][first]["stable"] = False
    text = "\n".join(L._summary(res))
    assert "Proportionality (slope 1) is inside the interval" in text
    assert "2 of 3 days pass" in text and f"{first} do not" in text
    assert L._share(0.0001) == "almost none (below 0.005)" and L._share(0.4) == "0.40"


def test_ranks_average_ties() -> None:
    assert L._ranks(np.array([3.0, 1.0, 3.0, 2.0])).tolist() == [2.5, 0.0, 2.5, 1.0]
