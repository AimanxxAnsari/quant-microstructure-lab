"""Fitting laws across stocks: known slopes recovered, the robust fit unmoved by outliers,
the stock bootstrap honest about repeated stocks, and loud failures on bad input."""

from __future__ import annotations

import numpy as np
import pytest

from quant_micro.errors import DataInputError, InvalidParameterError
from quant_micro.laws import binned_means, bootstrap_by_group, ols, stable, theil_sen


def test_ols_recovers_a_power_law_exactly() -> None:
    x = np.log(np.linspace(0.5, 20, 50))
    f = ols(x, 0.3 + 0.9 * x)
    assert f.slope == pytest.approx(0.9) and f.intercept == pytest.approx(0.3)
    assert f.r2 == pytest.approx(1.0) and f.n == 50


def test_r2_is_undefined_when_y_is_flat() -> None:
    f = ols(np.arange(5.0), np.zeros(5))
    assert f.slope == pytest.approx(0.0) and np.isnan(f.r2)


def test_theil_sen_ignores_a_few_wild_points_and_matches_the_exact_version() -> None:
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 3, 400)
    y = 1.0 * x + rng.normal(0, 0.05, 400)
    x[:20], y[:20] = 3.0, -5.0  # 5% wild points at the edge, where they have leverage
    assert theil_sen(x, y) == pytest.approx(1.0, abs=0.03)
    assert abs(ols(x, y).slope - 1.0) > 0.1  # least squares is pulled away
    # many points: the sampled median of pairs agrees with the exact one on smaller data
    exact = theil_sen(x[:300], y[:300], pairs=10**9)
    assert theil_sen(x[:300], y[:300], pairs=20_000) == pytest.approx(exact, abs=0.02)


def test_bootstrap_by_stock_widens_intervals_when_days_repeat_a_stock() -> None:
    rng = np.random.default_rng(2)
    stocks = np.repeat(np.arange(200), 7)  # 200 stocks, 7 days each
    level = rng.normal(0, 1, 200)[stocks]  # each stock's own level, shared by its days
    y = level + rng.normal(0, 0.1, len(stocks))

    def mean(rows: np.ndarray) -> float:
        return float(y[rows].mean())

    se_stock, lo, hi = bootstrap_by_group(stocks, mean, n=500)
    se_naive, _, _ = bootstrap_by_group(np.arange(len(y)), mean, n=500)
    assert lo < y.mean() < hi
    # the honest error is close to sd(level) / sqrt(200); treating days as independent
    # pretends there are 1,400 stocks and comes out about sqrt(7) times too small
    assert se_stock == pytest.approx(1 / np.sqrt(200), rel=0.25)
    assert se_stock / se_naive == pytest.approx(np.sqrt(7), rel=0.25)


def test_stability_rule() -> None:
    assert stable(0.95, 0.02, 0.97, 0.01)  # 0.02 apart, allowance 1.96 x 0.022
    assert not stable(0.85, 0.02, 0.97, 0.01)


def test_binned_means() -> None:
    x = np.array([0.1, 0.2, 1.1, 1.9, 5.0])
    y = np.array([1.0, 3.0, 10.0, 20.0, 99.0])
    w = np.array([1.0, 1.0, 3.0, 1.0, 1.0])
    c, m, tw = binned_means(x, y, w, np.array([0.0, 1.0, 2.0, 3.0]))
    assert c.tolist() == [0.5, 1.5] and m.tolist() == [2.0, 12.5] and tw.tolist() == [2.0, 4.0]


def test_bad_input_fails_loudly() -> None:
    with pytest.raises(DataInputError, match="finite"):
        ols(np.array([1.0, np.nan, 3.0]), np.array([1.0, 2.0, 3.0]))
    with pytest.raises(DataInputError, match="does not vary"):
        ols(np.ones(5), np.arange(5.0))
    with pytest.raises(DataInputError, match="at least 3"):
        theil_sen(np.array([1.0, 2.0]), np.array([1.0, 2.0]))
    with pytest.raises(DataInputError, match="10 groups"):
        bootstrap_by_group(np.arange(5), lambda r: 0.0)
    with pytest.raises(InvalidParameterError):
        bootstrap_by_group(np.arange(50), lambda r: 0.0, n=10)
