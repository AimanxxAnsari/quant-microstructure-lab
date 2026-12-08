"""Walk-forward prediction: folds that never look ahead (purged), least squares and logistic
regression recovering known coefficients, the scores on cases worked by hand, and LightGBM
reproducing exactly with its seed."""

from __future__ import annotations

import numpy as np
import pytest

from quant_micro import predict as P
from quant_micro.errors import DataInputError, InvalidParameterError


def test_folds_expand_and_purge() -> None:
    ts = np.arange(0, 100, 10)  # 0 .. 90; four blocks split at 22.75, 45.5, 68.25
    fs = P.folds(ts, horizon_ns=10, n_blocks=4)
    # block 1 is 30, 40; training rows from block 0 whose target (t + 10) is before 30: 0, 10
    assert fs[0].test.tolist() == [3, 4] and fs[0].train.tolist() == [0, 1]
    # block 3 is 70, 80, 90; rows up to 50 qualify (60 + 10 reaches 70)
    assert fs[-1].test.tolist() == [7, 8, 9] and fs[-1].train.tolist() == [0, 1, 2, 3, 4, 5]
    for f in fs:  # nothing in training is at or after its test block, target included
        assert np.all(ts[f.train] + 10 < ts[f.test[0]])
    with pytest.raises(InvalidParameterError):
        P.folds(ts, 10, 1)
    with pytest.raises(DataInputError):
        P.folds(ts[::-1], 10, 2)


def test_ols_and_logistic_recover_known_coefficients() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50_000, 2))
    y = 1.0 + 2.0 * X[:, 0] - 0.5 * X[:, 1]
    assert P.ols(X, y, np.array([[1.0, 2.0]])) == pytest.approx([2.0])
    # P(up) = 1 / (1 + exp(-(0.3 + 1.5 x1 - 1.0 x2)))
    p = 1 / (1 + np.exp(-(0.3 + 1.5 * X[:, 0] - 1.0 * X[:, 1])))
    up = (rng.uniform(size=len(p)) < p).astype(float)
    b = P.logistic_fit(X, up)
    assert b == pytest.approx([0.3, 1.5, -1.0], abs=0.05)


def test_scores_by_hand() -> None:
    y = np.array([1.0, -1.0, 2.0, 0.0])
    s = P.score(np.array([1.0, 1.0, 1.0, 5.0]), y)
    # squared errors 0, 4, 1, 25 over squares 1, 1, 4, 0: 1 - 30 / 6 = -4
    assert s.r2 == pytest.approx(-4.0)
    assert s.hit == pytest.approx(2 / 3)  # the row with no move is not called
    assert P.score(np.zeros(4), y).r2 == 0.0  # predicting no move scores 0


def test_walk_forward_and_reproducible_boosting() -> None:
    rng = np.random.default_rng(1)
    n = 4_000
    X = rng.normal(size=(n, 3))
    y = 0.8 * X[:, 0] + rng.normal(size=n)
    ts = np.arange(n)
    pred = P.walk_forward(X, y, ts, 1, 4, P.ols)
    assert np.isnan(pred[: n // 4]).all() and np.isfinite(pred[n // 4 + 2 :]).all()
    assert P.score(pred, y).r2 > 0.3
    g1 = P.walk_forward(X, y, ts, 1, 3, P.gbm)
    g2 = P.walk_forward(X, y, ts, 1, 3, P.gbm)
    assert np.array_equal(g1, g2, equal_nan=True)
    assert P.score(g1, y).corr > 0.4
