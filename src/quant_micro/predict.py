"""Walk-forward prediction of the mid's next move (H3.2).

Rows (``features.Panel``) are cut into ``n_blocks`` contiguous blocks of time. For each block
after the first, the models are fitted on every earlier block and scored on that block
(expanding window). A training row whose target ends at or after the test block's first time
is purged, so no training target overlaps the test period.

Models, all predicting from the same standardised features (means and deviations from the
training rows only):

* ``ols``: least squares for the move in bps;
* ``logit``: logistic regression for the direction (up against down, rows where the mid moved),
  fitted by Newton's method with a small ridge so it is defined when classes separate; its
  prediction is the probability of up minus 1/2;
* ``gbm``: LightGBM regression for the move in bps, small and seeded so results reproduce.

Scores, out of sample: ``r2``, the share of the mean square move explained, 1 - mean((y -
yhat)^2) / mean(y^2), so predicting no move scores 0; ``hit``, the share of rows with a move and
a non-zero prediction whose direction is right; ``corr``, the correlation of prediction and
move.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np

from quant_micro.errors import DataInputError, InvalidParameterError

Array = np.ndarray
Model = Callable[[Array, Array, Array], Array]  # (X_train, y_train, X_test) -> predictions
SEED = 7
GBM_ROUNDS = 200
GBM_PARAMS: dict[str, object] = {
    "objective": "regression", "learning_rate": 0.05, "num_leaves": 15,
    "min_data_in_leaf": 200, "bagging_fraction": 0.8, "bagging_freq": 1,
    "feature_fraction": 0.8, "seed": SEED, "deterministic": True, "force_row_wise": True,
    "num_threads": 1, "verbose": -1,
}  # fmt: skip


@dataclass(frozen=True)
class Fold:
    train: Array  # row indices
    test: Array


def folds(ts: Array, horizon_ns: int, n_blocks: int) -> list[Fold]:
    """Expanding-window folds over ``n_blocks`` equal stretches of time, purging training
    rows whose target (t + horizon) reaches the test block."""
    if n_blocks < 2:
        raise InvalidParameterError("need at least two blocks")
    if ts.size == 0 or np.any(np.diff(ts) < 0):
        raise DataInputError("times must be non-empty and in order")
    edges = np.linspace(ts[0], ts[-1] + 1, n_blocks + 1)
    block = np.searchsorted(edges, ts, side="right") - 1
    out = []
    for b in range(1, n_blocks):
        test = np.flatnonzero(block == b)
        if test.size == 0:
            continue
        start = ts[test[0]]
        train = np.flatnonzero((block < b) & (ts + horizon_ns < start))
        out.append(Fold(train, test))
    return out


def standardise(X_train: Array, X_test: Array) -> tuple[Array, Array]:
    """Z-scores with the training rows' means and deviations (constant columns set to 0)."""
    mu, sd = X_train.mean(axis=0), X_train.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    return (X_train - mu) / sd, (X_test - mu) / sd


def ols(X_train: Array, y_train: Array, X_test: Array) -> Array:
    """Least squares with an intercept."""
    A = np.column_stack([np.ones(len(X_train)), X_train])
    beta, *_ = np.linalg.lstsq(A, y_train, rcond=None)
    out: Array = np.column_stack([np.ones(len(X_test)), X_test]) @ beta
    return out


def logistic_fit(X: Array, up: Array, ridge: float = 1e-6, tol: float = 1e-10,
                 max_iter: int = 100) -> Array:  # fmt: skip
    """Coefficients (intercept first) of P(up) = 1 / (1 + exp(-A b)), by Newton's method."""
    A = np.column_stack([np.ones(len(X)), X])
    b = np.zeros(A.shape[1])
    for _ in range(max_iter):
        p = 1.0 / (1.0 + np.exp(-np.clip(A @ b, -30, 30)))
        g = A.T @ (p - up) + ridge * b
        H = (A * (p * (1 - p))[:, None]).T @ A + ridge * np.eye(A.shape[1])
        step = np.linalg.solve(H, g)
        b -= step
        if np.max(np.abs(step)) < tol:
            return b
    raise DataInputError("logistic regression did not converge")


def logit(X_train: Array, y_train: Array, X_test: Array) -> Array:
    """P(up) - 1/2, fitted on the training rows where the mid moved."""
    moved = y_train != 0
    if moved.sum() < X_train.shape[1] + 2:
        raise DataInputError("too few moves to fit a logistic regression")
    b = logistic_fit(X_train[moved], (y_train[moved] > 0).astype(float))
    z = np.column_stack([np.ones(len(X_test)), X_test]) @ b
    out: Array = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30))) - 0.5
    return out


def gbm(X_train: Array, y_train: Array, X_test: Array) -> Array:
    """LightGBM regression, seeded and single-threaded so it reproduces exactly."""
    booster = lgb.train(GBM_PARAMS, lgb.Dataset(X_train, y_train), num_boost_round=GBM_ROUNDS)
    out: Array = np.asarray(booster.predict(X_test), dtype=float)
    return out


MODELS: dict[str, Model] = {"ols": ols, "logit": logit, "gbm": gbm}


@dataclass(frozen=True)
class Scores:
    r2: float  # nan for direction-only models
    hit: float
    corr: float
    n: int


def score(pred: Array, y: Array, magnitude: bool = True) -> Scores:
    """Out-of-sample scores on rows where both are finite."""
    ok = np.isfinite(pred) & np.isfinite(y)
    p, t = pred[ok], y[ok]
    if t.size < 3:
        raise DataInputError("too few rows to score")
    r2 = float(1 - np.mean((t - p) ** 2) / np.mean(t**2)) if magnitude else float("nan")
    called = (t != 0) & (p != 0)
    hit = float(np.mean(np.sign(p[called]) == np.sign(t[called]))) if called.any() else np.nan
    corr = float(np.corrcoef(p, t)[0, 1]) if np.std(p) > 0 else float("nan")
    return Scores(r2, hit, corr, int(t.size))


def walk_forward(X: Array, y: Array, ts: Array, horizon_ns: int, n_blocks: int,
                 model: Model) -> Array:  # fmt: skip
    """Out-of-sample predictions for every row in a test block (NaN elsewhere): each fold's
    model is fitted on its training rows with a finite target and standardised features."""
    out = np.full(len(y), np.nan)
    for f in folds(ts, horizon_ns, n_blocks):
        tr = f.train[np.isfinite(y[f.train]) & np.all(np.isfinite(X[f.train]), axis=1)]
        te = f.test[np.all(np.isfinite(X[f.test]), axis=1)]
        if tr.size == 0 or te.size == 0:
            continue
        a, b = standardise(X[tr], X[te])
        out[te] = model(a, y[tr], b)
    return out
