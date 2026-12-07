"""Order-flow imbalance (Cont, Kukanov and Stoikov 2014).

Each change n of the best quotes (bid price and size, ask price and size) contributes

    e_n =   1{Pb_n >= Pb_n-1} qb_n - 1{Pb_n <= Pb_n-1} qb_n-1
          - 1{Pa_n <= Pa_n-1} qa_n + 1{Pa_n >= Pa_n-1} qa_n-1,

so a growing bid queue or a rising bid adds, a growing ask queue or a falling ask subtracts.
OFI over an interval is the sum of e_n, and the mid-price change in ticks over the same
interval is close to linear in it, ``dP = beta OFI + noise``, with beta falling with the depth
at the best quotes (roughly 1 / depth).

Trade imbalance (signed traded shares, true signs) over the same intervals is the comparison:
the paper finds OFI explains price changes much better.

Intervals are laid out inside each session's span from its start (ITCH: market hours), so none
straddles a session break, and e_n is zero for the first quote of a session.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from quant_micro.errors import InvalidParameterError
from quant_micro.signs import mids, quote_at
from quant_micro.tape import TapeData

Array = np.ndarray


def contributions(quotes: dict[str, Array]) -> Array:
    """e_n for each quote change n >= 1 (the first quote, and the first of each session, have
    no predecessor: 0)."""
    pb, qb = quotes["bid"].astype(float), quotes["bid_size"].astype(float)
    pa, qa = quotes["ask"].astype(float), quotes["ask_size"].astype(float)
    e = np.zeros(pb.size)
    e[1:] = ((pb[1:] >= pb[:-1]) * qb[1:] - (pb[1:] <= pb[:-1]) * qb[:-1]
             - (pa[1:] <= pa[:-1]) * qa[1:] + (pa[1:] >= pa[:-1]) * qa[:-1])  # fmt: skip
    # a side that was or becomes empty (price 0) carries no meaningful queue
    e[1:] = np.where((pb[1:] > 0) & (pb[:-1] > 0) & (pa[1:] > 0) & (pa[:-1] > 0), e[1:], 0.0)
    if "session" in quotes:
        e[1:] = np.where(np.diff(quotes["session"]) == 0, e[1:], 0.0)
    return e


@dataclass(frozen=True)
class Intervals:
    end_ns: Array  # interval end times
    ofi: Array  # shares
    trade_imbalance: Array  # signed traded shares (true signs)
    dmid_ticks: Array  # mid change over the interval, ticks (NaN if undefined)
    depth: Array  # mean of (bid size + ask size) / 2 over the quote changes in the interval


def grid(tape: TapeData, dt_ns: int) -> tuple[Array, Array, Array]:
    """Interval starts, ends and sessions: whole steps of ``dt_ns`` inside each span, from its
    start; the remainder at the end of a span is left out."""
    if dt_ns <= 0:
        raise InvalidParameterError("dt must be positive")
    starts, sess = [], []
    for s, (a, b) in enumerate(tape.span_array):
        edges = np.arange(a, b + 1, dt_ns)
        starts.append(edges[:-1])
        sess.append(np.full(edges.size - 1, s))
    lo = np.concatenate(starts).astype(np.int64)
    return lo, lo + dt_ns, np.concatenate(sess).astype(np.int64)


def _which(lo: Array, hi: Array, sess: Array, ts: Array, session: Array) -> Array:
    """Interval holding each time in (lo, hi] of its own session, or -1."""
    k = np.searchsorted(hi, ts, side="left")
    kk = np.minimum(k, hi.size - 1)
    ok = (k < hi.size) & (ts > lo[kk]) & (sess[kk] == session)
    return np.where(ok, kk, -1)


def intervals(tape: TapeData, dt_ns: int) -> Intervals:
    """OFI, trade imbalance and mid change on a grid of ``dt_ns`` inside the spans."""
    lo, hi, sess = grid(tape, dt_ns)
    q, t = tape.quotes, tape.trades
    n = lo.size
    e = contributions(q)
    k = _which(lo, hi, sess, q["ts"], q["session"])
    ok = k >= 0
    ofi = np.bincount(k[ok], weights=e[ok], minlength=n)
    depth_sum = np.bincount(k[ok], weights=((q["bid_size"] + q["ask_size"]) / 2)[ok], minlength=n)
    depth_n = np.bincount(k[ok], minlength=n)
    kt = _which(lo, hi, sess, t["ts"], t["session"])
    okt = (kt >= 0) & (t["sign"] != 0)
    ti = np.bincount(kt[okt], weights=(t["sign"] * t["shares"])[okt].astype(float), minlength=n)
    # mids prevailing at each edge: the last quote of the same session at or before it
    m0 = mids(tape, quote_at(tape, lo, sess))
    m1 = mids(tape, quote_at(tape, hi, sess))
    with np.errstate(invalid="ignore", divide="ignore"):
        depth = depth_sum / depth_n
    return Intervals(hi, ofi, ti, (m1 - m0) / tape.tick, depth)


@dataclass(frozen=True)
class LevelIntervals:
    """Multi-level OFI on the same grid as ``intervals``: column m holds level m + 1."""

    end_ns: Array
    ofi: Array  # (intervals, levels): sum of e^m
    depth: Array  # (intervals, levels): mean depth at level m over the events in the interval
    dmid_ticks: Array


def level_intervals(tape: TapeData, bins: dict[str, Array], dt_ns: int,
                    bin_ns: int = 1_000_000_000) -> LevelIntervals:  # fmt: skip
    """Sum per-level bins (``kraken_tape.load_levels``: session, bin, e1.., d1.., n) into the
    interval grid of ``dt_ns``. The bins start at each span's start, so an interval is the
    sum of whole bins; bins past the last whole interval of a span are left out."""
    if dt_ns <= 0 or dt_ns % bin_ns:
        raise InvalidParameterError("intervals must be whole numbers of bins")
    lo, hi, sess = grid(tape, dt_ns)
    n_lev = sum(1 for c in bins if c.startswith("e"))
    first = np.searchsorted(sess, np.arange(len(tape.span_array)), side="left")
    count = np.searchsorted(sess, np.arange(len(tape.span_array)), side="right") - first
    s, j = bins["session"], bins["bin"] // (dt_ns // bin_ns)
    ok = (bins["bin"] >= 0) & (j < count[s])
    k = (first[s] + j)[ok]
    n = lo.size
    ofi = np.column_stack([np.bincount(k, weights=bins[f"e{m}"][ok], minlength=n)
                           for m in range(1, n_lev + 1)])  # fmt: skip
    cnt = np.bincount(k, weights=bins["n"][ok], minlength=n)
    with np.errstate(invalid="ignore", divide="ignore"):
        depth = np.column_stack([np.bincount(k, weights=bins[f"d{m}"][ok], minlength=n) / cnt
                                 for m in range(1, n_lev + 1)])  # fmt: skip
    m0 = mids(tape, quote_at(tape, lo, sess))
    m1 = mids(tape, quote_at(tape, hi, sess))
    return LevelIntervals(hi, ofi, depth, (m1 - m0) / tape.tick)


def integrated(li: LevelIntervals, levels: int) -> Intervals:
    """OFI summed over the best ``levels`` levels with equal weights (Cont, Cucuringu and
    Zhang weight them by a principal component instead), and depth averaged over the same
    levels, as ``Intervals`` so the same window fits apply."""
    if not 1 <= levels <= li.ofi.shape[1]:
        raise InvalidParameterError("levels out of range")
    z = np.zeros(li.end_ns.size)
    return Intervals(li.end_ns, li.ofi[:, :levels].sum(axis=1), z, li.dmid_ticks,
                     li.depth[:, :levels].mean(axis=1))  # fmt: skip


@dataclass(frozen=True)
class Fit:
    beta: float
    beta_se: float
    alpha: float
    r2: float
    n: int


def ols(x: Array, y: Array) -> Fit:
    """y = alpha + beta x by least squares, on the finite pairs; classical standard error."""
    ok = np.isfinite(x) & np.isfinite(y)
    xs, ys = x[ok], y[ok]
    if xs.size < 3 or np.ptp(xs) == 0:
        raise InvalidParameterError("need 3 or more points with varying x")
    xm, ym = xs.mean(), ys.mean()
    sxx = np.sum((xs - xm) ** 2)
    beta = float(np.sum((xs - xm) * (ys - ym)) / sxx)
    alpha = float(ym - beta * xm)
    resid = ys - alpha - beta * xs
    sst = np.sum((ys - ym) ** 2)
    r2 = float(1 - np.sum(resid**2) / sst) if sst > 0 else float("nan")
    se = float(np.sqrt(np.sum(resid**2) / (xs.size - 2) / sxx))
    return Fit(beta, se, alpha, r2, int(xs.size))


def newey_west_lags(n: int) -> int:
    """The usual rule of thumb for the Bartlett window: floor(4 (n / 100)^(2/9))."""
    return int(np.floor(4 * (n / 100) ** (2 / 9)))


def hac_se(x: Array, y: Array, lags: int) -> float:
    """Newey-West standard error of the least-squares slope of y on x (finite pairs, kept in
    their order): residual products up to ``lags`` apart enter with Bartlett weights
    1 - l / (lags + 1), so neighbouring observations that move together widen the error.
    With ``lags = 0`` it is White's heteroskedasticity-robust error."""
    if lags < 0:
        raise InvalidParameterError("lags must be non-negative")
    f = ols(x, y)
    ok = np.isfinite(x) & np.isfinite(y)
    xc = x[ok] - x[ok].mean()
    u = xc * (y[ok] - f.alpha - f.beta * x[ok])
    s = float(np.sum(u * u))
    for lag in range(1, min(lags, u.size - 1) + 1):
        s += 2 * (1 - lag / (lags + 1)) * float(np.sum(u[lag:] * u[:-lag]))
    return float(np.sqrt(max(s, 0.0)) / np.sum(xc**2))


def window_fits(iv: Intervals, open_ns: int, window_ns: int,
                regressor: str = "ofi") -> list[tuple[Fit, float]]:  # fmt: skip
    """One fit per window (e.g. 30 minutes), with the window's mean depth."""
    x = getattr(iv, regressor)
    w = (iv.end_ns - 1 - open_ns) // window_ns
    out = []
    for j in np.unique(w):
        sel = w == j
        try:
            out.append((ols(x[sel], iv.dmid_ticks[sel]), float(np.nanmean(iv.depth[sel]))))
        except InvalidParameterError:
            continue
    return out
