"""Intraday patterns (H2.6): statistics per time-of-day bucket over market hours.

Quote-based statistics are time-weighted by sampling the prevailing quote on a fine grid
(``grid_ns``, 1 s by default), which spreads each quote's life across the buckets it spans:

* quoted spread, bps of the mid (two-sided quotes only);
* depth at the best quotes, (bid size + ask size) / 2, shares;
* realised volatility from mid returns over ``ret_ns`` (10 s), bps over the bucket.

Trade statistics count every execution in the bucket, hidden ones included: shares traded and
the number of executions.

``hourly`` does the same by hour of day (UTC) for a market that never closes, pooling the days
of a recording with breaks: only time inside the session spans counts, so volume, executions
and variance are per hour of data actually covered, and no return spans a break.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from quant_micro.errors import DataInputError, InvalidParameterError
from quant_micro.signs import mids, quote_at
from quant_micro.tape import TapeData

Array = np.ndarray


@dataclass(frozen=True)
class Profile:
    start_ns: Array  # bucket starts, ns since midnight
    spread_bps: Array
    depth: Array
    volume: Array
    executions: Array
    vol_bps: Array


def _prevailing(tape: TapeData, grid: Array) -> tuple[Array, Array, Array, Array]:
    q = tape.quotes
    i = np.searchsorted(q["ts"], grid, side="right") - 1
    j = np.maximum(i, 0)
    has = i >= 0
    pick = [np.where(has, q[c][j], 0).astype(float) for c in ("bid", "ask", "bid_size", "ask_size")]
    return pick[0], pick[1], pick[2], pick[3]


def profile(tape: TapeData, bucket_ns: int, grid_ns: int = 1_000_000_000,
            ret_ns: int = 10_000_000_000) -> Profile:  # fmt: skip
    if grid_ns <= 0 or ret_ns <= 0:
        raise InvalidParameterError("grid and return steps must be positive")
    # the exchange stamps the open and close a few microseconds after the round time
    open_ns = int(round(tape.open_ns / grid_ns)) * grid_ns
    close_ns = int(round(tape.close_ns / grid_ns)) * grid_ns
    span = close_ns - open_ns
    if bucket_ns <= 0 or span % bucket_ns or bucket_ns % grid_ns or bucket_ns % ret_ns:
        raise InvalidParameterError("buckets must divide market hours and be whole grid steps")
    n = span // bucket_ns
    starts = open_ns + bucket_ns * np.arange(n)
    # quote statistics on the fine grid (grid point t stands for the quote over [t, t + grid))
    grid = np.arange(open_ns, close_ns, grid_ns)
    k = (grid - open_ns) // bucket_ns
    bid, ask, qb, qa = _prevailing(tape, grid)
    two = (bid > 0) & (ask > 0)
    spread = np.where(two, 1e4 * (ask - bid) / np.where(two, (ask + bid) / 2, 1.0), 0.0)
    cnt = np.bincount(k[two], minlength=n).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        spread_b = np.bincount(k[two], weights=spread[two], minlength=n) / cnt
        depth_b = np.bincount(k[two], weights=((qb + qa) / 2)[two], minlength=n) / cnt
    # volatility from mid returns over ret_ns, assigned to the bucket where they end
    rg = np.arange(open_ns, close_ns + 1, ret_ns)
    b2, a2, _, _ = _prevailing(tape, rg)
    mid = np.where((b2 > 0) & (a2 > 0), (b2 + a2) / 2, np.nan)
    r = np.diff(np.log(mid))
    kr = (rg[1:] - 1 - open_ns) // bucket_ns
    ok = np.isfinite(r)
    vol_b = 1e4 * np.sqrt(np.bincount(kr[ok], weights=r[ok] ** 2, minlength=n))
    # trades
    t = tape.trades
    kt = (t["ts"] - open_ns) // bucket_ns
    okt = (t["ts"] >= open_ns) & (t["ts"] < close_ns)
    volume = np.bincount(kt[okt], weights=t["shares"][okt].astype(float), minlength=n)
    execs = np.bincount(kt[okt], minlength=n).astype(float)
    return Profile(starts, spread_b, depth_b, volume, execs, vol_b)


def shape(x: Array, edge: int = 1) -> tuple[float, float]:
    """First and last ``edge`` buckets as multiples of the median of the buckets between."""
    x = np.asarray(x, float)
    if x.size <= 2 * edge:
        raise InvalidParameterError("need more buckets than the two edges")
    mid = float(np.median(x[edge:-edge]))
    return float(np.mean(x[:edge]) / mid), float(np.mean(x[-edge:]) / mid)


HOUR_NS = 3_600_000_000_000
DAY_NS = 24 * HOUR_NS


@dataclass(frozen=True)
class HourProfile:
    hour: Array  # bucket of the day (0 to 23 for hours)
    covered_hours: Array  # data inside the spans, per bucket, in buckets' worth
    spread_bps: Array  # time-weighted
    depth: Array  # time-weighted (bid size + ask size) / 2
    volume: Array  # per bucket of data covered
    executions: Array  # per bucket of data covered
    vol_bps: Array  # sqrt of the mean variance per bucket of data covered


def _span_grid(tape: TapeData, step: int) -> tuple[Array, Array]:
    """Grid points on multiples of ``step`` inside each span, and their sessions."""
    pts, ses = [], []
    for s, (a, b) in enumerate(tape.span_array):
        g = np.arange(-(-a // step) * step, b, step)
        pts.append(g)
        ses.append(np.full(g.size, s))
    return np.concatenate(pts).astype(np.int64), np.concatenate(ses).astype(np.int64)


def hourly(tape: TapeData, grid_ns: int = 1_000_000_000, ret_ns: int = 10_000_000_000,
           bucket_ns: int = HOUR_NS, day_ns: int = DAY_NS) -> HourProfile:  # fmt: skip
    """Statistics by bucket of the day (hours of the UTC day by default), over the spans."""
    if min(grid_ns, ret_ns, bucket_ns) <= 0 or day_ns % bucket_ns or bucket_ns % ret_ns:
        raise InvalidParameterError("buckets must divide the day into whole return steps")
    n = day_ns // bucket_ns
    grid, ses = _span_grid(tape, grid_ns)
    if grid.size == 0:
        raise DataInputError("no time inside the spans")
    k = (grid % day_ns) // bucket_ns
    q = tape.quotes
    i = quote_at(tape, grid, ses)
    j = np.maximum(i, 0)
    two = (i >= 0) & (q["bid"][j] > 0) & (q["ask"][j] > 0)
    bid, ask = q["bid"][j].astype(float), q["ask"][j].astype(float)
    spread = np.where(two, 1e4 * (ask - bid) / np.where(two, (ask + bid) / 2, 1.0), 0.0)
    depth = (q["bid_size"][j] + q["ask_size"][j]) / 2
    cnt = np.bincount(k[two], minlength=n).astype(float)
    covered = np.bincount(k, minlength=n) * grid_ns / bucket_ns
    with np.errstate(invalid="ignore", divide="ignore"):
        spread_b = np.bincount(k[two], weights=spread[two], minlength=n) / cnt
        depth_b = np.bincount(k[two], weights=depth[two], minlength=n) / cnt
    # trades inside the spans, per bucket of data covered
    t = tape.trades
    okt = tape.in_span(t["ts"], t["session"])
    kt = (t["ts"][okt] % day_ns) // bucket_ns
    with np.errstate(invalid="ignore", divide="ignore"):
        volume = np.bincount(kt, weights=t["shares"][okt].astype(float), minlength=n) / covered
        execs = np.bincount(kt, minlength=n) / covered
    return HourProfile(np.arange(n), covered, spread_b, depth_b, volume, execs,
                       _hour_vol(tape, ret_ns, bucket_ns, day_ns, n))  # fmt: skip


def _hour_vol(tape: TapeData, ret_ns: int, bucket_ns: int, day_ns: int, n: int) -> Array:
    """Mid returns over ``ret_ns`` with both ends in one span, assigned to the bucket where
    they end; the root of their mean variance per bucket of returns covered, in bps."""
    rg, ses = _span_grid(tape, ret_ns)
    logm = np.log(mids(tape, quote_at(tape, rg, ses)))
    r = np.diff(logm)
    ok = (np.diff(ses) == 0) & np.isfinite(r)
    kr = ((rg[1:] - 1) % day_ns) // bucket_ns
    var = np.bincount(kr[ok], weights=r[ok] ** 2, minlength=n)
    per = np.bincount(kr[ok], minlength=n) * ret_ns / bucket_ns
    with np.errstate(invalid="ignore", divide="ignore"):
        out: Array = 1e4 * np.sqrt(var / per)
    return out
