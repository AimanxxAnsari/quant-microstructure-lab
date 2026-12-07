"""Price impact of market orders (H2.4), in trade time.

A market order that sweeps several resting orders shows in ITCH as several executions with
the same timestamp and side; ``orders`` merges them back into one order with its total
volume. Hidden-order executions have no usable side and are left out. With the order signs
eps_n (+1 buy, -1 sell) and m_n the mid just before order n (ticks):

    response   R(l) = Cov(eps_n, m_{n+l} - m_n)            (Bouchaud, Gefen, Potters, Wyart 2004)
    sign ACF   C(l) = E[eps_n eps_{n+l}] - E[eps]^2       (long memory: C ~ l^-gamma, gamma < 1)
    size       R(1 | v): the one-order response by volume bucket, ~ v^psi with psi well below 1

Anonymous data cannot link orders into metaorders, so the square-root law for metaorders is
not tested here.

Sessions: an order and the one l orders later must be in the same session, for R, C and the
size buckets alike. ``unit="bps"`` measures the mid as 1e4 log(mid) instead of in ticks, for
comparing assets whose ticks differ in size.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from quant_micro import signs
from quant_micro.errors import DataInputError, InvalidParameterError
from quant_micro.ofi import Fit, ols
from quant_micro.tape import TapeData

Array = np.ndarray


@dataclass(frozen=True)
class Orders:
    ts: Array  # ns
    sign: Array  # +1 buyer-initiated, -1 seller-initiated
    volume: Array  # shares (or coins)
    mid: Array  # mid just before the order, ticks or 1e4 log(mid) (NaN if a side was empty)
    executions: int  # executions merged into these orders
    session: Array

    def pairs(self, lag: int) -> Array:
        """True for each order whose order ``lag`` later is in the same session."""
        out: Array = self.session[:-lag] == self.session[lag:]
        return out


def merge(ts: Array, sign: Array, volume: Array,
          session: Array | None = None) -> tuple[Array, Array]:  # fmt: skip
    """Start index of each order, and its total volume: consecutive executions with the same
    timestamp, sign (and session) belong to one order."""
    new = np.ones(ts.size, bool)
    new[1:] = (ts[1:] != ts[:-1]) | (sign[1:] != sign[:-1])
    if session is not None:
        new[1:] |= session[1:] != session[:-1]
    start = np.flatnonzero(new)
    return start, np.add.reduceat(volume, start) if ts.size else volume[:0]


def orders(tape: TapeData, unit: Literal["ticks", "bps"] = "ticks") -> Orders:
    """Market orders inside the spans (ITCH: market hours) with a true sign, in message
    order."""
    _, hours = signs.market_hours(tape)
    keep = hours & (tape.trades["sign"] != 0)
    m = signs.mids(tape, signs.prevailing(tape))
    mid_all = m / tape.tick if unit == "ticks" else 1e4 * np.log(m)
    ts, sg, ss = tape.trades["ts"][keep], tape.trades["sign"][keep], tape.trades["session"][keep]
    start, vol = merge(ts, sg, tape.trades["shares"][keep], ss)
    return Orders(ts[start], sg[start].astype(float), vol.astype(float), mid_all[keep][start],
                  int(keep.sum()), ss[start])  # fmt: skip


def response(o: Orders, lags: Array) -> tuple[Array, Array]:
    """R(l) as a covariance, E[eps dm] - E[eps] E[dm], so a day's drift combined with more buys
    than sells does not leak in; and a rough standard error, std(eps dm) sqrt(l / N): windows
    of l orders overlap, so about N / l of them are independent."""
    r, se = np.empty(len(lags)), np.empty(len(lags))
    for i, lag in enumerate(lags):
        if lag < 1 or lag >= o.sign.size:
            raise InvalidParameterError("lags must lie in 1 .. number of orders - 1")
        e, dm = o.sign[:-lag], o.mid[lag:] - o.mid[:-lag]
        ok = np.isfinite(dm) & o.pairs(lag)
        e, dm = e[ok], dm[ok]
        if e.size < 2:
            raise DataInputError(f"fewer than 2 order pairs at lag {lag}")
        r[i] = np.mean(e * dm) - np.mean(e) * np.mean(dm)
        se[i] = np.std(e * dm, ddof=1) * np.sqrt(lag / e.size)
    return r, se


def sign_acf(o: Orders, lags: Array) -> Array:
    s = o.sign - o.sign.mean()
    var = float(np.mean(s**2))
    if var == 0:
        raise DataInputError("all orders have the same sign")
    return np.array([np.mean((s[:-lag] * s[lag:])[o.pairs(lag)]) / var for lag in lags])


@dataclass(frozen=True)
class SizeBuckets:
    volume: Array  # mean volume in each bucket, shares
    response: Array  # mean one-order response, ticks
    se: Array  # its standard error
    count: Array


def by_size(o: Orders, n_buckets: int = 10) -> SizeBuckets:
    """One-order response R(1 | v) in volume quantile buckets (ties kept together)."""
    r = o.sign[:-1] * (o.mid[1:] - o.mid[:-1])
    v = o.volume[:-1]
    ok = np.isfinite(r) & o.pairs(1)
    r, v = r[ok], v[ok]
    edges = np.unique(np.quantile(v, np.linspace(0, 1, n_buckets + 1)))
    k = np.clip(np.searchsorted(edges, v, side="right") - 1, 0, edges.size - 2)
    vols, resp, se, cnt = [], [], [], []
    for j in range(edges.size - 1):
        sel = k == j
        if sel.sum() < 2:
            continue
        vols.append(v[sel].mean())
        resp.append(r[sel].mean())
        se.append(r[sel].std(ddof=1) / np.sqrt(sel.sum()))
        cnt.append(int(sel.sum()))
    return SizeBuckets(np.array(vols), np.array(resp), np.array(se), np.array(cnt))


def power_fit(x: Array, y: Array) -> Fit:
    """log y = a + b log x on the positive pairs; b is the exponent."""
    ok = (x > 0) & (y > 0)
    if ok.sum() < 3:
        raise DataInputError("need 3 or more positive points for a power-law fit")
    return ols(np.log(x[ok]), np.log(y[ok]))
