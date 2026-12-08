"""The microprice (Stoikov 2018).

The state after each change of the best quotes is x = (spread S in ticks, imbalance bucket),
with imbalance I = Qb / (Qb + Qa). The microprice is the mid plus the expected total move of
the mid from that state, P_micro = M + g*(x), estimated from the chain of states:

    Q[x, y]  = P(next state y and the mid does not move | x)
    T[x, y]  = P(next state y and the mid moves | x)
    R[x, k]  = P(the mid moves by k | x),   k in K (ticks)

    G1 = (1 - Q)^-1 R K       expected mid move up to and including the next one
    B  = (1 - Q)^-1 T         where the chain stands just after that move
    g* = G1 + B G1 + B^2 G1 + ...

The data are symmetrised first (each transition also enters mirrored: imbalance I -> 1 - I,
mid move k -> -k), so g*(S, 1 - I) = -g*(S, I) and the sum converges. Following the paper,
only spreads up to ``n_spread`` ticks and mid moves of at most one tick are kept (``Fit``
reports the share kept). All prices here are in ticks of the tape.

Sessions: a transition, the mid's next move and a clock horizon all stay inside one session.

For books whose ticks are tiny against the price (crypto), the tick-based state space drops
almost every move of the mid (``kept_by_move``). ``states_bps`` and ``fit_bps`` instead work in
basis points: the mid as 1e4 log(mid), the spread in bps cut into quantile buckets, and the
expected move taken straight from the data, R K replaced by m(x) = E[move 1{moved} | x], so
moves of any size are kept. The chain, the symmetrising and the series are the same.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from quant_micro.errors import DataInputError, InvalidParameterError
from quant_micro.tape import TapeData

MOVES = np.array([-1.0, -0.5, 0.5, 1.0])  # mid moves kept, ticks
Array = np.ndarray


@dataclass(frozen=True)
class States:
    """One row per two-sided top-of-book change inside its session's span."""

    ts: Array  # ns
    mid: Array  # ticks
    spread: Array  # ticks (integer)
    imbalance: Array  # Qb / (Qb + Qa)
    session: Array

    def same_session_next(self) -> Array:
        """True for each state whose next state is in the same session (last one: False)."""
        out = np.zeros(self.ts.size, bool)
        out[:-1] = self.session[1:] == self.session[:-1]
        return out


def states(tape: TapeData) -> States:
    q = tape.quotes
    ok = (tape.in_span(q["ts"], q["session"]) & (q["bid"] > 0) & (q["ask"] > 0)
          & (q["bid_size"] + q["ask_size"] > 0))  # fmt: skip
    bid, ask = q["bid"][ok].astype(float), q["ask"][ok].astype(float)
    qb, qa = q["bid_size"][ok].astype(float), q["ask_size"][ok].astype(float)
    tick = tape.tick
    return States(q["ts"][ok], (bid + ask) / 2 / tick, np.rint((ask - bid) / tick).astype(int),
                  qb / (qb + qa), q["session"][ok])  # fmt: skip


def bucket(imbalance: Array, n_imb: int) -> Array:
    out: Array = np.minimum((np.asarray(imbalance) * n_imb).astype(int), n_imb - 1)
    return out


@dataclass(frozen=True)
class Fit:
    n_imb: int
    n_spread: int
    g: Array  # (n_spread, n_imb): g*(S, bucket), ticks
    g1: Array  # (n_spread, n_imb): G1, the expected move up to the next mid change
    iterations: int
    transitions: int  # used, before symmetrising
    kept: float  # share of transitions inside the state space

    def adjustment(self, spread: Array, imbalance: Array) -> Array:
        """g*(S, I) in ticks; NaN for spreads outside 1..n_spread."""
        s = np.asarray(spread)
        out = np.full(s.shape, np.nan)
        ok = (s >= 1) & (s <= self.n_spread)
        out[ok] = self.g[s[ok] - 1, bucket(np.asarray(imbalance)[ok], self.n_imb)]
        return out


def _series(g1: Array, B: Array, tol: float, max_iter: int) -> tuple[Array, int]:
    """g* = G1 + B G1 + B^2 G1 + ..., until a term falls below ``tol``."""
    g, term, it = g1.copy(), g1.copy(), 0
    while np.max(np.abs(term)) >= tol:
        it += 1
        if it > max_iter:
            raise DataInputError("the microprice series did not converge")
        term = B @ term
        g += term
    return g, it


def fit_transitions(spread: Array, imb_bucket: Array, dmid: Array, next_spread: Array,
                    next_bucket: Array, n_imb: int, n_spread: int, tol: float = 1e-12,
                    max_iter: int = 10_000) -> Fit:  # fmt: skip
    """Estimate g* from transitions (state, mid move in ticks, next state)."""
    if n_imb < 2 or n_spread < 1:
        raise InvalidParameterError("need n_imb >= 2 and n_spread >= 1")
    dmid = np.asarray(dmid, dtype=float)
    keep = ((spread >= 1) & (spread <= n_spread) & (next_spread >= 1)
            & (next_spread <= n_spread) & (np.abs(dmid) <= 1.0 + 1e-9)
            & np.isclose(np.round(dmid * 2), dmid * 2))  # fmt: skip
    if keep.sum() == 0:
        raise DataInputError("no transitions inside the state space")
    n = n_spread * n_imb
    x = (spread[keep] - 1) * n_imb + imb_bucket[keep]
    y = (next_spread[keep] - 1) * n_imb + next_bucket[keep]
    d = dmid[keep]
    # symmetrise: the mirrored book moves the other way
    x = np.concatenate([x, (spread[keep] - 1) * n_imb + n_imb - 1 - imb_bucket[keep]])
    y = np.concatenate([y, (next_spread[keep] - 1) * n_imb + n_imb - 1 - next_bucket[keep]])
    d = np.concatenate([d, -d])
    moved = d != 0
    total = np.bincount(x, minlength=n).astype(float)
    if np.any(total == 0):
        raise DataInputError("a state was never visited; use fewer buckets")
    Q = np.zeros((n, n))
    T = np.zeros((n, n))
    np.add.at(Q, (x[~moved], y[~moved]), 1.0)
    np.add.at(T, (x[moved], y[moved]), 1.0)
    k = np.searchsorted(MOVES, d[moved])
    R = np.zeros((n, MOVES.size))
    np.add.at(R, (x[moved], k), 1.0)
    Q, T, R = Q / total[:, None], T / total[:, None], R / total[:, None]
    inv = np.linalg.inv(np.eye(n) - Q)
    g1 = inv @ R @ MOVES
    g, it = _series(g1, inv @ T, tol, max_iter)
    return Fit(n_imb, n_spread, g.reshape(n_spread, n_imb), g1.reshape(n_spread, n_imb), it,
               int(keep.sum()), float(keep.mean()))  # fmt: skip


def fit(st: States, sel: Array, n_imb: int = 10, n_spread: int = 2) -> Fit:
    """Fit on consecutive states i -> i + 1 with both inside ``sel`` (a boolean mask) and in
    the same session."""
    i = np.flatnonzero(sel[:-1] & sel[1:] & st.same_session_next()[:-1])
    b = bucket(st.imbalance, n_imb)
    return fit_transitions(st.spread[i], b[i], st.mid[i + 1] - st.mid[i], st.spread[i + 1],
                           b[i + 1], n_imb, n_spread)  # fmt: skip


def _session_last(st: States) -> Array:
    """Time of the last state of each state's session."""
    last = np.flatnonzero(~st.same_session_next())  # the last state of each session
    return st.ts[last[np.searchsorted(last, np.arange(st.ts.size), side="left")]]


def future_mid(st: States, horizon_ns: int) -> Array:
    """Mid prevailing ``horizon_ns`` after each state (NaN past the last state of its
    session)."""
    j = np.searchsorted(st.ts, st.ts + horizon_ns, side="right") - 1
    out = st.mid[j].astype(float)
    out[st.ts + horizon_ns > _session_last(st)] = np.nan
    return out


def next_change(st: States) -> Array:
    """The mid's next non-zero move after each state in the same session, ticks (NaN if
    none)."""
    mid = st.mid
    same = st.same_session_next()[:-1]
    change = np.flatnonzero((np.diff(mid) != 0) & same) + 1  # states where the mid just moved
    j = np.searchsorted(change, np.arange(mid.size), side="right")
    out = np.full(mid.size, np.nan)
    ok = j < change.size
    ok[ok] = st.session[change[j[ok]]] == st.session[ok]
    out[ok] = mid[change[j[ok]]] - mid[ok]
    return out


def r2(adj: Array, realised: Array) -> float:
    """Share of the realised mid change's mean square explained by a predicted adjustment:
    1 - mean((dM - adj)^2) / mean(dM^2); the mid itself (adj = 0) scores 0."""
    ok = np.isfinite(adj) & np.isfinite(realised)
    a, d = adj[ok], realised[ok]
    return float(1 - np.mean((d - a) ** 2) / np.mean(d**2))


def kept_by_move(st: States, n_spread: int = 2) -> tuple[float, float]:
    """Share of same-session transitions inside the state space (spreads 1 to ``n_spread``
    at both ends, mid move of at most one tick), among those where the mid moved and those
    where it did not. A gap between the two means the fit sees a biased sample of moves."""
    i = np.flatnonzero(st.same_session_next()[:-1])
    d = st.mid[i + 1] - st.mid[i]
    ok = ((st.spread[i] >= 1) & (st.spread[i] <= n_spread) & (st.spread[i + 1] >= 1)
          & (st.spread[i + 1] <= n_spread) & (np.abs(d) <= 1.0 + 1e-9))  # fmt: skip
    moved = d != 0
    if not moved.any() or moved.all():
        raise DataInputError("need transitions with and without a mid move")
    return float(ok[moved].mean()), float(ok[~moved].mean())


def states_bps(tape: TapeData) -> States:
    """``states`` in basis points: mid as 1e4 log(mid), spread in bps of the mid (a float)."""
    q = tape.quotes
    ok = (tape.in_span(q["ts"], q["session"]) & (q["bid"] > 0) & (q["ask"] > 0)
          & (q["bid_size"] + q["ask_size"] > 0))  # fmt: skip
    bid, ask = q["bid"][ok].astype(float), q["ask"][ok].astype(float)
    qb, qa = q["bid_size"][ok].astype(float), q["ask_size"][ok].astype(float)
    mid = (bid + ask) / 2
    return States(q["ts"][ok], 1e4 * np.log(mid), 1e4 * (ask - bid) / mid, qb / (qb + qa),
                  q["session"][ok])  # fmt: skip


def spread_edges(spread: Array, n: int, rtol: float = 0.05) -> Array:
    """Upper edges of up to ``n`` spread buckets, at quantiles. Edges within ``rtol`` of the
    one below are merged: a one-tick spread is a slightly different number of bps at every
    price, so a spread that sits at one tick much of the time would otherwise be cut into
    slivers. An edge at the largest spread would leave the top bucket empty, so it goes."""
    if n < 1 or spread.size == 0:
        raise InvalidParameterError("need n >= 1 and some spreads")
    kept: list[float] = []
    for e in np.quantile(spread, np.arange(1, n) / n):
        if e < spread.max() and (not kept or e > kept[-1] * (1 + rtol)):
            kept.append(float(e))
    return np.array(kept)


@dataclass(frozen=True)
class FitBps:
    edges: Array  # upper edges of the spread buckets, bps (the last bucket is open)
    n_imb: int
    g: Array  # (spread buckets, n_imb): g*, bps
    g1: Array
    spread_mean: Array  # mean spread in each bucket, bps
    iterations: int
    transitions: int

    def bucket(self, spread: Array) -> Array:
        out: Array = np.searchsorted(self.edges, spread, side="left")
        return out

    def adjustment(self, spread: Array, imbalance: Array) -> Array:
        """g*(S, I) in bps."""
        out: Array = self.g[self.bucket(spread), bucket(imbalance, self.n_imb)]
        return out


def fit_bps(st: States, sel: Array, n_spread: int = 4, n_imb: int = 10, tol: float = 1e-12,
            max_iter: int = 10_000) -> FitBps:  # fmt: skip
    """The microprice chain on bps states (``states_bps``), fitted on consecutive states in
    ``sel`` and the same session; spread edges from the states in ``sel``."""
    if n_imb < 2:
        raise InvalidParameterError("need n_imb >= 2")
    edges = spread_edges(st.spread[sel], n_spread)
    ns = edges.size + 1
    i = np.flatnonzero(sel[:-1] & sel[1:] & st.same_session_next()[:-1])
    if i.size == 0:
        raise DataInputError("no transitions to fit")
    sb, ib = np.searchsorted(edges, st.spread, side="left"), bucket(st.imbalance, n_imb)
    x0 = sb[i] * n_imb + ib[i]
    y0 = sb[i + 1] * n_imb + ib[i + 1]
    xm = sb[i] * n_imb + n_imb - 1 - ib[i]  # mirrored: imbalance I -> 1 - I, move -> -move
    ym = sb[i + 1] * n_imb + n_imb - 1 - ib[i + 1]
    x, y = np.concatenate([x0, xm]), np.concatenate([y0, ym])
    d = np.concatenate([st.mid[i + 1] - st.mid[i], st.mid[i] - st.mid[i + 1]])
    n = ns * n_imb
    total = np.bincount(x, minlength=n).astype(float)
    if np.any(total == 0):
        raise DataInputError("a state was never visited; use fewer buckets")
    moved = d != 0
    Q, T = np.zeros((n, n)), np.zeros((n, n))
    np.add.at(Q, (x[~moved], y[~moved]), 1.0)
    np.add.at(T, (x[moved], y[moved]), 1.0)
    m = np.bincount(x[moved], weights=d[moved], minlength=n) / total
    inv = np.linalg.inv(np.eye(n) - Q / total[:, None])
    g1 = inv @ m
    g, it = _series(g1, inv @ (T / total[:, None]), tol, max_iter)
    with np.errstate(invalid="ignore"):
        smean = np.array([st.spread[sel][np.searchsorted(edges, st.spread[sel], side="left") == b]
                          .mean() for b in range(ns)])  # fmt: skip
    return FitBps(edges, n_imb, g.reshape(ns, n_imb), g1.reshape(ns, n_imb), smean, it,
                  int(i.size))  # fmt: skip
