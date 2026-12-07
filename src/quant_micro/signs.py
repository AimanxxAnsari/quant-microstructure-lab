"""Trade signs and spreads (H2.1).

Classification rules (each returns +1 buy, -1 sell, 0 undecided per trade):

* tick rule: compare the price with the last trade at a different price (up: buy);
* quote rule: above the prevailing mid is a buy, below a sell, at the mid undecided;
* Lee and Ready (1991): the quote rule, and the tick rule for trades at the mid.

"Prevailing" means the last quote before the trade in message order; with a ``lag``, the last
quote at least ``lag`` ns older, as with older data whose quotes and trades were stamped to the
second. Accuracy is scored against the true aggressor (ITCH names the resting order).

Spreads, in basis points of the mid, for a trade at price P with true sign d and prevailing mid
M (only trades with a known sign):

    effective = 2 d (P - M) / M,   realised(tau) = 2 d (P - M_tau) / M,
    impact(tau) = effective - realised = 2 d (M_tau - M) / M,

M_tau being the mid prevailing tau after the trade. The quoted spread is time-weighted over
the analysed spans (ITCH: market hours).

Sessions (``tape.TapeData``): a trade only ever sees a quote from its own session, a later mid
must lie in the same session's span, and the tick rule starts again after a break.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from quant_micro.errors import DataInputError
from quant_micro.tape import TapeData

Array = np.ndarray


def market_hours(tape: TapeData) -> tuple[Array, Array]:
    """Boolean masks of quotes and trades inside their session's span (ITCH: market hours)."""
    q, t = tape.quotes, tape.trades
    return tape.in_span(q["ts"], q["session"]), tape.in_span(t["ts"], t["session"])


def same_session(tape: TapeData, idx: Array, session: Array) -> Array:
    """``idx`` (quote indices) with -1 wherever the quote is from another session."""
    ok = (idx >= 0) & (tape.quotes["session"][np.maximum(idx, 0)] == session)
    return np.where(ok, idx, -1)


def prevailing(tape: TapeData, lag_ns: int = 0) -> Array:
    """Index of the quote prevailing before each trade (-1 if none), optionally lagged."""
    q_seq, q_ts = tape.quotes["seq"], tape.quotes["ts"]
    t_seq, t_ts = tape.trades["seq"], tape.trades["ts"]
    by_order = np.searchsorted(q_seq, t_seq, side="left") - 1  # quotes from earlier messages
    if lag_ns > 0:
        by_time = np.searchsorted(q_ts, t_ts - lag_ns, side="right") - 1
        by_order = np.minimum(by_order, by_time)
    return same_session(tape, by_order, tape.trades["session"])


def quote_at(tape: TapeData, ts: Array, session: Array) -> Array:
    """Index of the quote prevailing at each time (-1 if none, from another session, or past
    the point where the session's book is known)."""
    idx = np.searchsorted(tape.quotes["ts"], ts, side="right") - 1
    idx = same_session(tape, idx, session)
    return np.where(tape.known(ts, session), idx, -1)


def mids(tape: TapeData, idx: Array) -> Array:
    """Mid of quote ``idx`` (NaN where there is no quote or a side is empty)."""
    bid = tape.quotes["bid"].astype(float)
    ask = tape.quotes["ask"].astype(float)
    m = np.full(idx.shape, np.nan)
    ok = idx >= 0
    b, a = bid[idx[ok]], ask[idx[ok]]
    m[ok] = np.where((b > 0) & (a > 0), (b + a) / 2, np.nan)
    return m


def tick_rule(price: Array, session: Array | None = None) -> Array:
    """+1 after an uptick, -1 after a downtick, carried through zero ticks; 0 until the first
    price change. With ``session``, it starts again (at 0) after each session break."""
    p = np.asarray(price, dtype=float)
    step = np.sign(np.diff(p, prepend=p[:1]))
    new = np.zeros(p.size, bool)
    if session is not None and p.size:
        new[1:] = np.diff(session) != 0
        step[new] = 0
    last = np.zeros_like(step)
    current = 0.0
    for i, s in enumerate(step):  # carry the last non-zero tick forward
        current = 0.0 if new[i] else current
        current = s if s != 0 else current
        last[i] = current
    return last.astype(np.int64)


def quote_rule(price: Array, mid: Array) -> Array:
    out = np.sign(np.asarray(price, dtype=float) - mid)
    return np.where(np.isnan(out), 0, out).astype(np.int64)


def lee_ready(price: Array, mid: Array, session: Array | None = None) -> Array:
    q = quote_rule(price, mid)
    return np.where(q == 0, tick_rule(price, session), q)


@dataclass(frozen=True)
class Accuracy:
    trades: int  # trades with a true sign, in market hours
    decided: float  # share the rule gave a sign to
    correct: float  # share right, among all trades with a true sign
    correct_decided: float  # share right, among those it decided


def accuracy(guess: Array, truth: Array) -> Accuracy:
    known = truth != 0
    g, tr = guess[known], truth[known]
    if tr.size == 0:
        raise DataInputError("no trades with a true sign")
    decided = g != 0
    right = g == tr
    return Accuracy(int(tr.size), float(decided.mean()), float(right.mean()),
                    float(right[decided].mean()) if decided.any() else float("nan"))  # fmt: skip


def durations(tape: TapeData) -> Array:
    """How long each quote stood inside its session's span, ns (0 outside it)."""
    q = tape.quotes
    sp = tape.span_array[q["session"]]
    start = np.maximum(q["ts"], sp[:, 0])
    nxt = np.append(q["ts"][1:], np.iinfo(np.int64).max)
    nxt[:-1] = np.where(q["session"][1:] == q["session"][:-1], nxt[:-1], np.iinfo(np.int64).max)
    end = np.minimum(nxt, sp[:, 1])
    out: Array = np.maximum(end - start, 0)
    return out


def quoted_spread_bps(tape: TapeData) -> float:
    """Time-weighted quoted spread over the spans, bps of the mid (two-sided quotes)."""
    q = tape.quotes
    dur = durations(tape).astype(float)
    bid, ask = q["bid"].astype(float), q["ask"].astype(float)
    ok = (bid > 0) & (ask > 0) & (dur > 0)  # one-sided books have no spread
    spread = 1e4 * (ask[ok] - bid[ok]) / ((ask[ok] + bid[ok]) / 2)
    return float(np.sum(spread * dur[ok]) / np.sum(dur[ok]))


def spreads_bps(tape: TapeData, horizons_ns: tuple[int, ...]) -> dict[str, float]:
    """Mean effective spread, and realised spread and impact at each horizon, in bps, over
    market-hours trades with a true sign (share-weighted means as well as plain)."""
    _, in_hours = market_hours(tape)
    t = tape.trades
    keep = in_hours & (t["sign"] != 0)
    idx = prevailing(tape)[keep]
    m0 = mids(tape, idx)
    p = t["price"][keep].astype(float)
    d = t["sign"][keep].astype(float)
    w = t["shares"][keep].astype(float)
    ok = ~np.isnan(m0)
    eff = 2 * d * (p - m0) / m0 * 1e4
    out = {"effective": float(np.mean(eff[ok])),
           "effective_share_weighted": float(np.average(eff[ok], weights=w[ok]))}  # fmt: skip
    for h in horizons_ns:
        later = quote_at(tape, t["ts"][keep] + h, t["session"][keep])
        mt = mids(tape, later)
        good = ok & ~np.isnan(mt)
        impact = 2 * d[good] * (mt[good] - m0[good]) / m0[good] * 1e4
        out[f"impact_{h}"] = float(np.mean(impact))
        # naive standard error: trades are not independent (a sweep shares one mid path), so
        # this understates the uncertainty, more at long horizons
        out[f"impact_se_{h}"] = float(np.std(impact, ddof=1) / np.sqrt(impact.size))
        out[f"realised_{h}"] = float(np.mean(eff[good] - impact))
    return out
