"""A taker backtest of a short-horizon prediction (H3.3).

At a signal time t with predicted move ``pred`` (bps) over horizon h, if |pred| exceeds a
threshold, the strategy crosses the spread ``latency`` after t (buys at the ask or sells at the
bid prevailing then) and crosses back h later (sells at the bid or buys at the ask). Trades do
not overlap: a signal is taken only once the last trade has closed. A trade whose entry or exit
falls past the point where the session's book is known is skipped (never crossing a session
break).

Gross P&L per round trip, in bps of the mid at entry, includes paying the spread both ways
(no fees): d (P_exit - P_entry) / M_entry, with d = +1 for a buy. Fees are charged per side as a
share of the price, so a round trip nets gross - 2 fee, and the break-even fee per side is half
the mean gross. Exchange fees per share (Nasdaq) convert to bps at each trade's price.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from quant_micro.errors import InvalidParameterError
from quant_micro.signs import quote_at
from quant_micro.tape import TapeData

Array = np.ndarray


@dataclass(frozen=True)
class Trades:
    signal_ts: Array  # time of the signal, ns
    direction: Array  # +1 buy, -1 sell
    gross_bps: Array  # after paying the spread both ways, before fees
    mid_bps: Array  # the mid's move in the trade's direction, entry to exit (no spread)
    price: Array  # mid at entry, in currency

    @property
    def n(self) -> int:
        return int(self.signal_ts.size)

    def breakeven_fee_bps(self) -> float:
        """The fee per side at which the mean round trip nets zero (NaN with no trades)."""
        return float(np.mean(self.gross_bps) / 2) if self.n else float("nan")

    def net_bps(self, fee_bps: float) -> float:
        """Mean net P&L per round trip at a fee per side, bps."""
        return float(np.mean(self.gross_bps) - 2 * fee_bps) if self.n else float("nan")


def taker_trades(tape: TapeData, ts: Array, session: Array, pred: Array, horizon_ns: int,
                 latency_ns: int, threshold_bps: float) -> Trades:  # fmt: skip
    """The round trips the rule takes (see the module notes). ``ts`` in time order."""
    if horizon_ns <= 0 or latency_ns < 0 or threshold_bps < 0:
        raise InvalidParameterError("need a positive horizon and non-negative latency, threshold")
    q = tape.quotes
    cand = np.flatnonzero(np.isfinite(pred) & (np.abs(pred) > threshold_bps))
    enter_t, exit_t = ts + latency_ns, ts + latency_ns + horizon_ns
    i_in = quote_at(tape, enter_t[cand], session[cand])
    i_out = quote_at(tape, exit_t[cand], session[cand])
    bid, ask = q["bid"].astype(float), q["ask"].astype(float)
    ok = (i_in >= 0) & (i_out >= 0)
    ok[ok] &= (
        (bid[i_in[ok]] > 0) & (ask[i_in[ok]] > 0) & (bid[i_out[ok]] > 0) & (ask[i_out[ok]] > 0)
    )
    cand, i_in, i_out = cand[ok], i_in[ok], i_out[ok]
    take = np.zeros(cand.size, bool)
    free = np.iinfo(np.int64).min
    for k, r in enumerate(cand):  # one trade at a time
        if ts[r] >= free:
            take[k] = True
            free = exit_t[r]
    cand, i_in, i_out = cand[take], i_in[take], i_out[take]
    d = np.sign(pred[cand])
    m_in = (bid[i_in] + ask[i_in]) / 2
    m_out = (bid[i_out] + ask[i_out]) / 2
    p_in = np.where(d > 0, ask[i_in], bid[i_in])
    p_out = np.where(d > 0, bid[i_out], ask[i_out])
    gross = 1e4 * d * (p_out - p_in) / m_in
    mid = 1e4 * d * (m_out - m_in) / m_in
    return Trades(ts[cand], d, gross, mid, m_in * tape.price_scale)


def per_share_fee_bps(fee_per_share: float, price: Array) -> float:
    """A fee in currency per share as bps of the price, averaged over trades."""
    if fee_per_share < 0:
        raise InvalidParameterError("fees must be non-negative")
    return float(np.mean(1e4 * fee_per_share / price)) if price.size else float("nan")
