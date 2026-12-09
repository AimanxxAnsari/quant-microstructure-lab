"""Executing a large order (H4.3): schedules, and their cost in the replay and the simulator.

A parent order buys (or sells) X over a horizon T, cut into N equal slices. Cost is the
implementation shortfall against the mid when the order starts, in bps: side (P_avg - M_0) / M_0.

Schedules (``schedule``): Almgren and Chriss (2000) give the holdings that minimise expected
cost plus risk aversion times variance under linear temporary impact,
x(t) = X sinh(kappa (T - t)) / sinh(kappa T); kappa T = 0 is TWAP (equal slices), larger kappa T
trades earlier. The child order of slice k trades x(t_{k-1}) - x(t_k).

Two places to test them:

* the replay (``taker_cost``, ``passive_slices``): the recorded book, which our orders cannot
  move. A market order buys at the ask prevailing then (child orders are assumed no larger
  than the best queue; the study reports how often they are). A passive child rests at the
  best bid through its slice, with a queue model as in ``passive``, and crosses the spread at
  the slice's end if it has not filled. With no impact of our own, trading early is not
  penalised: the replay measures spread and timing, not impact;
* the queue-reactive simulator (``simulate_parent``): our market orders take units from the
  ask queue, emptying it moves the mid as the model says, and our passive orders queue like
  anyone else's. Here a large order pays for its own impact.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from quant_micro.errors import DataInputError, InvalidParameterError
from quant_micro.passive import BID, MODELS, ReplayEngine, Rules, merged_events
from quant_micro.qr import Chain, Model
from quant_micro.signs import quote_at
from quant_micro.tape import TapeData

Array = np.ndarray


def schedule(n: int, kappa_t: float) -> Array:
    """Shares of the parent order traded in each of ``n`` equal slices (they sum to 1)."""
    if n < 1 or kappa_t < 0:
        raise InvalidParameterError("need n >= 1 and kappa T >= 0")
    t = np.linspace(0.0, 1.0, n + 1)
    hold = 1 - t if kappa_t == 0 else np.sinh(kappa_t * (1 - t)) / np.sinh(kappa_t)
    out: Array = -np.diff(hold)
    return out


def taker_cost(tape: TapeData, start: int, slice_ns: int, weights: Array, side: int,
               session: int) -> float:  # fmt: skip
    """Shortfall in bps of a parent order traded with a market order at the start of each
    slice, weighted by ``weights``, in the replay (no impact of our own). NaN if any price
    is missing (past the session's known book)."""
    times = start + slice_ns * np.arange(len(weights))
    s = np.full(times.size, session)
    i = quote_at(tape, np.r_[start, times], np.r_[session, s])
    if np.any(i < 0):
        return float("nan")
    q = tape.quotes
    m0 = (q["bid"][i[0]] + q["ask"][i[0]]) / 2
    px = (q["ask"] if side == BID else q["bid"])[i[1:]].astype(float)
    if m0 <= 0 or np.any(px <= 0):
        return float("nan")
    return float(side * (np.dot(weights, px) - m0) / m0 * 1e4)


@dataclass
class _Slices:
    start: list[int]
    end: list[int]
    price: list[float] = field(default_factory=list)  # execution price of each slice
    passive: list[bool] = field(default_factory=list)  # filled while resting


class SliceEngine(ReplayEngine):
    """The replay with one passive child order per slice, on one side; at a slice's end an
    unfilled child crosses the spread."""

    def __init__(self, tape: TapeData, model: str, orders: dict[str, Array] | None,
                 side: int, starts: Array, slice_ns: int) -> None:  # fmt: skip
        super().__init__(tape, model, Rules(max_inventory=10**12), orders, 0, 2**62)
        self.side = side
        self.sl = _Slices(starts.tolist(), (starts + slice_ns).tolist())
        self.k, self.active = 0, False

    def advance(self, ts: int) -> None:
        """Open and close slices up to ``ts``."""
        while self.k < len(self.sl.start):
            if self.active and ts >= self.sl.end[self.k]:
                other, _ = self.best(-self.side)
                self.sl.price.append(float(other) if other > 0 else np.nan)
                self.sl.passive.append(False)
                self.queue[self.side], self.pending[self.side] = None, None
                self.active, self.k = False, self.k + 1
            elif not self.active and ts >= self.sl.start[self.k]:
                self.active = True
                self.decide(ts)
                return
            else:
                return

    def decide(self, ts: int) -> None:
        price, _ = self.best(self.side)
        q = self.queue[self.side]
        if q is not None and (price - q.price) * self.side > 0:
            self.queue[self.side] = None  # a better price appeared: rejoin there
        if self.active and price > 0 and self.queue[self.side] is None and \
                self.pending[self.side] is None:  # fmt: skip
            self.pending[self.side] = ts

    def fill(self, side: int, ts: int) -> None:
        q = self.queue[side]
        assert q is not None and side == self.side and self.active
        self.sl.price.append(float(q.price))
        self.sl.passive.append(True)
        self.queue[side], self.pending[side] = None, None
        self.active, self.k = False, self.k + 1

    def run_slices(self, events: Array) -> _Slices:
        ts_of = {0: self.t_cols["ts"], 2: self.q_cols["ts"]}
        if self.o_cols is not None:
            ts_of[1] = self.o_cols["ts"]
        handlers = {0: self.on_trade, 1: self.on_order, 2: self.on_quote}
        for kind, i in events.tolist():
            ts = ts_of[kind][i]
            self.advance(ts)
            self.fire(ts)
            handlers[kind](i)
        return self.sl


def passive_slices(tape: TapeData, model: str, side: int, starts: Array, slice_ns: int,
                   orders: dict[str, Array] | None = None) -> tuple[Array, Array]:  # fmt: skip
    """Execution price and whether filled passively, for a child order resting through each
    slice starting at ``starts`` (in time order, not overlapping); NaN where a slice never
    ended within the data."""
    if model not in MODELS or (model == "exact" and orders is None):
        raise InvalidParameterError(f"queue model {model!r} unusable here")
    if np.any(np.diff(starts) < slice_ns):
        raise InvalidParameterError("slices must not overlap")
    sl = SliceEngine(tape, model, orders, side, starts, slice_ns).run_slices(
        merged_events(tape, orders)
    )
    n = len(starts)
    price = np.full(n, np.nan)
    passive = np.zeros(n, bool)
    price[: len(sl.price)] = sl.price
    passive[: len(sl.passive)] = sl.passive
    return price, passive


@dataclass
class _Book:
    """The simulator's state during a parent order, prices in ticks (bid = mid - 1/2)."""

    chain: Chain
    bid: int  # units of others at the best bid
    ask: int
    mid: float = 0.0
    ours: int = 0  # our resting units at the bid
    ahead: int = 0  # others' units ahead of ours
    paid: float = 0.0  # ticks paid in total
    done: int = 0  # units bought
    passive: int = 0  # units bought passively

    def deplete(self, side: int) -> None:
        """A side has emptied: the mid moves its way with probability theta, else refills."""
        m = self.chain.m
        if self.chain.rng.random() < m.theta:
            self.mid += -1.0 if side == 0 else 1.0  # one tick
            own, other = self.chain.restart_moved()
            if side == 0:
                self.bid, self.ask = own, other
            else:
                self.ask, self.bid = own, other
            if self.ours:  # our bid is no longer the best: rejoin at the back of the new one
                self.ahead = self.bid
        elif side == 0:
            self.bid = self.chain.refill()
        else:
            self.ask = self.chain.refill()

    def buy_now(self, units: int) -> None:
        """A market order taking ``units`` from the ask, walking up as levels empty."""
        while units > 0:
            take = min(units, self.ask)
            self.paid += take * (self.mid + 0.5)
            self.done += take
            self.ask -= take
            units -= take
            if self.ask == 0:
                self.deplete(1)

    def step(self) -> float:
        """One event of the market; returns the time it took."""
        r = np.concatenate([self.chain.rates(max(self.bid + self.ours, 1)),
                            self.chain.rates(self.ask)])  # fmt: skip
        total = float(r.sum())
        if total <= 0:
            raise DataInputError("all rates are zero at this state")
        dt = float(self.chain.rng.exponential(1 / total))
        side, kind = divmod(self.chain.pick(r), 3)
        if side == 1:
            self.ask += 1 if kind == 0 else -1
            if self.ask == 0:
                self.deplete(1)
        elif kind == 0:
            self.bid += 1  # behind us
        elif kind == 2 and self.ours and self.ahead == 0:
            self.ours -= 1  # a sell reaches our order
            self.paid += self.mid - 0.5
            self.done += 1
            self.passive += 1
        elif self.bid > 0:
            if kind == 2 or self.chain.rng.random() < self.ahead / self.bid:
                self.ahead = max(self.ahead - 1, 0)
            self.bid -= 1
            if self.bid == 0 and self.ours == 0:
                self.deplete(0)
        return dt


def simulate_parent(model: Model, units: int, n_slices: int, horizon_s: float, kappa_t: float,
                    passive: bool, parents: int, seed: int = 7,
                    warmup_s: float = 60.0) -> tuple[Array, Array]:  # fmt: skip
    """Shortfall (ticks against the starting mid) and share filled passively of ``parents``
    buy orders of ``units`` units in the simulator. Taker: a market order at each slice's start
    for its share of the schedule. Passive: the slice's share rests at the best bid and the
    rest crosses at the slice's end. Each parent starts after ``warmup_s`` of market time."""
    if units < 1 or n_slices < 1 or horizon_s <= 0 or parents < 1:
        raise InvalidParameterError("need units, slices, horizon and parents above zero")
    w = schedule(n_slices, kappa_t)
    child = np.floor(w * units).astype(int)
    child[np.argsort(-(w * units - child))[: units - child.sum()]] += 1  # largest remainders
    chain = Chain(model, seed)
    cost, share = np.empty(parents), np.empty(parents)
    for p in range(parents):
        bid, ask = chain.restart_moved()
        b = _Book(chain, bid, ask)
        t = 0.0
        while t < warmup_s:
            t += b.step()
        b.mid, b.paid, b.done, b.passive = 0.0, 0.0, 0, 0
        for k in range(n_slices):
            end = t + horizon_s / n_slices
            if passive:
                b.ours, b.ahead = int(child[k]), b.bid
                while t < end and b.ours:
                    t += b.step()
                left, b.ours = b.ours, 0
                b.buy_now(left)
            else:
                b.buy_now(int(child[k]))
            while t < end:
                t += b.step()
        cost[p] = b.paid / b.done  # against the starting mid, 0
        share[p] = b.passive / b.done
    return cost, share
