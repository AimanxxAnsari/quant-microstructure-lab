"""A queue-reactive order-book model (Huang, Lehalle and Rosenbaum 2015), H4.2.

For a book whose spread is one tick, the state is the size of the best bid and best ask
queues in units of the average event size (AES), q = ceil(size / AES). On each side, limit
orders (q + 1), cancels (q - 1) and market orders (q - 1) arrive at rates that depend only on
that queue's size, lambda^L(q), lambda^C(q), lambda^M(q) (the paper's Model I). When a queue
empties, the mid moves one tick that way with probability theta; then both queues start again
from sizes seen in the data right after such a move. Otherwise the empty level refills, its new
size again drawn from the data. Sizes at or above ``k_max`` units share one rate.

Estimation (``events``, ``fit``) uses only the stretches where the spread is one tick, from a
tape of totals per price (both sources): between consecutive quote rows of one session, a rise
of a best queue at the same price is a limit order, a fall is a market order as far as trades
at that price explain it and a cancel for the rest; a queue that empties with the price moving
away is a depletion, attributed to market orders if trades covered it. Rates are counts over
the time spent at each size, pooled over the bid and the ask (the model is symmetric).
Theta and the restart sizes come from the next one-tick row after each depletion.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from quant_micro.errors import DataInputError, InvalidParameterError
from quant_micro.tape import TapeData

Array = np.ndarray
KINDS = ("limit", "cancel", "market")


@dataclass
class Events:
    """Raw events at the best queues during one-tick stretches (sizes in shares or coins)."""

    size: list[float] = field(default_factory=list)  # event size
    queue: list[float] = field(default_factory=list)  # queue size before the event
    kind: list[int] = field(default_factory=list)  # 0 limit, 1 cancel, 2 market
    dwell: list[tuple[float, float]] = field(default_factory=list)  # (queue size, seconds)
    moved: list[tuple[float, float]] = field(default_factory=list)  # (own, other) after a move
    refilled: list[float] = field(default_factory=list)  # own size after a refill
    reversals: list[int] = field(default_factory=list)  # 1 if a mid move reverses the last
    signs: list[int] = field(default_factory=list)  # market event signs, one-tick stretches
    one_tick_seconds: float = 0.0
    seconds: float = 0.0

    def add(self, size: float, queue: float, kind: int) -> None:
        self.size.append(size)
        self.queue.append(queue)
        self.kind.append(kind)


def _side(ev: Events, prev: tuple[int, float], cur: tuple[int, float], traded: float,
          better: int) -> bool:  # fmt: skip
    """One side's change between two rows; True if its queue emptied (the price moved away).
    ``better`` is +1 for the bid (a higher price is better), -1 for the ask."""
    (p0, q0), (p1, q1) = prev, cur
    if p1 == p0:
        d = q1 - q0
        if d > 0:
            ev.add(d, q0, 0)
        elif d < 0:
            m = min(-d, traded)
            if m > 0:
                ev.add(m, q0, 2)
            if -d - m > 0:
                ev.add(-d - m, q0, 1)
        return False
    if (p1 - p0) * better < 0:  # the best price retreated: the queue emptied
        ev.add(q0, q0, 2 if traded >= q0 else 1)
        return True
    return False


def _trades_between(t: dict[str, list[float]], j: int, lo: int, hi: int, bid: int, ask: int,
                    ev: Events) -> tuple[int, float, float]:  # fmt: skip
    """Advance the trade pointer past seq ``hi``; sizes traded at the bid and at the ask by
    trades in (lo, hi]."""
    at_bid = at_ask = 0.0
    seq, n = t["seq"], len(t["seq"])
    while j < n and seq[j] <= hi:
        if seq[j] > lo:
            if t["sign"][j] < 0 and t["price"][j] == bid:
                at_bid += t["shares"][j]
            elif t["sign"][j] > 0 and t["price"][j] == ask:
                at_ask += t["shares"][j]
        j += 1
    return j, at_bid, at_ask


def events(tape: TapeData) -> Events:
    """Events at the best queues during one-tick stretches (see the module notes)."""
    q = {c: tape.quotes[c].tolist() for c in ("seq", "ts", "bid", "bid_size", "ask", "ask_size",
                                              "session")}  # fmt: skip
    t = {c: tape.trades[c].tolist() for c in ("seq", "price", "shares", "sign")}
    ok = tape.in_span(tape.quotes["ts"], tape.quotes["session"]).tolist()
    tick, ev, j = tape.tick, Events(), 0
    pending: list[tuple[int, float]] = []  # depletions awaiting the next one-tick row
    last_mid, last_move = None, 0
    for i in range(1, len(q["seq"])):
        b0, b1, a0, a1 = q["bid"][i - 1], q["bid"][i], q["ask"][i - 1], q["ask"][i]
        j, tb, ta = _trades_between(t, j, q["seq"][i - 1], q["seq"][i], b0, a0, ev)
        if not (ok[i] and ok[i - 1] and q["session"][i] == q["session"][i - 1]):
            pending, last_mid, last_move = [], None, 0
            continue
        dt = (q["ts"][i] - q["ts"][i - 1]) / 1e9
        ev.seconds += dt
        if b0 > 0 and a0 > 0 and a0 - b0 == tick:
            ev.one_tick_seconds += dt
            ev.dwell += [(q["bid_size"][i - 1], dt), (q["ask_size"][i - 1], dt)]
            mid0 = (a0 + b0) / 2
            # one market event per side per book update, as the model counts them (a sweep
            # of several resting orders is one event)
            if tb > 0:
                ev.signs.append(-1)
            if ta > 0:
                ev.signs.append(1)
            if _side(ev, (b0, q["bid_size"][i - 1]), (b1, q["bid_size"][i]), tb, 1):
                pending.append((1, mid0))
            if _side(ev, (a0, q["ask_size"][i - 1]), (a1, q["ask_size"][i]), ta, -1):
                pending.append((-1, mid0))
        if b1 > 0 and a1 > 0 and a1 - b1 == tick:
            mid = (a1 + b1) / 2
            _resolve(ev, pending, mid, q["bid_size"][i], q["ask_size"][i])
            pending = []
            if last_mid is not None and mid != last_mid:
                move = 1 if mid > last_mid else -1
                if last_move:
                    ev.reversals.append(int(move != last_move))
                last_move = move
            last_mid = mid
    return ev


def _resolve(ev: Events, pending: list[tuple[int, float]], mid: float, bid_size: float,
             ask_size: float) -> None:  # fmt: skip
    """Each depletion's outcome at the next one-tick row: a move of the mid its way, or a
    refill at the same mid; with the sizes the queues restart from."""
    for side, mid0 in pending:
        own, other = (bid_size, ask_size) if side == 1 else (ask_size, bid_size)
        if (mid - mid0) * side < 0:  # a bid depletion moved the mid down, an ask one up
            ev.moved.append((own, other))
        else:
            ev.refilled.append(own)


@dataclass(frozen=True)
class Model:
    aes: float  # average event size, shares or coins
    k_max: int  # sizes at or above this many units share one rate
    rates: Array  # (3, k_max + 1): limit, cancel, market per second at size n (index 0 unused)
    theta: float  # probability that a depletion moves the mid
    moved: Array  # (m, 2) restart sizes after a move, units: own side, other side
    refilled: Array  # restart sizes after a refill, units
    stationary: Array  # (k_max + 1,) share of time at each size, data

    def units(self, size: Array) -> Array:
        return _units(size, self.aes, self.k_max)


def _units(size: Array, aes: float, k_max: int) -> Array:
    """Sizes in whole units of the AES, from 1 to ``k_max``."""
    out: Array = np.clip(np.ceil(np.asarray(size, float) / aes), 1, k_max).astype(int)
    return out


def fit(ev: Events, k_max: int = 30) -> Model:
    """Rates by queue size, theta and the restart sizes from ``events``."""
    if k_max < 2:
        raise InvalidParameterError("k_max must be at least 2")
    if not ev.size or not ev.dwell or not (ev.moved or ev.refilled):
        raise DataInputError("no events, time or depletions in one-tick stretches")
    aes = float(np.mean(ev.size))
    n_ev = _units(np.array(ev.queue), aes, k_max)
    dw = np.array(ev.dwell)
    n_dw = _units(dw[:, 0], aes, k_max)
    time = np.bincount(n_dw, weights=dw[:, 1], minlength=k_max + 1)
    counts = np.zeros((3, k_max + 1))
    np.add.at(counts, (np.array(ev.kind), n_ev), 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        rates = np.where(time > 0, counts / time, 0.0)
    rates[:, 0] = 0.0
    moved = (_units(np.array(ev.moved).reshape(-1, 2), aes, k_max) if ev.moved
             else np.ones((1, 2), int))  # fmt: skip
    refilled = _units(np.array(ev.refilled), aes, k_max) if ev.refilled else np.ones(1, int)
    theta = len(ev.moved) / (len(ev.moved) + len(ev.refilled))
    return Model(aes, k_max, rates, theta, moved, refilled, time / time.sum())


@dataclass(frozen=True)
class SimPath:
    seconds: float
    mid_moves: int
    reversals: float  # share of mid moves that reverse the one before
    signs: Array  # market order signs, in order (+1 hits the ask)
    stationary: Array  # share of time at each size, both sides pooled


class Chain:
    """One run of the chain (``simulate``, ``fill_probability``)."""

    def __init__(self, model: Model, seed: int) -> None:
        self.m, self.rng = model, np.random.default_rng(seed)
        self.k = model.k_max

    def rates(self, n: int) -> Array:
        out: Array = self.m.rates[:, min(n, self.k)]
        return out

    def restart_moved(self) -> tuple[int, int]:
        own, other = self.m.moved[self.rng.integers(len(self.m.moved))]
        return int(own), int(other)

    def refill(self) -> int:
        return int(self.m.refilled[self.rng.integers(len(self.m.refilled))])

    def pick(self, rates: Array) -> int:
        """Index of the event that happens next among ``rates`` (flattened)."""
        c = np.cumsum(rates)
        return int(np.searchsorted(c, self.rng.random() * c[-1], side="right"))


def simulate(model: Model, seconds: float, seed: int = 7) -> SimPath:
    """Run the chain for ``seconds`` of one-tick time from a restart after a move."""
    if seconds <= 0:
        raise InvalidParameterError("seconds must be positive")
    s = Chain(model, seed)
    q = list(s.restart_moved())  # bid, ask
    t, moves, last, rev = 0.0, 0, 0, []
    signs: list[int] = []
    dwell = np.zeros(model.k_max + 1)
    while t < seconds:
        r = np.concatenate([s.rates(q[0]), s.rates(q[1])])
        if r.sum() <= 0:
            raise DataInputError("all rates are zero at this state")
        dt = s.rng.exponential(1 / r.sum())
        dwell[min(q[0], model.k_max)] += dt
        dwell[min(q[1], model.k_max)] += dt
        t += dt
        e = s.pick(r)
        side, kind = divmod(e, 3)
        q[side] += 1 if kind == 0 else -1
        if kind == 2:
            signs.append(-1 if side == 0 else 1)
        if q[side] == 0:
            if s.rng.random() < model.theta:
                move = -1 if side == 0 else 1
                moves += 1
                if last:
                    rev.append(move != last)
                last = move
                own, other = s.restart_moved()
                q[side], q[1 - side] = own, other
            else:
                q[side] = s.refill()
    return SimPath(t, moves, float(np.mean(rev)) if rev else float("nan"),
                   np.array(signs, np.int64), dwell / dwell.sum())  # fmt: skip


def fill_probability(model: Model, ahead: int, trials: int = 2000, seed: int = 7) -> float:
    """Share of orders joining the back of the bid queue with ``ahead`` units in front that
    fill before the best bid moves (the ask empties and the mid moves up). Cancels on our side
    take a unit ahead of us with probability ahead / (ahead + behind); market orders take the
    front, and fill us once nothing is ahead."""
    if ahead < 1 or trials < 1:
        raise InvalidParameterError("need ahead >= 1 and trials >= 1")
    s = Chain(model, seed)
    p = model.stationary[1:] / model.stationary[1:].sum()
    filled = 0
    for _ in range(trials):
        filled += _one_order(s, ahead, int(s.rng.choice(np.arange(1, model.k_max + 1), p=p)))
    return filled / trials


def _one_order(s: Chain, ahead: int, ask: int) -> int:
    """1 if our bid fills before the best bid moves, else 0. Our order keeps the level alive:
    while it is alone it counts as one unit, a market order fills it, and there is no one
    else's order to cancel."""
    behind = 0
    while True:
        r = np.concatenate([s.rates(max(ahead + behind, 1)), s.rates(ask)])
        if r.sum() <= 0:
            return 0
        side, kind = divmod(s.pick(r), 3)
        if side == 1:
            ask += 1 if kind == 0 else -1
            if ask == 0:
                if s.rng.random() < s.m.theta:
                    return 0  # the mid moved up: our bid is no longer the best
                ask = s.refill()
        elif kind == 0:
            behind += 1
        elif kind == 2:
            if ahead == 0:
                return 1
            ahead -= 1
        elif ahead + behind > 0:  # a cancel, ahead of us with probability ahead / others
            if s.rng.random() < ahead / (ahead + behind):
                ahead -= 1
            else:
                behind -= 1
