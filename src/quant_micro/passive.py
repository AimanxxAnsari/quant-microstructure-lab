"""Passive orders replayed against a recorded book, with queue position (H4.1).

The strategy rests one order of negligible size at the best bid and one at the best ask.
When a better price appears on its side, or a rule says not to quote that side, the order is
cancelled; a new one joins the back of the queue at the best price ``latency`` later. When the
recorded best moves to a worse price, every other order at ours has gone and ours, which the
recording does not contain, is alone at the best: it stays, and fills at the next trade or
resting order on the other side that reaches its price. A fill ends the order and the side
rejoins the same way. Our orders are too small to change the book,
so the recorded book is replayed as it was (our own impact is not modelled).

Where our order sits in the queue decides when it fills. Three queue models:

* ``Exact`` (ITCH, which names every order): the orders resting at our price when we join are
  ahead of us; their executions and cancels shrink the queue ahead. We fill when an execution
  reaches an order that joined after us, or a resting order on our side executes at a worse
  price (the market traded through us).
* ``Conservative`` (any book of totals per price): only trades at our price shrink the queue
  ahead; every other decrease of the level is a cancel behind us. We fill when a trade at our
  price is larger than what is ahead, or trades through our price. Never overstates fills.
* ``Probabilistic``: as above, but a decrease of the level that trades do not explain is split
  between ahead and behind in proportion to ahead^p and behind^p (p = 2 by default, as in
  hftbacktest's power models), so cancels can move us forward.

Trades are matched to level decreases in message order: a trade's size waits until the level's
next update, which removes it first, and only the rest of the decrease counts as cancels.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from quant_micro.errors import DataInputError, InvalidParameterError
from quant_micro.itch import ADD, EXEC
from quant_micro.signs import mids, quote_at
from quant_micro.tape import TapeData

Array = np.ndarray
BID, ASK = 1, -1  # our order's side: +1 rests on the bid (buys), -1 on the ask (sells)


class Conservative:
    """Queue ahead shrinks only with trades at our price (see the module notes)."""

    def __init__(self, side: int, price: int, level: float) -> None:
        self.side, self.price, self.ahead, self.level = side, price, float(level), float(level)
        self.traded = 0.0  # trade size at our price not yet seen in a level update

    def queued(self) -> float:
        """Size ahead of us."""
        return self.ahead

    def trade(self, price: int, size: float) -> bool:
        """A trade hitting our side; True if it fills us."""
        if (price - self.price) * self.side < 0:  # through our price
            return True
        if price != self.price:
            return False
        if size > self.ahead:
            return True
        self.ahead -= size
        self.traded += size
        return False

    def update(self, new_level: float) -> None:
        """The level at our price changed to ``new_level``."""
        drop = self.level - new_level
        if drop > 0:
            by_trades = min(drop, self.traded)
            self.traded -= by_trades
            self.cancelled(drop - by_trades)
        self.level = float(new_level)
        self.ahead = min(self.ahead, self.level)

    def cancelled(self, size: float) -> None:
        """Cancels at our price: all behind us."""

    def order(self, kind: int, ref: int, side: int, price: int, size: int) -> bool:
        return False  # totals per price only


class Probabilistic(Conservative):
    """Cancels split ahead and behind by ahead^p : behind^p."""

    def __init__(self, side: int, price: int, level: float, power: float = 2.0) -> None:
        super().__init__(side, price, level)
        self.power = power

    def cancelled(self, size: float) -> None:
        if size <= 0:
            return
        behind = max(self.level - self.ahead, 0.0)
        fa, fb = self.ahead**self.power, behind**self.power
        if fa + fb > 0:
            self.ahead = max(self.ahead - size * fa / (fa + fb), 0.0)


class Exact:
    """FIFO queue from order events (ITCH)."""

    def __init__(self, side: int, price: int, ahead: dict[int, int]) -> None:
        self.side, self.price = side, price
        self.ahead = dict(ahead)  # ref -> shares still ahead of us

    def queued(self) -> float:
        return float(sum(self.ahead.values()))

    def trade(self, price: int, size: float) -> bool:
        return False  # executions arrive as order events

    def update(self, new_level: float) -> None:
        """Level totals are not needed."""

    def order(self, kind: int, ref: int, side: int, price: int, size: int) -> bool:
        if side != self.side or kind == ADD:
            return False
        if kind == EXEC and (price - self.price) * self.side < 0:
            return True  # a resting order on our side executed at a worse price
        if price != self.price:
            return False
        if ref in self.ahead:
            left = self.ahead[ref] - size
            if left > 0:
                self.ahead[ref] = left
            else:
                del self.ahead[ref]
            return False
        return kind == EXEC  # an order behind us executed: we were first


Queue = Conservative | Exact
QueueFactory = Callable[[int, int, float, dict[int, int]], Queue]


def conservative(side: int, price: int, level: float, refs: dict[int, int]) -> Queue:
    return Conservative(side, price, level)


def probabilistic(side: int, price: int, level: float, refs: dict[int, int]) -> Queue:
    return Probabilistic(side, price, level)


def exact(side: int, price: int, level: float, refs: dict[int, int]) -> Queue:
    return Exact(side, price, refs)


MODELS: dict[str, QueueFactory] = {"exact": exact, "conservative": conservative,
                                   "probabilistic": probabilistic}  # fmt: skip


@dataclass(frozen=True)
class Rules:
    """When to quote: ``latency_ns`` before a new order rests; at most ``max_inventory`` units
    long or short; and, with a signal (times and predicted moves in bps), no ask when the move
    is predicted above ``threshold_bps`` and no bid when below minus it."""

    latency_ns: int = 0
    max_inventory: int = 10
    signal_ts: Array | None = None
    signal: Array | None = None
    threshold_bps: float = 0.0

    def __post_init__(self) -> None:
        if self.latency_ns < 0 or self.max_inventory < 1 or self.threshold_bps < 0:
            raise InvalidParameterError("need latency >= 0, max inventory >= 1, threshold >= 0")
        if (self.signal_ts is None) != (self.signal is None):
            raise InvalidParameterError("give both signal times and values, or neither")

    def allowed(self, side: int, ts: int, inventory: int) -> bool:
        if side * inventory >= self.max_inventory:
            return False
        if self.signal_ts is None or self.signal is None:
            return True
        i = int(np.searchsorted(self.signal_ts, ts, side="right")) - 1
        if i < 0 or not np.isfinite(self.signal[i]):
            return True
        return not (side == ASK and self.signal[i] > self.threshold_bps
                    or side == BID and self.signal[i] < -self.threshold_bps)  # fmt: skip


@dataclass
class Fills:
    ts: list[int] = field(default_factory=list)
    side: list[int] = field(default_factory=list)
    price: list[int] = field(default_factory=list)
    session: list[int] = field(default_factory=list)
    joins: int = 0  # orders placed
    join_level: list[float] = field(default_factory=list)  # size ahead when each joined
    join_filled: list[bool] = field(default_factory=list)  # whether that order filled
    join_spread: list[int] = field(default_factory=list)  # spread when it joined, price units

    def add(self, ts: int, side: int, price: int, session: int) -> None:
        self.ts.append(ts)
        self.side.append(side)
        self.price.append(price)
        self.session.append(session)

    def arrays(self) -> dict[str, Array]:
        return {"ts": np.array(self.ts, np.int64), "side": np.array(self.side, np.int64),
                "price": np.array(self.price, np.int64),
                "session": np.array(self.session, np.int64)}  # fmt: skip


def merged_events(tape: TapeData, orders: dict[str, Array] | None) -> Array:
    """(kind, index) rows in message order: trades (0), order events (1), quotes (2); within
    one message a trade comes first and the quote it leaves last, as recorded."""
    parts = [(tape.trades["seq"], 0), (tape.quotes["seq"], 2)]
    if orders is not None:
        parts.append((orders["seq"], 1))
    seq = np.concatenate([p[0] for p in parts])
    kind = np.concatenate([np.full(p[0].size, p[1]) for p in parts])
    idx = np.concatenate([np.arange(p[0].size) for p in parts])
    order = np.lexsort((idx, kind, seq))
    out: Array = np.column_stack([kind[order], idx[order]])
    return out


def _check(tape: TapeData, model: str, orders: dict[str, Array] | None) -> None:
    if model not in MODELS:
        raise InvalidParameterError(f"unknown queue model {model!r}")
    if model == "exact" and orders is None:
        raise DataInputError("the exact queue needs order events (ITCH)")


class ReplayEngine:
    """The replay loop (see ``simulate``); ``execution`` extends it for child orders."""

    def __init__(self, tape: TapeData, model: str, rules: Rules,
                 orders: dict[str, Array] | None, start_ns: int, end_ns: int) -> None:  # fmt: skip
        self.q_cols = {c: tape.quotes[c].tolist() for c in
                       ("ts", "bid", "bid_size", "ask", "ask_size", "session")}  # fmt: skip
        self.t_cols = {c: tape.trades[c].tolist() for c in ("ts", "price", "shares", "sign")}
        self.o_cols = ({c: orders[c].tolist() for c in
                        ("ts", "kind", "ref", "side", "price", "shares")}
                       if orders is not None else None)  # fmt: skip
        self.factory, self.rules = MODELS[model], rules
        self.start, self.end = start_ns, end_ns
        self.top = (0, 0.0, 0, 0.0)  # bid, bid size, ask, ask size
        self.session = -1
        self.levels: dict[tuple[int, int], dict[int, int]] = {}
        self.where: dict[int, tuple[int, int]] = {}  # ref -> (side, price)
        self.queue: dict[int, Queue | None] = {BID: None, ASK: None}
        self.current: dict[int, int] = {BID: -1, ASK: -1}  # join index of each resting order
        self.pending: dict[int, int | None] = {BID: None, ASK: None}
        self.inventory = 0
        self.fills = Fills()

    def best(self, side: int) -> tuple[int, float]:
        b, bs, a, as_ = self.top
        return (b, bs) if side == BID else (a, as_)

    def decide(self, ts: int) -> None:
        for side in (BID, ASK):
            price, _ = self.best(side)
            want = (price > 0 and self.start <= ts < self.end
                    and self.rules.allowed(side, ts, self.inventory))  # fmt: skip
            q = self.queue[side]
            if q is not None and (not want or (price - q.price) * side > 0):
                self.queue[side] = None  # a better price appeared, or a rule says stop
            if want and self.queue[side] is None and self.pending[side] is None:
                self.pending[side] = ts + self.rules.latency_ns

    def fire(self, ts: int) -> None:
        """Pending orders whose latency has passed join the back of the queue now."""
        for side in (BID, ASK):
            due = self.pending[side]
            if due is None or due > ts:
                continue
            self.pending[side] = None
            price, size = self.best(side)
            if price > 0 and self.rules.allowed(side, ts, self.inventory):
                refs = self.levels.get((side, price), {})
                queue = self.factory(side, price, size, refs)
                self.queue[side] = queue
                self.fills.joins += 1
                self.current[side] = len(self.fills.join_level)
                self.fills.join_level.append(queue.queued())
                self.fills.join_spread.append(self.top[2] - self.top[0])
                self.fills.join_filled.append(False)

    def fill(self, side: int, ts: int) -> None:
        q = self.queue[side]
        assert q is not None
        self.fills.add(ts, side, q.price, self.session)
        self.fills.join_filled[self.current[side]] = True
        self.inventory += side
        self.queue[side] = None
        self.decide(ts)

    def on_trade(self, i: int) -> None:
        c = self.t_cols
        if c["sign"][i] == 0:
            return  # hidden: no side
        side = -c["sign"][i]  # a sell-initiated trade hits resting bids
        q = self.queue[side]
        if q is not None and q.trade(c["price"][i], float(c["shares"][i])):
            self.fill(side, c["ts"][i])

    def on_order(self, i: int) -> None:
        assert self.o_cols is not None
        c = self.o_cols
        kind, ref, side, price, n = (c[k][i] for k in ("kind", "ref", "side", "price", "shares"))
        q = self.queue[side]
        if q is not None and q.order(kind, ref, side, price, n):
            self.fill(side, c["ts"][i])
        level = self.levels.setdefault((side, price), {})
        if kind == ADD:
            level[ref] = n
            self.where[ref] = (side, price)
        else:
            left = level.get(ref, 0) - n
            if left > 0:
                level[ref] = left
            else:
                level.pop(ref, None)
                self.where.pop(ref, None)

    def on_quote(self, i: int) -> None:
        c = self.q_cols
        ts, session = c["ts"][i], c["session"][i]
        if session != self.session:  # a break: nothing rests across it
            self.session = session
            self.queue = {BID: None, ASK: None}
            self.pending = {BID: None, ASK: None}
        self.top = (c["bid"][i], float(c["bid_size"][i]), c["ask"][i], float(c["ask_size"][i]))
        for side in (BID, ASK):
            q = self.queue[side]
            price, size = self.best(side)
            if q is None:
                continue
            other, _ = self.best(-side)
            if other > 0 and (other - q.price) * side <= 0:
                self.fill(side, ts)  # an order on the other side reached our price
                continue
            if q.price == price:
                q.update(size)
            elif (price - q.price) * side < 0:
                q.update(0.0)  # everyone else at our price has gone: we are alone
        self.decide(ts)

    def run(self, events: Array) -> Fills:
        ts_of = {0: self.t_cols["ts"], 2: self.q_cols["ts"]}
        if self.o_cols is not None:
            ts_of[1] = self.o_cols["ts"]
        handlers = {0: self.on_trade, 1: self.on_order, 2: self.on_quote}
        for kind, i in events.tolist():
            self.fire(ts_of[kind][i])
            handlers[kind](i)
        return self.fills


def simulate(tape: TapeData, model: str, rules: Rules, orders: dict[str, Array] | None = None,
             start_ns: int | None = None, end_ns: int | None = None) -> Fills:  # fmt: skip
    """Replay the book with our resting orders; quote only in [start_ns, end_ns)."""
    _check(tape, model, orders)
    e = ReplayEngine(tape, model, rules, orders, tape.open_ns if start_ns is None else start_ns,
                tape.close_ns if end_ns is None else end_ns)  # fmt: skip
    return e.run(merged_events(tape, orders))


def markouts(tape: TapeData, fills: Fills, horizons_ns: tuple[int, ...]) -> dict[str, Array]:
    """Per fill, in bps of the fill price: ``edge``, half the spread our order quoted just
    before it filled, side (M - P) / P, with M the mid between our price and the best on the
    other side (our order may be better than the recorded best, which does not contain it);
    and for each horizon h, the result if the position is valued at the recorded mid h later,
    side (M_h - P) / P (NaN past the session's known book). The difference between the two is
    what the market took back: adverse selection."""
    a = fills.arrays()
    if a["ts"].size == 0:
        return {"edge": np.array([]), **{f"{h / 1e9:g}s": np.array([]) for h in horizons_ns}}
    price = a["price"].astype(float)
    out = {"edge": a["side"] * (_our_mid(tape, a, price) - price) / price * 1e4}
    for h in horizons_ns:
        out[f"{h / 1e9:g}s"] = (
            a["side"] * (_mid(tape, a["ts"] + h, a["session"]) - price) / price * 1e4
        )
    return out


def _our_mid(tape: TapeData, a: dict[str, Array], price: Array) -> Array:
    """Mid between our price and the other side's best just before each fill."""
    i = quote_at(tape, a["ts"] - 1, a["session"])
    j = np.maximum(i, 0)
    bid, ask = tape.quotes["bid"][j].astype(float), tape.quotes["ask"][j].astype(float)
    own_bid = np.where(a["side"] == BID, np.maximum(bid, price), bid)
    own_ask = np.where(a["side"] == ASK, np.where(ask > 0, np.minimum(ask, price), price), ask)
    out: Array = np.where((i >= 0) & (own_bid > 0) & (own_ask > 0), (own_bid + own_ask) / 2,
                          np.nan)  # fmt: skip
    return out


def _mid(tape: TapeData, ts: Array, session: Array) -> Array:
    out: Array = mids(tape, quote_at(tape, ts, session))
    return out
