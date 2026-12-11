"""Per-stock statistics collected while an ITCH book applies a day (H6, ADR-0023).

The rules are in docs/design/cross_section.md. This is the reference version; the C++ book
keeps the same sums (cpp/include/qml/stats.hpp) and must agree exactly, so floating-point sums
here are written as the C++ code writes them, one operation per step, in the same order.

Units: prices are Price(4) integers (1 = $0.0001); times are ns since midnight (ITCH); the
tick is 100 (one cent).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

TICK = 100  # Price(4) units in one cent
OPEN_NS = 34_200 * 10**9  # 9:30
BUCKET_NS = 900 * 10**9  # 15 minutes
N_BUCKETS = 26  # 9:30 to 16:00
N_SIZES = 32  # power-of-two buckets of order size in shares


def intraday_bucket(ts: int) -> int:
    """The 15-minute bucket from 9:30 that holds ``ts``; earlier times go to the first
    bucket and anything from 16:00 on to the last."""
    return min(max((ts - OPEN_NS) // BUCKET_NS, 0), N_BUCKETS - 1)


def size_bucket(shares: int) -> int:
    """b with 2**b <= shares < 2**(b + 1); shares of 0 go to bucket 0."""
    return min(max(shares.bit_length() - 1, 0), N_SIZES - 1)


def _zeros(n: int) -> list[int]:
    return [0] * n


def _fzeros(n: int) -> list[float]:
    return [0.0] * n


@dataclass
class BookStats:
    """Running sums for one book. ``on_execution`` and ``on_print`` are called before the
    message changes the book; ``on_top`` after every message (it acts only on a change);
    ``finish`` once at the end of the day."""

    # the top of the book and when it took that value
    top: tuple[int, int, int, int] = (0, 0, 0, 0)
    top_ts: int = -1  # -1: no state yet
    top_in_hours: bool = False
    # quoted spread over time (two-sided states)
    time_two_sided: int = 0
    time_one_tick: int = 0
    spread_time: float = 0.0  # integral of spread dt (Price(4) x ns)
    mid_time: float = 0.0  # integral of mid dt
    rel_spread_time: float = 0.0  # integral of spread / mid dt (ns)
    # the market order being built: (ts, sign, shares, dollars, two-sided?, mid x 2, spread)
    run: tuple[int, int, int, float, bool, int, int] | None = None
    # market orders
    orders: int = 0
    order_shares: int = 0
    order_dollars: float = 0.0
    counted: int = 0  # orders that arrived at a two-sided book
    spread_at_orders: int = 0  # sum of spreads before counted orders
    pairs: int = 0  # consecutive counted orders
    sum_d: int = 0  # sum of mid changes between them (in half Price(4) units: mid x 2)
    sum_d2: float = 0.0
    prev: tuple[int, int, int] | None = None  # (mid x 2, sign, shares) of the last counted
    impact_sum: int = 0  # sum of sign_k x mid change after order k (mid x 2 units)
    impact_n: int = 0
    impact_by_size_n: list[int] = field(default_factory=lambda: _zeros(N_SIZES))
    impact_by_size_sum: list[int] = field(default_factory=lambda: _zeros(N_SIZES))
    # last traded price (every print in market hours)
    last_price: int = 0  # 0: none yet
    last_jump: int = 0  # 0: none yet
    alternations: int = 0
    continuations: int = 0
    jumps: int = 0
    # the same from displayed executions only (no hidden prints, which can sit mid-spread)
    lit_last_price: int = 0
    lit_last_jump: int = 0
    lit_alternations: int = 0
    lit_continuations: int = 0
    lit_jumps: int = 0
    hidden_shares: int = 0
    # per 15-minute bucket
    b_time_two_sided: list[int] = field(default_factory=lambda: _zeros(N_BUCKETS))
    b_spread_time: list[float] = field(default_factory=lambda: _fzeros(N_BUCKETS))
    b_rel_spread_time: list[float] = field(default_factory=lambda: _fzeros(N_BUCKETS))
    b_orders: list[int] = field(default_factory=lambda: _zeros(N_BUCKETS))
    b_shares: list[int] = field(default_factory=lambda: _zeros(N_BUCKETS))
    b_pairs: list[int] = field(default_factory=lambda: _zeros(N_BUCKETS))
    b_sum_d2: list[float] = field(default_factory=lambda: _fzeros(N_BUCKETS))

    # ------------------------------------------------------------------ quotes

    def on_top(self, ts: int, top: tuple[int, int, int, int], in_hours: bool) -> None:
        if top == self.top and self.top_ts >= 0:
            return
        if in_hours and self.top_in_hours and self.top_ts >= 0:
            self._weigh(ts - self.top_ts, ts)
        self.top, self.top_ts, self.top_in_hours = top, ts, in_hours

    def _weigh(self, dt: int, ts: int) -> None:
        bid, _, ask, _ = self.top
        if not (bid > 0 and ask > bid):
            return
        s = ask - bid
        mid = float(ask + bid) * 0.5
        sdt = float(s) * float(dt)
        rdt = (float(s) / mid) * float(dt)
        self.time_two_sided += dt
        self.spread_time += sdt
        self.mid_time += mid * float(dt)
        self.rel_spread_time += rdt
        if s == TICK:
            self.time_one_tick += dt
        b = intraday_bucket(ts)
        self.b_time_two_sided[b] += dt
        self.b_spread_time[b] += sdt
        self.b_rel_spread_time[b] += rdt

    # ------------------------------------------------------------------ trades

    def on_execution(self, ts: int, price: int, shares: int, sign: int, in_hours: bool) -> None:
        """A displayed execution with a known aggressor sign, before it changes the book."""
        self.on_print(price, shares, in_hours, hidden=False)
        if not in_hours:
            self._close_run()
            return
        dollars = float(price) * float(shares) * 0.0001
        if self.run is not None and self.run[0] == ts and self.run[1] == sign:
            r = self.run
            self.run = (r[0], r[1], r[2] + shares, r[3] + dollars, r[4], r[5], r[6])
            return
        self._close_run()
        bid, _, ask, _ = self.top
        two = bid > 0 and ask > bid
        self.run = (ts, sign, shares, dollars, two, ask + bid if two else 0,
                    ask - bid if two else 0)  # fmt: skip

    def _close_run(self) -> None:
        if self.run is None:
            return
        ts, sign, shares, dollars, two, mid2, spread = self.run
        self.run = None
        b = intraday_bucket(ts)
        self.orders += 1
        self.order_shares += shares
        self.order_dollars += dollars
        self.b_orders[b] += 1
        self.b_shares[b] += shares
        if not two:
            self.prev = None  # no mid: the chain of mid changes breaks here
            return
        self.counted += 1
        self.spread_at_orders += spread
        if self.prev is not None:
            pmid2, psign, pshares = self.prev
            d = mid2 - pmid2
            d2 = float(d) * float(d)
            self.pairs += 1
            self.sum_d += d
            self.sum_d2 += d2
            self.b_pairs[b] += 1
            self.b_sum_d2[b] += d2
            self.impact_sum += psign * d
            self.impact_n += 1
            k = size_bucket(pshares)
            self.impact_by_size_n[k] += 1
            self.impact_by_size_sum[k] += psign * d
        self.prev = (mid2, sign, shares)

    def on_print(self, price: int, shares: int, in_hours: bool, hidden: bool) -> None:
        """Any trade print (displayed or hidden): the last traded price."""
        if not in_hours:
            return
        if hidden:
            self.hidden_shares += shares
        if self.last_price > 0 and price != self.last_price:
            jump = price - self.last_price
            if abs(jump) == TICK and self.last_jump != 0:
                if (jump > 0) == (self.last_jump > 0):
                    self.continuations += 1
                else:
                    self.alternations += 1
            self.last_jump = jump
            self.jumps += 1
        self.last_price = price
        if hidden:
            return
        if self.lit_last_price > 0 and price != self.lit_last_price:
            jump = price - self.lit_last_price
            if abs(jump) == TICK and self.lit_last_jump != 0:
                if (jump > 0) == (self.lit_last_jump > 0):
                    self.lit_continuations += 1
                else:
                    self.lit_alternations += 1
            self.lit_last_jump = jump
            self.lit_jumps += 1
        self.lit_last_price = price

    def finish(self) -> None:
        """Count the market order still being built at the end of the day."""
        self._close_run()

    def state(self) -> dict[str, Any]:
        """Every field, for comparing with the C++ collector."""
        return {k: (list(v) if isinstance(v, list) else v) for k, v in self.__dict__.items()}
