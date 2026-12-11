"""Whole-market statistics (H6) on hand-worked cases: spread weighted by time, executions
grouped into market orders, volatility per trade, one-step impact by order size, Dayri and
Rosenbaum's alternations and continuations, intraday buckets, and the same sums through the
book's own messages."""

from __future__ import annotations

from quant_micro.book_stats import (
    BUCKET_NS,
    N_BUCKETS,
    OPEN_NS,
    TICK,
    BookStats,
    intraday_bucket,
    size_bucket,
)
from quant_micro.itch import OrderBook
from tests.test_itch import add, cancel, execute, execute_price

T0 = OPEN_NS + 60 * 10**9  # 9:31


def test_buckets() -> None:
    assert intraday_bucket(OPEN_NS) == 0 and intraday_bucket(OPEN_NS - 1) == 0
    assert intraday_bucket(OPEN_NS + BUCKET_NS) == 1
    assert intraday_bucket(OPEN_NS + 10 * 3600 * 10**9) == N_BUCKETS - 1
    assert [size_bucket(n) for n in (0, 1, 2, 3, 4, 100, 2**40)] == [0, 0, 1, 1, 2, 6, 31]


def test_spread_is_weighted_by_how_long_each_state_stood() -> None:
    s = BookStats()
    s.on_top(T0, (10_000, 5, 10_100, 5), True)  # one tick for 3 s
    s.on_top(T0 + 3 * 10**9, (10_000, 5, 10_300, 5), True)  # three ticks for 1 s
    s.on_top(T0 + 4 * 10**9, (10_000, 5, 10_000, 5), True)  # locked for 5 s: not counted
    s.on_top(T0 + 9 * 10**9, (0, 0, 10_100, 5), True)
    s.on_top(T0 + 10 * 10**9, (10_000, 5, 10_100, 5), False)  # one-sided time not counted
    assert s.time_two_sided == 4 * 10**9 and s.time_one_tick == 3 * 10**9
    assert s.spread_time / s.time_two_sided == (100 * 3 + 300 * 1) / 4  # 150 = 1.5 ticks
    assert abs(s.mid_time / s.time_two_sided - (10_050 * 3 + 10_150) / 4) < 1e-9
    assert s.b_time_two_sided[0] == 4 * 10**9
    # a state that began out of hours is not counted when it ends in hours
    s.on_top(T0 + 20 * 10**9, (10_000, 5, 10_200, 5), True)
    assert s.time_two_sided == 4 * 10**9


def test_market_orders_volatility_and_impact() -> None:
    s = BookStats()
    s.on_top(T0, (10_000, 1, 10_100, 1), True)  # mid 10,050 (x2: 20,100)
    s.on_execution(T0 + 1, 10_100, 100, +1, True)  # a buy: two executions at one time
    s.on_execution(T0 + 1, 10_200, 50, +1, True)  # same order: shares add up
    s.on_top(T0 + 2, (10_100, 1, 10_200, 1), True)  # mid up a tick: 20,300
    s.on_execution(T0 + 3, 10_100, 10, -1, True)  # a sell
    s.on_top(T0 + 4, (10_000, 1, 10_200, 1), True)  # mid 20,200
    s.on_execution(T0 + 5, 10_000, 7, -1, True)  # another sell
    s.finish()
    assert (s.orders, s.order_shares, s.counted, s.pairs) == (3, 167, 3, 2)
    # mid x 2 before each order: 20,100, 20,300, 20,200 -> changes +200, -100
    assert (s.sum_d, s.sum_d2) == (100, 200.0**2 + 100.0**2)
    assert s.spread_at_orders == 100 + 100 + 200
    # impact: buy (150 shares) then +200; sell (10 shares) then -100 -> +100
    assert (s.impact_n, s.impact_sum) == (2, 200 + 100)
    assert s.impact_by_size_n[size_bucket(150)] == 1 and s.impact_by_size_sum[7] == 200
    assert s.impact_by_size_n[size_bucket(10)] == 1 and s.impact_by_size_sum[3] == 100
    assert abs(s.order_dollars - (1.01 * 100 + 1.02 * 50 + 1.01 * 10 + 1.00 * 7)) < 1e-9


def test_an_order_at_a_one_sided_book_breaks_the_chain() -> None:
    s = BookStats()
    s.on_top(T0, (10_000, 1, 10_100, 1), True)
    s.on_execution(T0 + 1, 10_100, 1, +1, True)
    s.on_top(T0 + 2, (0, 0, 10_100, 1), True)
    s.on_execution(T0 + 3, 10_100, 1, +1, True)  # no bid: no mid, chain broken
    s.on_top(T0 + 4, (10_000, 1, 10_100, 1), True)
    s.on_execution(T0 + 5, 10_100, 1, +1, True)
    s.finish()
    assert (s.orders, s.counted, s.pairs) == (3, 2, 0)


def test_alternations_and_continuations_of_the_last_traded_price() -> None:
    s = BookStats()
    for price in (10_000, 10_000, 10_100, 10_000, 10_100, 10_200, 10_500, 10_600):
        s.on_print(price, 1, True, hidden=False)
    # jumps +1, -1, +1, +1 tick, +3 ticks, +1 tick: alt, alt, cont, (3 ticks: not one), cont
    assert (s.prints.jumps, s.prints.alternations, s.prints.continuations) == (6, 2, 2)
    s.on_print(10_700, 5, False, hidden=True)  # outside market hours: ignored
    assert s.prints.jumps == 6 and s.hidden_shares == 0
    assert (s.lit.jumps, s.lit.alternations, s.lit.continuations) == (6, 2, 2)


def test_a_midpoint_print_breaks_the_alternation_count_for_all_prints_only() -> None:
    s = BookStats()
    # bid 1.00, a hidden print at the mid, ask 1.01, bid, ask: the bounce of a one-tick book
    for price, hidden in ((10_000, False), (10_050, True), (10_100, False), (10_000, False),
                          (10_100, False)):  # fmt: skip
        s.on_print(price, 1, True, hidden=hidden)
    # all prints: +0.5, +0.5 (not one tick), -1 (alternation), +1 (alternation)
    assert (s.prints.alternations, s.prints.continuations) == (2, 0)
    # displayed only: +1, -1 (alternation), +1 (alternation)
    assert (s.lit.alternations, s.lit.continuations, s.lit.jumps) == (2, 0, 3)
    assert s.hidden_shares == 1


def test_through_the_book() -> None:
    book = OrderBook("X", stats=BookStats(), in_market_hours=True)
    msgs = [add(1, 1, "B", 100, "X", 10_000, ts=T0), add(1, 2, "S", 100, "X", 10_100, ts=T0 + 1),
            execute(1, 2, 30, ts=T0 + 2), execute_price(1, 1, 20, True, 9_900, ts=T0 + 3),
            cancel(1, 2, 70, ts=T0 + 4)]  # fmt: skip
    for m in msgs:
        book.on_message(m)
    st = book.stats
    assert st is not None
    st.finish()
    # orders: a buy lifting the ask at 1.01, a sell hitting the bid printed at 0.99
    assert (st.orders, st.order_shares, st.counted, st.pairs) == (2, 50, 2, 1)
    assert st.sum_d == 0 and st.impact_sum == 0  # the mid did not move between them
    assert st.prints.jumps == 1 and st.time_two_sided == 3  # one ns at each of three states
    assert st.time_one_tick == 3 and st.top == (10_000, 80, 0, 0)
    assert TICK == 100


# ----------------------------------------------------------- against the C++ collectors

import pytest  # noqa: E402
from hypothesis import given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from quant_micro import _cpp  # noqa: E402
from tests.test_itch import _hdr, _u, delete, replace  # noqa: E402

LOC = 3
REFS = st.integers(1, 6)  # few references: executions often hit a live order
# mostly one-cent steps around a dollar, so one-tick spreads and jumps are common; also an
# off-grid price and 0
PRICES = st.one_of(st.sampled_from([9_900, 10_000, 10_100, 10_200]),
                   st.sampled_from([0, 10_050, 10_350]))  # fmt: skip
SHARES = st.integers(0, 300)
SIDES = st.sampled_from("BS")
# mostly small steps, sometimes up to 20 minutes, from 9:29: streams cross 9:30, several
# buckets and sometimes 16:00
STEPS = st.one_of(st.integers(0, 5 * 10**9), st.integers(0, 1_200 * 10**9))


def _hidden(ts: int, shares: int, price: int) -> bytes:
    return (_hdr("P", LOC, ts) + _u(0, 8) + b"B" + _u(shares, 4) + b"X       " + _u(price, 4)
            + _u(4, 8))  # fmt: skip


# executions at a stated price can print anywhere, so they make runs of one-tick moves
EXEC_PRICES = st.tuples(st.just("exec_price"), REFS, SHARES, st.just(True),
                        st.sampled_from([9_900, 10_000, 10_100, 10_200]))  # fmt: skip
# Mostly realistic adds (bids below a dollar and half a cent, asks above), so the book is
# usually two-sided; sometimes any side at any price, so crossed and locked books happen too.
REAL_ADDS = st.one_of(
    st.tuples(st.just("add"), REFS, st.just("B"), SHARES, st.sampled_from([9_900, 10_000])),
    st.tuples(st.just("add"), REFS, st.just("S"), SHARES, st.sampled_from([10_100, 10_200])),
)
ADDS = st.one_of(REAL_ADDS, REAL_ADDS, REAL_ADDS,
                 st.tuples(st.just("add"), REFS, SIDES, SHARES, PRICES))  # fmt: skip
EXECS = st.tuples(st.just("exec"), REFS, SHARES)
KINDS = st.one_of(
    ADDS,
    ADDS,
    EXECS,
    EXECS,
    EXEC_PRICES,
    EXEC_PRICES,
    EXEC_PRICES,
    st.tuples(st.just("cancel"), REFS, SHARES),
    st.tuples(st.just("delete"), REFS),
    st.tuples(st.just("replace"), REFS, REFS, SHARES, PRICES),
    st.tuples(st.just("hidden"), SHARES, PRICES),
    st.tuples(st.just("hours"), st.booleans()),  # rare: one kind in eleven
)
STREAMS = st.lists(st.tuples(KINDS, STEPS, st.booleans()), min_size=40, max_size=200)


def _message(kind: tuple[object, ...], ts: int) -> bytes | bool:
    k, *a = kind
    if k == "add":
        r, s, n, p = a
        return add(LOC, r, s, n, "X", p, ts=ts)  # type: ignore[arg-type]
    if k == "exec":
        return execute(LOC, a[0], a[1], ts=ts)  # type: ignore[arg-type]
    if k == "exec_price":
        return execute_price(LOC, a[0], a[1], a[2], a[3], ts=ts)  # type: ignore[arg-type]
    if k == "cancel":
        return cancel(LOC, a[0], a[1], ts=ts)  # type: ignore[arg-type]
    if k == "delete":
        return delete(LOC, a[0], ts=ts)  # type: ignore[arg-type]
    if k == "replace":
        return replace(LOC, a[0], a[1], a[2], a[3], ts=ts)  # type: ignore[arg-type]
    if k == "hidden":
        return _hidden(ts, a[0], a[1])  # type: ignore[arg-type]
    return bool(a[0])  # market hours on or off


@pytest.mark.parametrize("cls", [_cpp.ReferenceBook, _cpp.FastBook])
@settings(max_examples=300, derandomize=True, deadline=None)
@given(stream=STREAMS)
def test_cpp_statistics_match_after_every_message(cls: type, stream: list) -> None:
    py = OrderBook("X", stats=BookStats(), in_market_hours=True)
    cpp = cls("X", stats=True)
    cpp.in_market_hours = True
    ts = OPEN_NS - 60 * 10**9
    for i, (kind, step, same_time) in enumerate(stream):
        ts += 0 if same_time else step  # same_time: executions at one timestamp
        msg = _message(kind, ts)
        if isinstance(msg, bool):
            py.in_market_hours = cpp.in_market_hours = msg
            continue
        py.on_message(msg)
        cpp.on_message(msg)
        assert py.stats is not None
        assert cpp.stats_state() == py.stats.state(), f"differ after message {i}: {kind}"
    assert py.stats is not None
    py.stats.finish()
    cpp.finish_stats()
    assert cpp.stats_state() == py.stats.state()


def _python_stats(stream: list) -> BookStats:
    py = OrderBook("X", stats=BookStats(), in_market_hours=True)
    ts = OPEN_NS - 60 * 10**9
    for kind, step, same_time in stream:
        ts += 0 if same_time else step
        msg = _message(kind, ts)
        if isinstance(msg, bool):
            py.in_market_hours = msg
        else:
            py.on_message(msg)
    assert py.stats is not None
    py.stats.finish()
    return py.stats


def test_the_random_streams_exercise_every_statistic() -> None:
    # A comparison only means something if the streams reach each sum: when this was not
    # checked, 7 of 300 streams had any market order and none had a mid change.
    hits: dict[str, int] = {}
    fields = ("time_two_sided", "time_one_tick", "pairs", "impact_n", "alternations",
              "continuations", "lit_alternations", "lit_continuations",
              "order_alternations", "order_continuations", "hidden_shares")  # fmt: skip

    @settings(max_examples=300, derandomize=True, deadline=None, database=None)
    @given(stream=STREAMS)
    def count(stream: list) -> None:
        s = _python_stats(stream)
        hits["streams"] = hits.get("streams", 0) + 1
        for f in fields:
            hits[f] = hits.get(f, 0) + bool(s.state()[f])
        hits["later buckets"] = hits.get("later buckets", 0) + any(s.b_time_two_sided[1:])

    count()
    weak = {k: v for k, v in hits.items() if v < 0.15 * hits["streams"]}
    assert not weak, f"statistics the streams rarely reach: {weak} of {hits['streams']}"


def test_state_round_trip() -> None:
    s = BookStats()
    s.on_top(T0, (10_000, 1, 10_100, 1), True)
    s.on_execution(T0 + 1, 10_100, 5, +1, True)
    s.on_print(10_050, 3, True, hidden=True)
    assert BookStats.from_state(s.state()) == s


def test_a_sweep_is_one_move_per_order_but_continuations_per_print() -> None:
    s = BookStats()
    s.on_top(T0, (10_000, 1, 10_100, 1), True)
    s.on_execution(T0 + 1, 10_000, 1, -1, True)  # a sell at the bid
    for price in (10_100, 10_200, 10_300):  # one buy sweeping three levels
        s.on_execution(T0 + 2, price, 1, +1, True)
    s.on_execution(T0 + 3, 10_200, 1, -1, True)  # a sell a tick below the sweep's end
    s.finish()
    # prints: +1 (no earlier jump), +1 cont, +1 cont, -1 alt
    assert (s.prints.alternations, s.prints.continuations) == (1, 2)
    # per order (last prints 1.00, 1.03, 1.02): +3 ticks, then -1 tick against it: alternation
    assert (s.per_order.jumps, s.per_order.alternations, s.per_order.continuations) == (2, 1, 0)
    assert s.orders == 3
