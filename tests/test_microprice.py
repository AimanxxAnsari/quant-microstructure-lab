"""Microprice: hand-built chains with answers worked by hand, symmetry, a chain whose moves
ignore the state (g = 0), a chain that never mixes (refused), and the helpers on a small
series."""

from __future__ import annotations

import numpy as np
import pytest

from quant_micro import microprice as mp
from quant_micro.errors import DataInputError


def _fit(rows: list[tuple[int, int, float, int, int]], n_imb: int = 2) -> mp.Fit:
    a = np.array(rows, dtype=float)
    return mp.fit_transitions(a[:, 0].astype(int), a[:, 1].astype(int), a[:, 2],
                              a[:, 3].astype(int), a[:, 4].astype(int), n_imb, 1)  # fmt: skip


def test_a_heavy_bid_moves_the_mid_up() -> None:
    # bucket 1 (bid queue heavier): the mid always ticks up, then the book is equally likely
    # to be heavy on either side. Symmetrised, bucket 0 ticks down. By hand: G1 = (-1, +1),
    # B = [[.5, .5], [.5, .5]], B G1 = 0, so g* = (-1, +1).
    f = _fit([(1, 1, 1.0, 1, 1), (1, 1, 1.0, 1, 0)])
    assert f.g[0] == pytest.approx([-1.0, 1.0]) and f.g1[0] == pytest.approx([-1.0, 1.0])


def test_waiting_without_a_move_does_not_change_the_answer() -> None:
    # as above, but half the time the book changes without the mid moving (stays in bucket 1):
    # G1(1) = 0.5 / (1 - 0.5) * 1 = 1
    f = _fit([(1, 1, 0.0, 1, 1), (1, 1, 0.0, 1, 1), (1, 1, 1.0, 1, 1), (1, 1, 1.0, 1, 0)])
    assert f.g[0] == pytest.approx([-1.0, 1.0])


def test_moves_that_ignore_the_state_give_zero_and_the_answer_is_antisymmetric() -> None:
    rng = np.random.default_rng(7)
    n = 20_000
    s = rng.integers(1, 3, n)
    b = rng.integers(0, 4, n)
    d = rng.choice([-1.0, -0.5, 0.0, 0.5, 1.0], n)
    f = mp.fit_transitions(s, b, d, rng.integers(1, 3, n), rng.integers(0, 4, n), 4, 2)
    assert np.max(np.abs(f.g)) < 0.05
    assert f.g == pytest.approx(-f.g[:, ::-1], abs=1e-12)  # g(S, 1 - I) = -g(S, I)


def test_a_chain_that_never_mixes_is_refused() -> None:
    # bucket 1 always ticks up and stays in bucket 1: the expected total move is unbounded
    with pytest.raises(DataInputError):
        _fit([(1, 1, 1.0, 1, 1)])
    with pytest.raises(DataInputError):  # nothing inside the state space
        _fit([(3, 1, 1.0, 1, 1)])


def test_helpers() -> None:
    st = mp.States(np.array([0, 10, 20, 30]), np.array([100.0, 100.0, 100.5, 100.5]),
                   np.array([1, 1, 2, 1]), np.array([0.1, 0.95, 0.5, 1.0]),
                   np.zeros(4, np.int64))  # fmt: skip
    assert mp.bucket(st.imbalance, 10).tolist() == [1, 9, 5, 9]
    assert mp.next_change(st)[:2].tolist() == [0.5, 0.5] and np.isnan(mp.next_change(st)[2])
    fut = mp.future_mid(st, 15)
    assert fut[:2].tolist() == [100.0, 100.5] and np.isnan(fut[3])
    assert mp.r2(np.zeros(3), np.array([1.0, -1.0, 0.5])) == 0.0
    assert mp.r2(np.array([1.0, -1.0]), np.array([1.0, -1.0])) == 1.0


def test_nothing_crosses_a_session_break() -> None:
    # two sessions: the mid jumps 2.5 ticks across the break, which is not a move
    st = mp.States(np.array([0, 10, 20, 30, 40]), np.array([100.0, 100.0, 102.5, 103.0, 103.0]),
                   np.ones(5, np.int64), np.array([0.2, 0.2, 0.2, 0.2, 0.2]),
                   np.array([0, 0, 1, 1, 1]))  # fmt: skip
    nxt = mp.next_change(st)
    assert np.isnan(nxt[0]) and np.isnan(nxt[1])  # session 0 never moves again
    assert nxt[2:].tolist()[0] == 0.5 and np.isnan(nxt[3])
    assert mp.future_mid(st, 5)[0] == 100.0  # 5 ns later: still inside session 0
    fut = mp.future_mid(st, 15)
    assert np.isnan(fut[0]) and np.isnan(fut[1])  # past session 0's last state (at 10)
    assert fut[2] == 103.0 and np.isnan(fut[3])
    assert st.same_session_next().tolist() == [True, False, True, True, False]
    # the fit sees transitions 0->1, 2->3, 3->4 only: the jump across the break never enters
    mixed = mp.States(st.ts, st.mid, st.spread, np.array([0.2, 0.8, 0.2, 0.8, 0.2]), st.session)
    f = mp.fit(mixed, np.ones(5, bool), n_imb=2, n_spread=1)
    assert f.transitions == 3 and f.kept == 1.0


def test_kept_share_by_move() -> None:
    # moves: 0 (kept), +0.5 (kept), +3 (dropped: too big), 0 into a 5-tick spread (dropped)
    st = mp.States(np.arange(5), np.array([100.0, 100.0, 100.5, 103.5, 103.5]),
                   np.array([1, 1, 1, 1, 5]), np.full(5, 0.5), np.zeros(5, np.int64))  # fmt: skip
    assert mp.kept_by_move(st) == (0.5, 0.5)


def test_bps_fit_equals_the_tick_fit_when_no_move_is_dropped() -> None:
    # moves of at most one tick and spreads of 1 or 2: the paper's fit keeps everything, so
    # the fit with spread buckets and moves taken straight from the data must agree exactly
    rng = np.random.default_rng(3)
    n = 30_000
    d = rng.choice([-1.0, -0.5, 0.0, 0.0, 0.5, 1.0], n - 1)
    spread = rng.choice([1, 2], n, p=[0.6, 0.4])  # median 1: buckets {1} and {2}
    st = mp.States(np.arange(n), np.concatenate([[0.0], np.cumsum(d)]), spread,
                   rng.uniform(0, 1, n), np.zeros(n, np.int64))  # fmt: skip
    sel = np.ones(n, bool)
    tick = mp.fit(st, sel, n_imb=4, n_spread=2)
    bps = mp.fit_bps(st, sel, n_spread=2, n_imb=4)
    assert bps.edges.size == 1 and bps.transitions == tick.transitions
    assert bps.g == pytest.approx(tick.g, abs=1e-10)
    assert bps.adjustment(np.array([1.0, 2.0]), np.array([0.99, 0.01])) == pytest.approx(
        [tick.g[0, -1], tick.g[1, 0]])  # fmt: skip


def test_bps_fit_keeps_large_moves() -> None:
    # the first hand chain with moves of 5 instead of 1: the tick fit drops them all, the
    # bps fit gives g* = (-5, +5)
    st = mp.States(np.arange(3), np.array([0.0, 5.0, 10.0]), np.ones(3),
                   np.array([0.9, 0.9, 0.1]), np.zeros(3, np.int64))  # fmt: skip
    f = mp.fit_bps(st, np.ones(3, bool), n_spread=1, n_imb=2)
    assert f.g[0] == pytest.approx([-5.0, 5.0])
    with pytest.raises(DataInputError):
        mp.fit(st, np.ones(3, bool), n_imb=2, n_spread=1)


def test_spread_edges() -> None:
    # 70% of the time at one value: it gets a bucket of its own, and no bucket is left empty
    sp = np.array([1.0] * 7 + [2.0, 3.0, 4.0])
    assert mp.spread_edges(sp, 4).tolist() == [1.0, 1.75]  # quantiles 1, 1, 1.75
    assert mp.spread_edges(np.array([1.0, 2.0, 2.0, 2.0]), 2).size == 0  # the median is the max


def test_spread_edges_merge_near_ties() -> None:
    # one-tick spreads at slightly different prices: 0.0166 to 0.0168 bps; one bucket for them
    rng = np.random.default_rng(1)
    sp = np.concatenate([rng.uniform(0.0166, 0.0168, 800), rng.uniform(1.0, 3.0, 200)])
    edges = mp.spread_edges(sp, 4)
    assert edges.size == 1 and 0.0166 < edges[0] < 0.0169
