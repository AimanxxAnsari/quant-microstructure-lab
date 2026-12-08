"""Features for H3 on handmade tapes, worked by hand: the grid stays inside each span with
room for the look-back, windowed sums use only (t - w, t], targets stop where the session's
book stops, deeper-level OFI uses only closed bins, and nothing after t changes a feature."""

from __future__ import annotations

import numpy as np
import pytest

from quant_micro import features as F
from quant_micro.errors import InvalidParameterError
from quant_micro.tape import TapeData
from tests.test_signs import _tape


def _two_sessions() -> TapeData:
    # session 0 spans [0, 100), session 1 [200, 300); book known to the end of each span
    quotes = [
        (1, 0, 10_000, 5, 10_100, 5),  # mid 10,050
        (2, 25, 10_000, 8, 10_100, 5),  # bid queue +3: e = +3
        (3, 45, 10_100, 4, 10_200, 6),  # bid and ask up a tick: e = +4 + 5 = +9
        (6, 200, 20_000, 5, 20_200, 5),  # session 1, mid 20,100
        (7, 250, 20_000, 5, 20_200, 1),
    ]  # ask queue -4: e = +4
    trades = [(4, 30, 10_100, 7, 1, 0), (5, 50, 10_100, 2, -1, 0), (8, 260, 20_200, 3, 1, 0)]
    t = _tape(quotes, trades)
    return TapeData("X", {**t.quotes, "session": np.array([0, 0, 0, 1, 1])},
                    {**t.trades, "session": np.array([0, 0, 1])}, 0, 300,
                    spans=np.array([[0, 100], [200, 300]]),
                    known_until=np.array([100, 300]))  # fmt: skip


def test_grid_leaves_room_for_the_look_back() -> None:
    ts, ss = F.grid(_two_sessions(), 20, 20)
    assert ts.tolist() == [20, 40, 60, 80, 220, 240, 260, 280]
    assert ss.tolist() == [0, 0, 0, 0, 1, 1, 1, 1]
    with pytest.raises(InvalidParameterError):
        F.grid(_two_sessions(), 0)


def test_features_and_targets_by_hand() -> None:
    p = F.panel(_two_sessions(), 20, (20,), (20, 50))
    assert p.ts.tolist() == [20, 40, 60, 80, 220, 240, 260, 280]
    # OFI over (t - 20, t]: +3 at 25 falls in (20, 40]; +9 at 45 in (40, 60]; +4 at 250
    assert p.column("ofi_2e-08s").tolist() == [0, 3, 9, 0, 0, 0, 4, 0]  # windows named in s
    # signed flow: +7 at 30, -2 at 50, +3 at 260
    assert p.column("flow_2e-08s").tolist() == [0, 7, -2, 0, 0, 0, 3, 0]
    m0, m1, m2 = (1e4 * np.log(x) for x in (10_050, 10_150, 20_100))
    assert p.column("ret_2e-08s") == pytest.approx([0, 0, m1 - m0, 0, 0, 0, 0, 0])
    assert p.column("imbalance") == pytest.approx([0, 3 / 26, -1 / 10, -1 / 10, 0, 0, 1 / 3,
                                                   1 / 3])  # fmt: skip
    # targets: 20 ahead of t = 40 is 60 (after the move at 45); 20 ahead of 80 is 100, the
    # last moment session 0's book is known; 50 ahead of 60 is 110, past it: NaN, never
    # session 1's mid
    t20, t50 = p.targets["2e-08s"], p.targets["5e-08s"]
    assert t20[1] == pytest.approx(m1 - m0) and t20[0] == 0.0 and t20[3] == 0.0
    assert np.isnan(t50[2]) and np.isnan(t50[3]) and t50[4] == 0.0
    assert p.mid_bps[4] == pytest.approx(m2)


def test_nothing_after_t_changes_a_feature() -> None:
    base = _two_sessions()
    p = F.panel(base, 20, (20,), (20,))
    # change every quote and trade after t = 40 in session 0: features up to t = 40 unchanged
    q = {k: v.copy() for k, v in base.quotes.items()}
    tr = {k: v.copy() for k, v in base.trades.items()}
    q["bid_size"][2], tr["shares"][1] = 99, 50
    changed = TapeData("X", q, tr, 0, 300, spans=base.span_array,
                       known_until=base.known_until)  # fmt: skip
    p2 = F.panel(changed, 20, (20,), (20,))
    early = p.ts <= 40
    assert np.array_equal(p.X[early], p2.X[early])
    assert not np.array_equal(p.X[~early], p2.X[~early])


def test_deeper_levels_use_only_closed_bins() -> None:
    t = _two_sessions()
    # bins of 20 ns from each span start: session 0 bins 0, 1 close at 20, 40; session 1 bin 0
    # closes at 220
    bins = {"session": np.array([0, 0, 1]), "bin": np.array([0, 1, 0]),
            "e1": np.array([100.0, 100.0, 100.0]), "e2": np.array([1.0, 2.0, 5.0]),
            "e3": np.array([10.0, 20.0, 50.0]), "n": np.ones(3)}  # fmt: skip
    p = F.panel(t, 20, (20,), (20,), bins=bins, bin_ns=20)
    # at t = 20 bin 0 closed in (0, 20]: 11; at 40, bin 1: 22; at 220, session 1's bin: 55.
    # Level 1 never enters, and session 0's bins never reach session 1.
    assert p.column("deep_ofi_2e-08s").tolist() == [11, 22, 0, 0, 55, 0, 0, 0]
