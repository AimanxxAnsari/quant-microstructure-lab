"""Features and targets for short-horizon prediction (H3), on a clock grid.

Rows are times t on a grid of ``step_ns`` inside each session's span, from its start. At each t
the features use only data at or before t, and every look-back window lies inside the same
session (rows whose longest window would reach back past the span start are left out):

* ``spread_bps``: the quoted spread in bps of the mid;
* ``imbalance``: Qb / (Qb + Qa) - 1/2 at the best quotes;
* ``ofi_<w>``: order-flow imbalance at the best quotes over (t - w, t] (``ofi.contributions``);
* ``flow_<w>``: signed traded size (true signs) over (t - w, t];
* ``ret_<w>``: the mid's change over (t - w, t], bps;
* ``deep_ofi_<w>`` (when per-level bins are given): OFI of levels 2 and deeper over the bins
  that closed within (t - w, t]; a bin closes at its end, so the newest second may be missing,
  but nothing later than t is used.

Targets: the mid's change from t to t + h, in bps (NaN past the point where the session's book
is known). Mids are 1e4 log(mid). Sizes are shares or coins, as in the tape.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from quant_micro.errors import DataInputError, InvalidParameterError
from quant_micro.ofi import contributions
from quant_micro.signs import mids, quote_at
from quant_micro.tape import TapeData

Array = np.ndarray
S = 1_000_000_000


@dataclass(frozen=True)
class Panel:
    ts: Array  # grid times, ns
    session: Array
    names: tuple[str, ...]
    X: Array  # (rows, features)
    targets: dict[str, Array]  # "<h>s" -> mid change t -> t + h, bps
    mid_bps: Array  # 1e4 log(mid) at t

    def column(self, name: str) -> Array:
        out: Array = self.X[:, self.names.index(name)]
        return out


def grid(tape: TapeData, step_ns: int, lookback_ns: int = 0) -> tuple[Array, Array]:
    """Times on steps of ``step_ns`` inside each span, starting ``lookback_ns`` after its
    start (so look-back windows stay inside it), and their sessions."""
    if step_ns <= 0 or lookback_ns < 0:
        raise InvalidParameterError("need a positive step and a non-negative look-back")
    ts, ss = [], []
    for s, (a, b) in enumerate(tape.span_array):
        g = np.arange(a + lookback_ns, b, step_ns)
        ts.append(g)
        ss.append(np.full(g.size, s))
    return np.concatenate(ts).astype(np.int64), np.concatenate(ss).astype(np.int64)


def _cum_at(times: Array, values: Array, at: Array) -> Array:
    """Sum of ``values`` over events with time <= each of ``at`` (events in time order)."""
    c = np.concatenate([[0.0], np.cumsum(values, dtype=float)])
    out: Array = c[np.searchsorted(times, at, side="right")]
    return out


def _windowed(times: Array, values: Array, t: Array, w: int) -> Array:
    """Sum of ``values`` over events in (t - w, t]."""
    out: Array = _cum_at(times, values, t) - _cum_at(times, values, t - w)
    return out


def _mid_bps(tape: TapeData, t: Array, session: Array) -> Array:
    out: Array = 1e4 * np.log(mids(tape, quote_at(tape, t, session)))
    return out


def _deep_ofi(tape: TapeData, bins: dict[str, Array], t: Array, session: Array, w: int,
              bin_ns: int) -> Array:  # fmt: skip
    """OFI of levels 2 and deeper over bins that closed within (t - w, t]."""
    deep = sum(bins[c] for c in bins if c.startswith("e") and c != "e1")
    start = tape.span_array[bins["session"], 0]
    end = start + (bins["bin"] + 1) * bin_ns  # a bin is known once it has closed
    order = np.argsort(end, kind="stable")
    end, deep, bsess = end[order], np.asarray(deep, float)[order], bins["session"][order]
    out = np.empty(t.size)
    for s in np.unique(session):  # cumulative sums per session, so nothing crosses a break
        rows, mine = session == s, bsess == s
        out[rows] = _windowed(end[mine], deep[mine], t[rows], w)
    return out


def panel(tape: TapeData, step_ns: int, windows_ns: tuple[int, ...],
          horizons_ns: tuple[int, ...], bins: dict[str, Array] | None = None,
          bin_ns: int = S) -> Panel:  # fmt: skip
    """The feature and target table on a grid of ``step_ns`` (see the module notes)."""
    if not windows_ns or min(windows_ns) <= 0 or not horizons_ns or min(horizons_ns) <= 0:
        raise InvalidParameterError("windows and horizons must be positive")
    t, sess = grid(tape, step_ns, max(windows_ns))
    q, tr = tape.quotes, tape.trades
    i = quote_at(tape, t, sess)
    j = np.maximum(i, 0)
    bid, ask = q["bid"][j].astype(float), q["ask"][j].astype(float)
    qb, qa = q["bid_size"][j].astype(float), q["ask_size"][j].astype(float)
    ok = (i >= 0) & (bid > 0) & (ask > 0) & (qb + qa > 0)
    if not ok.any():
        raise DataInputError("no grid time with a two-sided book")
    t, sess, bid, ask, qb, qa = t[ok], sess[ok], bid[ok], ask[ok], qb[ok], qa[ok]
    mid = 1e4 * np.log((bid + ask) / 2)
    cols: dict[str, Array] = {"spread_bps": 1e4 * (ask - bid) / ((ask + bid) / 2),
                              "imbalance": qb / (qb + qa) - 0.5}  # fmt: skip
    e = contributions(q)
    signed = (tr["sign"] * tr["shares"]).astype(float)
    signed[tr["sign"] == 0] = 0.0  # hidden ITCH trades carry no side
    for w in windows_ns:
        tag = f"{w / S:g}s"
        cols[f"ofi_{tag}"] = _windowed(q["ts"], e, t, w)
        cols[f"flow_{tag}"] = _windowed(tr["ts"], signed, t, w)
        cols[f"ret_{tag}"] = mid - _mid_bps(tape, t - w, sess)
        if bins is not None:
            cols[f"deep_ofi_{tag}"] = _deep_ofi(tape, bins, t, sess, w, bin_ns)
    targets = {f"{h / S:g}s": _mid_bps(tape, t + h, sess) - mid for h in horizons_ns}
    names = tuple(cols)
    return Panel(t, sess, names, np.column_stack([cols[n] for n in names]), targets, mid)
