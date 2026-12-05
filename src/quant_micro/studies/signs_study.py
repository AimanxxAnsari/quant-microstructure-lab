"""Trade signs and spreads on a Nasdaq ITCH day (H2.1):

    uv run python -m quant_micro.studies.signs_study   (or make signs)

AAPL and MSFT on 30 July 2019, from the cached tape (``tape.extract``; the ITCH file itself is
in the git-ignored data/). Trades inside market hours with a true sign (visible executions;
hidden-order trades have no usable side). Each execution is one trade, so an order that sweeps
several resting orders counts several times.

1. Tick rule, quote rule and Lee-Ready against the true aggressor, with the prevailing quote
   taken exactly (message order) and then lagged by 1 ms to 1 s, as in older data stamped to
   the second.
2. Quoted (time-weighted), effective, realised and impact spreads, at horizons from 0.1 s to
   5 minutes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from quant_micro import plotting, signs
from quant_micro.reporting import inject_file, md_table
from quant_micro.tape import extract, load

DAY = "07302019"
SYMBOLS = ("AAPL", "MSFT")
LAGS_MS = (0.0, 0.1, 1.0, 10.0, 100.0, 1000.0)
HORIZONS_S = (0.1, 1.0, 5.0, 30.0, 60.0, 300.0)
RULES = ("tick", "quote", "Lee-Ready")


def run_all(repo: Path) -> dict[str, Any]:
    tape_dir = repo / "data" / "itch" / "tape" / DAY
    extract(repo / "data" / "itch" / f"{DAY}.NASDAQ_ITCH50.gz", SYMBOLS, tape_dir)
    out: dict[str, Any] = {"day": "2019-07-30", "symbols": {}}
    for sym in SYMBOLS:
        t = load(tape_dir, sym)
        _, hours = signs.market_hours(t)
        price, truth = t.trades["price"][hours].astype(float), t.trades["sign"][hours]
        tick = signs.tick_rule(price)
        by_lag = {}
        for lag in LAGS_MS:
            mid = signs.mids(t, signs.prevailing(t, int(lag * 1e6)))[hours]
            guesses = (tick, signs.quote_rule(price, mid), signs.lee_ready(price, mid))
            by_lag[f"{lag:g}"] = {r: signs.accuracy(g, truth).__dict__
                                  for r, g in zip(RULES, guesses, strict=True)}  # fmt: skip
        sp = signs.spreads_bps(t, tuple(int(h * 1e9) for h in HORIZONS_S))
        out["symbols"][sym] = {
            "trades_in_hours": int(hours.sum()), "with_true_sign": int((truth != 0).sum()),
            "hidden": int(t.trades["hidden"][hours].sum()), "accuracy": by_lag,
            "quoted_spread_bps": signs.quoted_spread_bps(t), "spreads_bps": sp,
        }  # fmt: skip
    return out


def _figure(res: dict[str, Any], t: plotting.Theme) -> plt.Figure:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))
    x = np.array([max(lag, 0.01) for lag in LAGS_MS])
    styles = {"AAPL": "-", "MSFT": "--"}
    for sym in SYMBOLS:
        acc = res["symbols"][sym]["accuracy"]
        for i, rule in enumerate(RULES):
            y = [100 * acc[f"{lag:g}"][rule]["correct"] for lag in LAGS_MS]
            ax1.plot(x, y, styles[sym], marker="o", ms=3.5, color=t.series[i], lw=1.3,
                     label=f"{rule}, {sym}")  # fmt: skip
    ax1.set_xscale("log")
    ax1.set_xticks(x, ["exact"] + [f"{lag:g}" for lag in LAGS_MS[1:]])
    ax1.set_xlabel("quote lag (ms)")
    ax1.set_ylabel("trades classified correctly (%)")
    ax1.set_ylim(60, 108)
    plotting.title(ax1, "Trade-sign rules against the true aggressor",
                   "solid AAPL, dashed MSFT; Nasdaq ITCH, 30 July 2019", t)  # fmt: skip
    ax1.legend(loc="upper right", ncol=3, frameon=False, fontsize=7.5, labelcolor=t.ink2)
    for sym in SYMBOLS:
        sp = res["symbols"][sym]["spreads_bps"]
        imp = [sp[f"impact_{int(h * 1e9)}"] for h in HORIZONS_S]
        rea = [sp[f"realised_{int(h * 1e9)}"] for h in HORIZONS_S]
        ax2.plot(HORIZONS_S, imp, styles[sym], marker="o", ms=3.5, color=t.series[0], lw=1.3,
                 label=f"impact, {sym}")  # fmt: skip
        ax2.plot(HORIZONS_S, rea, styles[sym], marker="s", ms=3.5, color=t.series[1], lw=1.3,
                 label=f"realised spread, {sym}")  # fmt: skip
        ax2.axhline(sp["effective"], color=t.series[2], lw=1.0, ls=styles[sym],
                    label=f"effective spread, {sym}")  # fmt: skip
    ax2.axhline(0, color=t.baseline, lw=0.8)
    ax2.set_xscale("log")
    ax2.set_xlabel("horizon after the trade (s)")
    ax2.set_ylabel("bps of the mid")
    plotting.title(ax2, "Effective spread = realised spread + impact",
                   "solid AAPL, dashed MSFT; trades with a true sign", t)  # fmt: skip
    top = max(max(res["symbols"][s]["spreads_bps"][f"impact_{int(h * 1e9)}"]
                  for h in HORIZONS_S) for s in SYMBOLS)  # fmt: skip
    ax2.set_ylim(top=top * 1.9)
    ax2.legend(loc="upper left", ncol=2, frameon=False, fontsize=7.5, labelcolor=t.ink2)
    fig.tight_layout()
    return fig


def _pair(sp: dict[str, float], h: float) -> str:
    k = int(h * 1e9)
    return f"{sp[f'realised_{k}']:+.2f} / {sp[f'impact_{k}']:.2f} +- {sp[f'impact_se_{k}']:.2f}"


def _negative(res: dict[str, Any], sym: str) -> str:
    sp = res["symbols"][sym]["spreads_bps"]
    neg = [h for h in HORIZONS_S if sp[f"realised_{int(h * 1e9)}"] < 0]
    if not neg:
        return f"{sym}: never negative"
    if len(neg) == len(HORIZONS_S):
        return f"{sym}: negative at every horizon to {HORIZONS_S[-1]:g} s"
    return f"{sym}: negative at {', '.join(f'{h:g} s' for h in neg)}"


def readme_block(res: dict[str, Any]) -> str:
    rows = []
    for sym in SYMBOLS:
        acc = res["symbols"][sym]["accuracy"]
        for lag in LAGS_MS:
            a = acc[f"{lag:g}"]
            rows.append([sym, "exact" if lag == 0 else f"{lag:g} ms",
                         *(f"{100 * a[r]['correct']:.1f}" for r in RULES)])  # fmt: skip
    acc_table = md_table(["stock", "quote timing", *(f"{r} (% correct)" for r in RULES)], rows)
    srows = []
    for sym in SYMBOLS:
        s, sp = res["symbols"][sym], res["symbols"][sym]["spreads_bps"]
        srows.append([sym, f"{s['quoted_spread_bps']:.2f}", f"{sp['effective']:.2f}",
                      *(_pair(sp, h) for h in (1.0, 60.0, 300.0))])  # fmt: skip
    sp_table = md_table(["stock", "quoted", "effective", "realised / impact at 1 s",
                         "at 60 s", "at 300 s"], srows)  # fmt: skip
    a0, a1 = res["symbols"]["AAPL"]["accuracy"], res["symbols"]["MSFT"]["accuracy"]
    lr0 = [100 * a["0"]["Lee-Ready"]["correct"] for a in (a0, a1)]
    lr1 = [100 * a["1000"]["Lee-Ready"]["correct"] for a in (a0, a1)]
    tk = [100 * a["0"]["tick"]["correct"] for a in (a0, a1)]
    s0 = res["symbols"]["AAPL"]
    fig = plotting.picture_md("reports/figures/signs.png", "Trade signs and spreads")
    n = ", ".join(f"{s} {res['symbols'][s]['with_true_sign']:,}" for s in SYMBOLS)
    return f"""
Generated by `uv run python -m quant_micro.studies.signs_study` from the Nasdaq ITCH 5.0 day of
{res["day"]} (the ITCH file is a free Nasdaq download, kept out of the repository). Every
execution names the resting order it hit, so the true aggressor is known: a resting buy
executed means a seller-initiated trade. Trades inside market hours with a true sign: {n}
(hidden-order trades, {s0["hidden"]:,} for AAPL, carry no usable side and are left out). Each
execution counts as one trade.

{fig}

{acc_table}

- With the quote taken exactly (by message order) Lee-Ready is right on {lr0[0]:.1f}% (AAPL)
  and {lr0[1]:.1f}% (MSFT) of trades; the tick rule, which ignores quotes, on {tk[0]:.1f}% and
  {tk[1]:.1f}%. Lagging the quotes by one second, as in data stamped to the second, brings
  Lee-Ready down to {lr1[0]:.1f}% and {lr1[1]:.1f}%, in the 79 to 85% range reported for
  data stamped to the second. On this day quote timing, not the rule, explains most of the
  gap.

Spreads in basis points of the mid, for trades with a true sign d at price P and prevailing mid
M: effective $2d(P - M)/M$, impact $2d(M_\\tau - M)/M$, realised = effective minus impact.

{sp_table}

Impact is shown with a naive standard error (trades in a sweep share one mid path, so the real
uncertainty is larger, more so at long horizons; this is one day).

- Where impact exceeds the effective spread, the mid moved against the liquidity provider by
  more than the spread it earned, so the realised spread is negative: providing liquidity lost
  money on average at that horizon. On this day the realised spread was
  {_negative(res, "AAPL")}; {_negative(res, "MSFT")}.
"""


def run(repo: Path) -> dict[str, Any]:
    res = run_all(repo)
    plotting.save_light_dark(lambda t: _figure(res, t), repo / "reports" / "figures" / "signs.png")
    (repo / "reports" / "signs.json").write_text(json.dumps(res, indent=2) + "\n")
    inject_file(repo / "README.md", "SIGNS", readme_block(res))
    return res


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[3])
