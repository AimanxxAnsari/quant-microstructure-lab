"""Trade signs and spreads (H2.1), on the Nasdaq ITCH day or the Kraken recording:

    uv run python -m quant_micro.studies.signs_study [--source kraken]   (or make signs)

ITCH: AAPL and MSFT on 30 July 2019, from the cached tape (``tape.extract``; the ITCH file
itself is in the git-ignored data/). Trades inside market hours with a true sign (visible
executions; hidden-order trades have no usable side). Kraken: BTC/USD and ETH/USD over the
recording's fixed window, from the cached tape (``kraken_tape``), every trade with the taker's
side as its true sign. Each execution (Kraken: each fill) is one trade, so an order that sweeps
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
from quant_micro.studies.sources import ITCH, Source, coverage, kraken_intro, parse_source
from quant_micro.studies.sources import window_text as _window
from quant_micro.tape import TapeData

DAY = "07302019"
SYMBOLS = ITCH.symbols
LAGS_MS = (0.0, 0.1, 1.0, 10.0, 100.0, 1000.0)
HORIZONS_S = (0.1, 1.0, 5.0, 30.0, 60.0, 300.0)
RULES = ("tick", "quote", "Lee-Ready")


def one_tick_share(t: TapeData) -> float:
    """Share of the analysed time the spread was one tick (two-sided quotes)."""
    q = t.quotes
    dur = signs.durations(t).astype(float)
    two = (q["bid"] > 0) & (q["ask"] > 0)
    one = two & (q["ask"] - q["bid"] == t.tick)
    return float(dur[one].sum() / dur[two].sum())


def spread_by_half(t: TapeData) -> list[dict[str, float]]:
    """For the first and second half of the window: the share of time at one tick and the
    time-weighted median spread in ticks (two-sided quotes)."""
    q = t.quotes
    dur = signs.durations(t).astype(float)
    two = (q["bid"] > 0) & (q["ask"] > 0) & (dur > 0)
    half = (t.open_ns + t.close_ns) // 2
    out = []
    for sel in (q["ts"] < half, q["ts"] >= half):
        m = two & sel
        sp, w = (q["ask"] - q["bid"])[m] / t.tick, dur[m]
        o = np.argsort(sp, kind="stable")
        med = float(sp[o][np.searchsorted(np.cumsum(w[o]) / w.sum(), 0.5)])
        out.append({"one_tick": float(w[sp == 1].sum() / w.sum()), "median_ticks": med})
    return out


def at_touch(t: TapeData, hours: np.ndarray) -> float:
    """Share of trades with a true sign filled at the prevailing best price on their side
    (the rest walked the book or traded inside the spread)."""
    tr = t.trades
    i = signs.prevailing(t)[hours]
    ok = (i >= 0) & (tr["sign"][hours] != 0)
    j = np.maximum(i, 0)
    best = np.where(tr["sign"][hours] > 0, t.quotes["ask"][j], t.quotes["bid"][j])
    return float(np.mean((tr["price"][hours] == best)[ok]))


def run_all(repo: Path, source: Source = ITCH) -> dict[str, Any]:
    out: dict[str, Any] = {"day": source.window, "source": source.key, "symbols": {}}
    for sym in source.symbols:
        t = source.load(repo, sym)
        _, hours = signs.market_hours(t)
        price, truth = t.trades["price"][hours].astype(float), t.trades["sign"][hours]
        session = t.trades["session"][hours]
        tick = signs.tick_rule(price, session)
        by_lag = {}
        for lag in LAGS_MS:
            mid = signs.mids(t, signs.prevailing(t, int(lag * 1e6)))[hours]
            guesses = (tick, signs.quote_rule(price, mid), signs.lee_ready(price, mid, session))
            by_lag[f"{lag:g}"] = {r: signs.accuracy(g, truth).__dict__
                                  for r, g in zip(RULES, guesses, strict=True)}  # fmt: skip
        sp = signs.spreads_bps(t, tuple(int(h * 1e9) for h in HORIZONS_S))
        out["symbols"][sym] = {
            "trades_in_hours": int(hours.sum()), "with_true_sign": int((truth != 0).sum()),
            "hidden": int(t.trades["hidden"][hours].sum()), "accuracy": by_lag,
            "quoted_spread_bps": signs.quoted_spread_bps(t), "spreads_bps": sp,
            "one_tick_share": one_tick_share(t), "coverage": coverage(t),
            "at_touch": at_touch(t, hours), "by_half": spread_by_half(t),
            **({"build": source.build_stats(repo, sym)} if source.key != "itch" else {}),
            "tick_bps": float(1e4 * t.tick / np.median(t.quotes["bid"] + t.quotes["ask"]) * 2),
        }  # fmt: skip
    return out


def _figure(res: dict[str, Any], t: plotting.Theme) -> plt.Figure:
    syms = tuple(res["symbols"])
    names = [s.split("/")[0] for s in syms]
    where = ("Nasdaq ITCH, 30 July 2019" if res["source"] == "itch"
             else "Kraken, 68 hours")  # fmt: skip
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))
    x = np.array([max(lag, 0.01) for lag in LAGS_MS])
    styles = dict(zip(syms, ("-", "--"), strict=True))
    for sym in syms:
        acc = res["symbols"][sym]["accuracy"]
        for i, rule in enumerate(RULES):
            y = [100 * acc[f"{lag:g}"][rule]["correct"] for lag in LAGS_MS]
            ax1.plot(x, y, styles[sym], marker="o", ms=3.5, color=t.series[i], lw=1.3,
                     label=f"{rule}, {sym.split('/')[0]}")  # fmt: skip
    ax1.set_xscale("log")
    ax1.set_xticks(x, ["exact"] + [f"{lag:g}" for lag in LAGS_MS[1:]])
    ax1.set_xlabel("quote lag (ms)")
    ax1.set_ylabel("trades classified correctly (%)")
    ax1.set_ylim(60, 108)
    plotting.title(ax1, "Trade-sign rules against the true aggressor",
                   f"solid {names[0]}, dashed {names[1]}; {where}", t)  # fmt: skip
    ax1.legend(loc="upper right", ncol=3, frameon=False, fontsize=7.5, labelcolor=t.ink2)
    for sym in syms:
        short = sym.split("/")[0]
        sp = res["symbols"][sym]["spreads_bps"]
        imp = [sp[f"impact_{int(h * 1e9)}"] for h in HORIZONS_S]
        rea = [sp[f"realised_{int(h * 1e9)}"] for h in HORIZONS_S]
        ax2.plot(HORIZONS_S, imp, styles[sym], marker="o", ms=3.5, color=t.series[0], lw=1.3,
                 label=f"impact, {short}")  # fmt: skip
        ax2.plot(HORIZONS_S, rea, styles[sym], marker="s", ms=3.5, color=t.series[1], lw=1.3,
                 label=f"realised spread, {short}")  # fmt: skip
        ax2.axhline(sp["effective"], color=t.series[2], lw=1.0, ls=styles[sym],
                    label=f"effective spread, {short}")  # fmt: skip
    ax2.axhline(0, color=t.baseline, lw=0.8)
    ax2.set_xscale("log")
    ax2.set_xlabel("horizon after the trade (s)")
    ax2.set_ylabel("bps of the mid")
    plotting.title(ax2, "Effective spread = realised spread + impact",
                   f"solid {names[0]}, dashed {names[1]}; trades with a true sign", t)  # fmt: skip
    top = max(max(res["symbols"][s]["spreads_bps"][f"impact_{int(h * 1e9)}"]
                  for h in HORIZONS_S) for s in syms)  # fmt: skip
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
    name = sym.split("/")[0]
    if not neg:
        return f"{name}: never negative"
    if len(neg) == len(HORIZONS_S):
        return f"{name}: negative at every horizon to {HORIZONS_S[-1]:g} s"
    return f"{name}: negative at {', '.join(f'{h:g} s' for h in neg)}"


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


def _tables(res: dict[str, Any]) -> tuple[str, str]:
    syms = tuple(res["symbols"])
    rows = []
    for sym in syms:
        acc = res["symbols"][sym]["accuracy"]
        for lag in LAGS_MS:
            a = acc[f"{lag:g}"]
            rows.append([sym, "exact" if lag == 0 else f"{lag:g} ms",
                         *(f"{100 * a[r]['correct']:.1f}" for r in RULES)])  # fmt: skip
    acc_table = md_table(["pair", "quote timing", *(f"{r} (% correct)" for r in RULES)], rows)
    srows = []
    for sym in syms:
        s, sp = res["symbols"][sym], res["symbols"][sym]["spreads_bps"]
        srows.append([sym, f"{s['quoted_spread_bps']:.3f}", f"{sp['effective']:.3f}",
                      *(_pair3(sp, h) for h in (1.0, 60.0, 300.0))])  # fmt: skip
    sp_table = md_table(["pair", "quoted", "effective", "realised / impact at 1 s",
                         "at 60 s", "at 300 s"], srows)  # fmt: skip
    return acc_table, sp_table


def _pair3(sp: dict[str, float], h: float) -> str:
    k = int(h * 1e9)
    return f"{sp[f'realised_{k}']:+.3f} / {sp[f'impact_{k}']:.3f} +- {sp[f'impact_se_{k}']:.3f}"


def readme_block_kraken(res: dict[str, Any], itch: dict[str, Any] | None) -> str:
    """The Kraken section; compares with the ITCH results in ``itch`` where given."""
    b, e = res["symbols"]["BTC/USD"], res["symbols"]["ETH/USD"]
    acc_table, sp_table = _tables(res)
    lr0 = [100 * s["accuracy"]["0"]["Lee-Ready"]["correct"] for s in (b, e)]
    lr1 = [100 * s["accuracy"]["1000"]["Lee-Ready"]["correct"] for s in (b, e)]
    tk = [100 * s["accuracy"]["0"]["tick"]["correct"] for s in (b, e)]
    one = [100 * s["one_tick_share"] for s in (b, e)]
    ticks = [s["quoted_spread_bps"] / s["tick_bps"] for s in (b, e)]
    wrong = [s["accuracy"]["0"]["Lee-Ready"]["trades"]
             * (1 - s["accuracy"]["0"]["Lee-Ready"]["correct"]) for s in (b, e)]  # fmt: skip
    touch = [100 * s["at_touch"] for s in (b, e)]
    q = [s["quoted_spread_bps"] for s in (b, e)]
    eff = [s["spreads_bps"]["effective"] for s in (b, e)]
    lines = [
        f"- With the quote taken exactly (by arrival order: Kraken sends each trade just "
        f"before the book update it causes) Lee-Ready is right on {lr0[0]:.2f}% (BTC) and "
        f"{lr0[1]:.2f}% (ETH) of trades ({wrong[0]:.0f} and {wrong[1]:.0f} wrong), and the "
        f"tick rule, which ignores quotes, on {tk[0]:.1f}% and {tk[1]:.1f}%. With quotes "
        f"lagged by a second Lee-Ready falls to {lr1[0]:.1f}% and {lr1[1]:.1f}%"
        + _vs_itch_lag(itch)
        + ".",
        f"- The spread was a single tick {one[0]:.1f}% (BTC) and {one[1]:.1f}% (ETH) of the "
        f"time, with a time-weighted mean of {q[0]:.3f} and {q[1]:.3f} bps ({ticks[0]:.1f} and "
        f"{ticks[1]:.1f} ticks)" + _vs_itch_spread(itch) + ". " + _halves(b, e),
        f"- Only {touch[0]:.0f}% (BTC) and {touch[1]:.0f}% (ETH) of fills happen at the best "
        f"price; the rest are parts of orders that walk the book, so the effective spread "
        f"({eff[0]:.3f} and {eff[1]:.3f} bps) is many times the quoted one. The realised "
        f"spread was {_negative(res, 'BTC/USD')}; {_negative(res, 'ETH/USD')}: where it is "
        "negative, liquidity providers lost to the takers on average at that horizon.",
    ]
    fig = plotting.picture_md("reports/figures/signs-kraken.png", "Trade signs, Kraken")
    n = ", ".join(
        f"{s.split('/')[0]} {res['symbols'][s]['with_true_sign']:,}" for s in res["symbols"]
    )
    cov = {s: res["symbols"][s]["coverage"] for s in res["symbols"]}
    note = (f"Every Kraken trade carries the taker's side, so every trade has a true sign: {n} "
            f"trades (each fill counts as one). {_build_text(res)}")  # fmt: skip
    return f"""
{kraken_intro("signs_study", cov, note)}

{fig}

{acc_table}

Spreads in basis points of the mid, as above (three decimals: one BTC tick is about
{b["tick_bps"]:.3f} bps, one ETH tick {e["tick_bps"]:.3f} bps):

{sp_table}

{chr(10).join(lines)}
- {_window(cov)} on two pairs at one venue: enough to measure these rules precisely, not to say
  how they behave on other venues, in other weeks or in a crash.
"""


def _build_text(res: dict[str, Any]) -> str:
    """What building the tape found: checks, drops and timestamp repairs, from its counts."""
    st = {s.split("/")[0]: res["symbols"][s]["build"] for s in res["symbols"]}
    msgs = sum(int(v["verified"]) for v in st.values())
    bad = sum(int(v["mismatched"]) for v in st.values())
    drop = " and ".join(f"{int(v['dropped_trades'])} ({s})" for s, v in st.items())
    fix = " and ".join(f"{int(v['ts_repairs']):,} ({s})" for s, v in st.items())
    most = max(float(v["max_repair_ms"]) for v in st.values())
    return (
        f"Building the tape checked {msgs:,} book messages against Kraken's checksum again "
        f"({bad} mismatched), dropped {drop} trades that arrived while a book was being "
        f"resynced, and raised {fix} exchange timestamps that were earlier than the one "
        f"before, by at most {most * 1000:.0f} microseconds."
    )


def _halves(b: dict[str, Any], e: dict[str, Any]) -> str:
    """How the spread differs between the two halves of the window."""
    h = [[100 * x["one_tick"] for x in s["by_half"]] for s in (b, e)]
    m = [[x["median_ticks"] for x in s["by_half"]] for s in (b, e)]
    text = (f"In the first half of the window it was one tick {h[0][0]:.0f}% (BTC) and "
            f"{h[1][0]:.0f}% (ETH) of the time, in the second half {h[0][1]:.0f}% and "
            f"{h[1][1]:.0f}%, with median spreads of {m[0][0]:.0f} and {m[1][0]:.0f} ticks, "
            f"then {m[0][1]:.0f} and {m[1][1]:.0f}.")  # fmt: skip
    if min(h[0][0] - h[0][1], h[1][0] - h[1][1]) > 20:
        text += (
            " The books widened for long stretches from about the middle of the window "
            "on; every message still matched Kraken's checksum, so this is the book Kraken "
            "published, and the recording cannot say why."
        )
    return text


def _vs_itch_lag(itch: dict[str, Any] | None) -> str:
    if itch is None:
        return ""
    lr1 = [100 * s["accuracy"]["1000"]["Lee-Ready"]["correct"] for s in itch["symbols"].values()]
    return f" (AAPL and MSFT: {min(lr1):.1f} to {max(lr1):.1f}% at the same lag)"


def _vs_itch_spread(itch: dict[str, Any] | None) -> str:
    if itch is None:
        return ""
    iq = [s["quoted_spread_bps"] for s in itch["symbols"].values()]
    return f"; AAPL and MSFT quoted {min(iq):.2f} to {max(iq):.2f} bps"


def run(repo: Path, source: Source = ITCH) -> dict[str, Any]:
    res = run_all(repo, source)
    tag = "" if source.key == "itch" else f"-{source.key}"
    plotting.save_light_dark(lambda t: _figure(res, t),
                             repo / "reports" / "figures" / f"signs{tag}.png")  # fmt: skip
    (repo / "reports" / f"signs{tag}.json").write_text(json.dumps(res, indent=2) + "\n")
    if source.key == "itch":
        inject_file(repo / "README.md", "SIGNS", readme_block(res))
    else:
        itch = repo / "reports" / "signs.json"
        prior = json.loads(itch.read_text()) if itch.exists() else None
        inject_file(repo / "README.md", "SIGNS_KRAKEN", readme_block_kraken(res, prior))
    return res


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[3], parse_source(None, __doc__))
