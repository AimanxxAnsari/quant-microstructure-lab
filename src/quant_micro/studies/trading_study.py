"""Does the short-horizon prediction pay as a taker after the spread, fees and latency (H3.3)?

    uv run python -m quant_micro.studies.trading_study [--source kraken]   (after make predict)

Uses the out-of-sample predictions cached by ``prediction_study``. For holding periods of 1 s
and 10 s (the horizon each prediction was made for), latencies of 0 to 1000 ms and thresholds
of 0 to 5 bps, the taker rule of ``backtest.taker_trades``; reported: the mid's move in the
trade's direction (the edge before the spread), the gross result after paying the spread both
ways, and the break-even fee per side. A threshold counts as the best only with at least
``MIN_TRADES`` trades, and it is picked after seeing the results, so it is an optimistic bound.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq

from quant_micro import backtest as B
from quant_micro import plotting
from quant_micro.reporting import inject_file, md_table
from quant_micro.studies import prediction_study as PS
from quant_micro.studies.sources import ITCH, Source, coverage, kraken_intro, parse_source
from quant_micro.studies.sources import window_text as _window

S = 1_000_000_000
MS = 1_000_000
HOLDS = ("1s", "10s")
LATENCIES_MS = (0, 10, 50, 100, 250, 1000)
THRESHOLDS_BPS = (0.0, 0.25, 0.5, 1.0, 2.0, 5.0)
MODELS = ("ols", "gbm")
MIN_TRADES = 100
MEASURED_MS = (27, 231)  # Kraken delay, median and 99th percentile (data-quality study)
NASDAQ_TAKER = 0.003  # $ per share, the Reg NMS access-fee cap in 2019
KRAKEN_TAKER_BPS = {"entry tier": 80.0, "$100K+ a month": 25.0, "top tier": 9.0}


def _cell(tr: B.Trades) -> dict[str, float]:
    return {"n": tr.n, "mid": float(np.mean(tr.mid_bps)) if tr.n else float("nan"),
            "gross": float(np.mean(tr.gross_bps)) if tr.n else float("nan"),
            "breakeven": tr.breakeven_fee_bps(),
            "price": float(np.mean(tr.price)) if tr.n else float("nan")}  # fmt: skip


def run_all(repo: Path, source: Source = ITCH) -> dict[str, Any]:
    out: dict[str, Any] = {"day": source.window, "source": source.key, "symbols": {}}
    for sym in source.symbols:
        path = PS.cache_path(repo, source, sym)
        if not path.exists():
            raise FileNotFoundError(f"no cached predictions for {sym}: run make predict first")
        t = source.load(repo, sym)
        c = {k: np.asarray(v) for k, v in pq.read_table(path).to_pydict().items()}
        res: dict[str, Any] = {"coverage": coverage(t)}
        for model in MODELS:
            for hold in HOLDS:
                h = int(float(hold[:-1]) * S)
                pred = c[f"{model}_{hold}"].astype(float)
                grid = {f"{lat}": {f"{th:g}": _cell(B.taker_trades(t, c["ts"], c["session"],
                                                                   pred, h, lat * MS, th))
                                   for th in THRESHOLDS_BPS}
                        for lat in LATENCIES_MS}  # fmt: skip
                res[f"{model}_{hold}"] = grid
        out["symbols"][sym] = res
    return out


def best(grid: dict[str, Any], lat: int) -> tuple[str, dict[str, float]] | None:
    """The threshold with the highest gross result among those with enough trades."""
    cells = [(th, c) for th, c in grid[f"{lat}"].items() if c["n"] >= MIN_TRADES]
    return max(cells, key=lambda x: x[1]["gross"]) if cells else None


def _fee_text(res: dict[str, Any]) -> str:
    if res["source"] == "itch":
        price = np.nanmean([res["symbols"][s]["ols_1s"]["0"]["0"]["price"] for s in res["symbols"]])
        return (
            f"Nasdaq's taker fee then, ${NASDAQ_TAKER} a share, is about "
            f"{1e4 * NASDAQ_TAKER / price:.2f} bps a side at these prices"
        )
    tiers = ", ".join(f"{v:g} bps ({k})" for k, v in KRAKEN_TAKER_BPS.items())
    return f"Kraken Pro's spot taker fee is {tiers} a side (kraken.com/pro/fees, December 2026)"


def _table(res: dict[str, Any]) -> str:
    rows = []
    for sym in res["symbols"]:
        for hold in HOLDS:
            for lat in (0, 50, 250):
                g = res["symbols"][sym][f"ols_{hold}"]
                z = g[f"{lat}"]["0"]
                b = best(g, lat)
                rows.append([sym, hold.replace("s", " s"), f"{lat} ms", f"{z['n']:,}",
                             f"{z['mid']:+.2f}", f"{z['gross']:+.2f}",
                             f"{b[0]} bps: {b[1]['gross']:+.2f} ({b[1]['n']:,})" if b else "none",
                             f"{b[1]['breakeven']:+.2f}" if b else "n/a"])  # fmt: skip
    first = "stock" if res["source"] == "itch" else "pair"
    return md_table([first, "hold", "latency", "trades, every signal",
                     "mid move in the trade's favour (bps)", "after the spread (bps)",
                     f"best threshold, after the spread (trades; at least {MIN_TRADES})",
                     "break-even fee per side (bps)"], rows)  # fmt: skip


def _summary(res: dict[str, Any]) -> list[str]:
    """Commentary computed from the grid."""
    syms = tuple(res["symbols"])
    positive = [(s.split("/")[0], m, hold, lat, th, c["n"], c["gross"])
                for s in syms for m in MODELS for hold in HOLDS for lat in LATENCIES_MS
                for th, c in res["symbols"][s][f"{m}_{hold}"][f"{lat}"].items()
                if c["n"] >= MIN_TRADES and c["gross"] > 0]  # fmt: skip
    cells = sum(1 for s in syms for m in MODELS for hold in HOLDS for lat in LATENCIES_MS
                for c in res["symbols"][s][f"{m}_{hold}"][f"{lat}"].values()
                if c["n"] >= MIN_TRADES)  # fmt: skip
    mids = [res["symbols"][s]["ols_1s"]["0"]["0"]["mid"] for s in syms]
    out = [
        f"- The predictions are real: trading every signal at zero latency, the mid moves "
        f"{min(mids):+.2f} to {max(mids):+.2f} bps in the trade's favour over a second. "
        "But paying the spread both ways costs more than that."
    ]
    if not positive:
        out.append(
            f"- Of the {cells} combinations of model, holding period, latency and "
            f"threshold with at least {MIN_TRADES} trades, none makes money even before "
            "fees: every break-even fee is negative, so a taker would need to be paid to "
            f"trade. {_fee_text(res)}, which only adds to the loss."
        )
    else:
        top = max(positive, key=lambda x: x[6])
        out.append(
            f"- {len(positive)} of {cells} combinations with at least {MIN_TRADES} trades "
            f"make money before fees; the best, {top[0]} with {top[1]} held {top[2]} at "
            f"{top[3]} ms and {top[4]} bps, earns {top[6]:+.2f} bps over {top[5]:,} trades "
            f"before fees, picked after the fact. {_fee_text(res)}."
        )
    lat_drop = [
        res["symbols"][s]["ols_1s"]["0"]["0"]["mid"]
        - res["symbols"][s]["ols_1s"]["1000"]["0"]["mid"]
        for s in syms
    ]
    out.append(
        f"- Latency eats the edge before the spread: from 0 to 1000 ms the mid move per "
        f"1 s trade falls by {min(lat_drop):.2f} to {max(lat_drop):.2f} bps."
    )
    big = []
    for s in syms:
        g = res["symbols"][s]["ols_1s"]["0"]
        enough = [float(th) for th, c in g.items() if c["n"] >= MIN_TRADES]
        hi = f"{max(enough):g}"
        if max(enough) > 0 and g[hi]["gross"] < g["0"]["gross"]:
            big.append(
                f"{s.split('/')[0]} ({g['0']['gross']:+.2f} bps at every signal, "
                f"{g[hi]['gross']:+.2f} above {hi} bps)"
            )
    if big:
        out.append(
            f"- Demanding a bigger predicted move makes the 1 s result worse, not better, "
            f"for {' and '.join(big)}: big predictions come when the spread is wide, so "
            "the trade crosses a wider spread when the model is most confident."
        )
    return out


def _figure(res: dict[str, Any], t: plotting.Theme) -> plt.Figure:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))
    x = np.array([max(v, 1) for v in LATENCIES_MS], float)
    for i, sym in enumerate(res["symbols"]):
        name = sym.split("/")[0]
        for hold, ls in zip(HOLDS, ("-", "--"), strict=True):
            g = res["symbols"][sym][f"ols_{hold}"]
            ax1.plot(x, [g[f"{lat}"]["0"]["mid"] for lat in LATENCIES_MS], ls, marker="o",
                     ms=3.5, color=t.series[i], lw=1.4, label=f"{name}, held {hold}")  # fmt: skip
            ax2.plot(x, [g[f"{lat}"]["0"]["gross"] for lat in LATENCIES_MS], ls, marker="o",
                     ms=3.5, color=t.series[i], lw=1.4, label=f"{name}, held {hold}")  # fmt: skip
    for ax in (ax1, ax2):
        ax.set_xscale("log")
        ax.set_xticks(x, ["0"] + [f"{v}" for v in LATENCIES_MS[1:]])
        ax.minorticks_off()
        ax.axhline(0, color=t.baseline, lw=0.8)
        ax.set_xlabel("latency (ms)")
        if res["source"] != "itch":
            for ms in MEASURED_MS:
                ax.axvline(ms, color=t.grid, lw=1.2, zorder=0)
    lo1 = min(min(line.get_ydata()) for line in ax1.get_lines() if len(line.get_ydata()) > 2)
    hi1 = max(max(line.get_ydata()) for line in ax1.get_lines() if len(line.get_ydata()) > 2)
    ax1.set_ylim(min(lo1, 0) - 0.3 * (hi1 - min(lo1, 0)), hi1 + 0.8 * (hi1 - min(lo1, 0)))
    lo2 = min(min(line.get_ydata()) for line in ax2.get_lines() if len(line.get_ydata()) > 2)
    ax2.set_ylim(lo2 * 1.5, -lo2 * 1.0)
    ax1.set_ylabel("mid move in the trade's favour (bps)")
    ax2.set_ylabel("per round trip after the spread, before fees (bps)")
    sub = ("every signal; grey: measured delay, median and 99%" if res["source"] != "itch"
           else "every signal, least squares")  # fmt: skip
    plotting.title(ax1, "The edge before the spread", sub, t)
    plotting.title(ax2, "After paying the spread", "below 0 loses before any fee", t)
    for ax in (ax1, ax2):
        ax.legend(loc="upper right", ncol=2, frameon=False, fontsize=7.5, labelcolor=t.ink2)
    fig.tight_layout()
    return fig


def _intro(res: dict[str, Any]) -> str:
    return (
        f"Each signal from the least-squares model (LightGBM in `reports/`) is traded by "
        f"crossing the spread after a latency and crossing back after the holding period; "
        f"trades never overlap. Thresholds from 0 to 5 bps; a threshold counts only with at "
        f"least {MIN_TRADES} trades, and the best one is chosen after seeing the results, "
        "so it is an optimistic bound. Gross results are per round trip in bps of the mid; "
        "a round trip pays the fee twice, so the break-even fee per side is half the gross."
    )


def readme_block(res: dict[str, Any]) -> str:
    fig = plotting.picture_md("reports/figures/trading.png", "Trading after fees and latency")
    return f"""
Generated by `uv run python -m quant_micro.studies.trading_study` from the out-of-sample
predictions above (Nasdaq ITCH day of {res["day"]}). {_intro(res)}

{fig}

{_table(res)}

{chr(10).join(_summary(res))}
- One day and a simple rule: a passive strategy that earns the spread instead of paying it is
  a different problem (queue position, adverse selection) and is left for H4.
"""


def readme_block_kraken(res: dict[str, Any], itch: dict[str, Any] | None) -> str:
    cov = {s: res["symbols"][s]["coverage"] for s in res["symbols"]}
    fig = plotting.picture_md("reports/figures/trading-kraken.png", "Trading, Kraken")
    comp = ""
    if itch is not None:
        g = [itch["symbols"][s]["ols_1s"]["0"]["0"]["gross"] for s in itch["symbols"]]
        comp = (
            f"\n- On the ITCH day the same rule lost {-max(g):.2f} to {-min(g):.2f} bps a "
            "round trip at zero latency before fees: the spread defeats it in both markets."
        )
    note = (
        f"{_intro(res)} The measured delay from Kraken to this machine was {MEASURED_MS[0]} ms "
        f"at the median and {MEASURED_MS[1]} ms at the 99th percentile."
    )
    return f"""
{kraken_intro("trading_study", cov, note)}

{fig}

{_table(res)}

{chr(10).join(_summary(res))}{comp}
- {_window(cov)} of one venue and one simple rule; a passive strategy that earns the spread
  (Kraken's maker fee falls to zero at the top tier) is a different problem, left for H4.
"""


def run(repo: Path, source: Source = ITCH) -> dict[str, Any]:
    res = run_all(repo, source)
    tag = "" if source.key == "itch" else f"-{source.key}"
    plotting.save_light_dark(lambda t: _figure(res, t),
                             repo / "reports" / "figures" / f"trading{tag}.png")  # fmt: skip
    (repo / "reports" / f"trading{tag}.json").write_text(json.dumps(res, indent=2) + "\n")
    if source.key == "itch":
        inject_file(repo / "README.md", "TRADING", readme_block(res))
    else:
        prior_path = repo / "reports" / "trading.json"
        prior = json.loads(prior_path.read_text()) if prior_path.exists() else None
        inject_file(repo / "README.md", "TRADING_KRAKEN", readme_block_kraken(res, prior))
    return res


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[3], parse_source(None, __doc__))
