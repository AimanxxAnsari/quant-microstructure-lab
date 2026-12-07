"""Intraday patterns (H2.6), on the Nasdaq ITCH day or the Kraken recording:

    uv run python -m quant_micro.studies.seasonality_study [--source kraken]

Kraken: BTC/USD and ETH/USD by hour of the UTC day, pooling the days of the window (only time
inside the session spans counts). ITCH, below:

AAPL and MSFT on 30 July 2019 (cached tape), in 15-minute buckets of market hours: quoted
spread and depth at the best quotes (time-weighted on a 1 s grid), shares traded and
executions in continuous trading (the opening and closing crosses are not in the tape), and
realised volatility from 10 s mid returns.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from quant_micro import plotting
from quant_micro import seasonality as SZ
from quant_micro.reporting import inject_file, md_table
from quant_micro.studies.signs_study import SYMBOLS
from quant_micro.studies.sources import ITCH, Source, coverage, kraken_intro, parse_source
from quant_micro.studies.sources import window_text as _window

BUCKET_NS = 15 * 60 * 1_000_000_000
STATS = (("spread_bps", "quoted spread (bps)"), ("depth", "depth at the best quotes (shares)"),
         ("volume", "shares traded"), ("vol_bps", "volatility over the bucket (bps)"))  # fmt: skip
NOTES = {"spread_bps": "time-weighted average", "depth": "time-weighted average",
         "volume": "total per 15 minutes", "vol_bps": "from 10 s mid returns"}  # fmt: skip


US_HOURS = (14.5, 21.0)  # New York stock market hours in UTC in December (EST, UTC-5)
HOURLY = ("spread_bps", "depth", "volume", "vol_bps")


def run_hourly(repo: Path, source: Source) -> dict[str, Any]:
    out: dict[str, Any] = {"day": source.window, "source": source.key, "symbols": {}}
    for sym in source.symbols:
        t = source.load(repo, sym)
        p = SZ.hourly(t)
        out["symbols"][sym] = {
            "coverage": coverage(t), "covered_hours": p.covered_hours.tolist(),
            **{k: getattr(p, k).tolist() for k in (*HOURLY, "executions")},
        }  # fmt: skip
    return out


def run_all(repo: Path, source: Source = ITCH) -> dict[str, Any]:
    if source.key != "itch":
        return run_hourly(repo, source)
    out: dict[str, Any] = {"day": "2019-07-30", "bucket_minutes": 15, "symbols": {}}
    for sym in SYMBOLS:
        p = SZ.profile(source.load(repo, sym), BUCKET_NS)
        out["symbols"][sym] = {
            "start_ns": p.start_ns.tolist(),
            **{k: getattr(p, k).tolist() for k in ("spread_bps", "depth", "volume", "executions",
                                                    "vol_bps")},
            "shape": {k: SZ.shape(getattr(p, k)) for k, _ in STATS},
        }  # fmt: skip
    return out


def _clock(ns: int) -> str:
    return (dt.datetime(2000, 1, 1) + dt.timedelta(microseconds=ns // 1000)).strftime("%H:%M")


def _figure(res: dict[str, Any], t: plotting.Theme) -> plt.Figure:
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.9))
    for ax, (key, label) in zip(axes, STATS, strict=True):
        for i, sym in enumerate(SYMBOLS):
            s = res["symbols"][sym]
            hours = (np.array(s["start_ns"]) + BUCKET_NS / 2) / 3.6e12
            y = np.array(s[key]) / (1e3 if key == "volume" else 1)
            ax.plot(hours, y, marker="o", ms=3, color=t.series[i], lw=1.4, label=sym)
        ax.set_xticks([10, 11, 12, 13, 14, 15, 16], ["10", "11", "12", "13", "14", "15", "16"])
        ax.set_xlabel("time of day (New York)")
        ax.set_ylim(bottom=0)
        unit = label.replace("shares traded", "thousand shares traded")
        plotting.title(ax, unit[0].upper() + unit[1:], NOTES[key], t)
        plotting.legend_top(ax, t=t, loc="upper center")
    fig.tight_layout()
    return fig


def readme_block(res: dict[str, Any]) -> str:
    rows = []
    for key, label in STATS:
        for sym in SYMBOLS:
            first, last = res["symbols"][sym]["shape"][key]
            rows.append([label, sym, f"{first:.2f}", f"{last:.2f}"])
    table = md_table(["statistic", "stock", "first 15 min", "last 15 min"], rows)

    def rng(key: str, side: int) -> str:
        v = sorted(res["symbols"][s]["shape"][key][side] for s in SYMBOLS)
        a, b = f"{v[0]:.2f}", f"{v[1]:.2f}"
        return a if a == b else f"{a} to {b}"

    def second(key: str) -> str:
        v = []
        for sym in SYMBOLS:
            x = np.array(res["symbols"][sym][key])
            v.append(x[1] / np.median(x[1:-1]))
        return rng_values(v)

    def rng_values(v: list[float]) -> str:
        a, b = f"{min(v):.2f}", f"{max(v):.2f}"
        return a if a == b else f"{a} to {b}"

    def low(key: str) -> str:
        out = []
        for sym in SYMBOLS:
            s = res["symbols"][sym]
            out.append(f"{_clock(s['start_ns'][int(np.argmin(s[key]))])} ({sym})")
        return " and ".join(out)

    fig = plotting.picture_md("reports/figures/seasonality.png", "Intraday patterns")
    return f"""
Generated by `uv run python -m quant_micro.studies.seasonality_study` from the Nasdaq ITCH day of
{res["day"]}, in 15-minute buckets of market hours. Spread and depth are time-weighted (1 s
grid); volume counts continuous trading only (the opening and closing crosses are not in the
tape); volatility is from 10 s mid returns. The table gives the first and last bucket as
multiples of the median of the buckets between them.

{fig}

{table}

- Volume is U-shaped: the first 15 minutes trade {rng("volume", 0)} times the typical
  bucket and the last {rng("volume", 1)} times, even without the closing cross. The quietest
  bucket starts at {low("volume")}.
- Volatility is highest at the open ({rng("vol_bps", 0)} times) and picks up again into the
  close ({rng("vol_bps", 1)} times).
- Spreads open at {rng("spread_bps", 0)} times their typical width and are down to
  {second("spread_bps")} times in the second bucket, while depth at the best quotes starts thin
  ({rng("depth", 0)} times) and builds to {rng("depth", 1)} times by the close. The usual
  reading: liquidity providers quote cautiously while overnight information is absorbed.
- One day of two stocks: the shapes match the long-sample literature, the exact multiples do
  not generalise. Apple reported quarterly results after the close that day, which may have
  added to AAPL's late trading.
"""


HOURLY_LABELS = {
    "spread_bps": "quoted spread (bps)",
    "depth": "depth at the best quotes (coins)",
    "volume": "coins traded per hour",
    "vol_bps": "volatility per hour (bps)",
}


def _figure_hourly(res: dict[str, Any], t: plotting.Theme) -> plt.Figure:
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.9))
    x = np.arange(24) + 0.5
    for ax, key in zip(axes, HOURLY, strict=True):
        ax.axvspan(*US_HOURS, color=t.grid, alpha=0.6, lw=0)
        for i, sym in enumerate(res["symbols"]):
            y = np.array(res["symbols"][sym][key], float)
            if key in ("depth", "volume"):  # coins differ by pair: show each against its mean
                y = y / np.nanmean(y)
            ax.plot(x, y, marker="o", ms=3, color=t.series[i], lw=1.4, label=sym.split("/")[0])
        ax.set_xticks([0, 6, 12, 18, 24], ["0", "6", "12", "18", "24"])
        ax.set_xlabel("hour of day (UTC)")
        top = max(np.nanmax(np.array(res["symbols"][s][key], float)
                            / (np.nanmean(res["symbols"][s][key]) if key in ("depth", "volume")
                               else 1.0)) for s in res["symbols"])  # fmt: skip
        ax.set_ylim(0, top * 1.3)  # headroom so the legend sits above the lines
        label = HOURLY_LABELS[key]
        if key in ("depth", "volume"):
            label = label.split(" (")[0].replace(" per hour", "") + " (x its mean)"
        plotting.title(ax, label[0].upper() + label[1:], "shaded: New York stock hours", t)
        plotting.legend_top(ax, ncol=2, t=t, loc="upper left")
    fig.tight_layout()
    return fig


def _us_ratio(y: list[float], covered: list[float]) -> float:
    """Mean over the hours inside New York stock hours against the mean outside, weighting
    each hour of day by the data it holds (hours are whole, so 14:00-15:00 counts as out)."""
    h = np.arange(24)
    v, w = np.array(y, float), np.array(covered, float)
    inside = (h >= np.ceil(US_HOURS[0])) & (h < US_HOURS[1])
    ok = np.isfinite(v) & (w > 0)
    if not (inside & ok).any() or not (~inside & ok).any():
        return float("nan")  # a window too short to hold both kinds of hour
    return float(np.average(v[inside & ok], weights=w[inside & ok])
                 / np.average(v[~inside & ok], weights=w[~inside & ok]))  # fmt: skip


def readme_block_kraken(res: dict[str, Any], itch: dict[str, Any] | None) -> str:
    syms = tuple(res["symbols"])
    S_ = res["symbols"]
    rows = []
    for key in HOURLY:
        for sym in syms:
            y, c = S_[sym][key], S_[sym]["covered_hours"]
            v = np.array(y, float)
            rows.append([HOURLY_LABELS[key], sym, f"{int(np.nanargmax(v)):02d}:00",
                         f"{int(np.nanargmin(v)):02d}:00", f"{np.nanmax(v) / np.nanmin(v):.1f}",
                         f"{_us_ratio(y, c):.2f}"])  # fmt: skip
    table = md_table(["statistic", "pair", "highest hour", "lowest hour", "highest / lowest",
                      "New York hours / other hours"], rows)  # fmt: skip
    cov_h = np.array(S_[syms[0]]["covered_hours"])
    us = {k: [_us_ratio(S_[s][k], S_[s]["covered_hours"]) for s in syms] for k in HOURLY}

    def rng(v: list[float]) -> str:
        a, b = f"{min(v):.2f}", f"{max(v):.2f}"
        return a if a == b else f"{a} to {b}"

    comp = ""
    if itch is not None:
        iv = [max(v["volume"]) / min(v["volume"]) for v in itch["symbols"].values()]
        cv = [np.nanmax(S_[s]["volume"]) / np.nanmin(S_[s]["volume"]) for s in syms]
        comp = (
            f" Busiest against quietest hour, volume differs by {min(cv):.1f} to "
            f"{max(cv):.1f} times here; on the ITCH day the busiest 15 minutes traded "
            f"{min(iv):.1f} to {max(iv):.1f} times the quietest (finer buckets, one day)."
        )
    cov = {s: S_[s]["coverage"] for s in syms}
    fig = plotting.picture_md("reports/figures/seasonality-kraken.png", "Intraday, Kraken")
    note = (
        "Spread and depth are time-weighted on a 1 s grid, volume and volatility (from 10 s "
        "mid returns) are per hour of data, by hour of the UTC day."
    )
    return f"""
{kraken_intro("seasonality_study", cov, note)}

{fig}

{table}

- In New York stock hours ({US_HOURS[0]:g} to {US_HOURS[1]:g} UTC; the table uses the whole
  hours 15 to 20) volume runs at {rng(us["volume"])} times the rest of the day and volatility
  at {rng(us["vol_bps"])} times, with spreads at {rng(us["spread_bps"])} and depth at
  {rng(us["depth"])} times.{comp}
- Each hour of the day is seen only {cov_h[cov_h > 0].min():.1f} to {cov_h.max():.1f} times in
  {_window(cov)}, so one busy afternoon can make an hour: these profiles show this week, not
  a stable daily cycle, and weekends are not in the window at all.
"""


def run(repo: Path, source: Source = ITCH) -> dict[str, Any]:
    res = run_all(repo, source)
    if source.key == "itch":
        plotting.save_light_dark(lambda t: _figure(res, t),
                                 repo / "reports" / "figures" / "seasonality.png")  # fmt: skip
        (repo / "reports" / "seasonality.json").write_text(json.dumps(res, indent=2) + "\n")
        inject_file(repo / "README.md", "SEASONALITY", readme_block(res))
        return res
    tag = f"-{source.key}"
    plotting.save_light_dark(lambda t: _figure_hourly(res, t),
                             repo / "reports" / "figures" / f"seasonality{tag}.png")  # fmt: skip
    (repo / "reports" / f"seasonality{tag}.json").write_text(json.dumps(res, indent=2) + "\n")
    prior_path = repo / "reports" / "seasonality.json"
    prior = json.loads(prior_path.read_text()) if prior_path.exists() else None
    inject_file(repo / "README.md", "SEASONALITY_KRAKEN", readme_block_kraken(res, prior))
    return res


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[3], parse_source(None, __doc__))
