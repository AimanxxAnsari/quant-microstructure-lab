"""Data quality of the live recording (H1.6):

    uv run python -m quant_micro.studies.quality_study [data/raw]   (or make quality)

Reads the recorder's raw files and event log, checks everything again offline
(``quality.py``), and writes reports/quality.json, a chart and the README's QUALITY block. The
data are the reader's own recording (never committed), so the numbers state their window and
change with each recording.
"""

from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

from quant_micro import plotting
from quant_micro import quality as Q
from quant_micro.reporting import inject_file, md_table

VENUES = ("kraken", "binance")


def _utc(ns: int | None) -> str:
    if ns is None:
        return "none"
    return dt.datetime.fromtimestamp(ns / 1e9, tz=dt.UTC).strftime("%Y-%m-%d %H:%M UTC")


def _delays(d: Q.Delays) -> dict[str, Any]:
    return {"n": d.n, "corrected": d.corrected, "uncorrected": d.uncorrected,
            **{f"p{int(100 * q)}": d.quantile(q) for q in (0.01, 0.5, 0.9, 0.99)}}  # fmt: skip


def _other(venue: str) -> str:
    return next(v for v in VENUES if v != venue)


def _pct(part: int, whole: int) -> str:
    """A share that never rounds up to 100% or down to 0% unless it is exactly that."""
    x = 100 * part / max(whole, 1)
    return f"{x:.0f}%" if x in (0, 100) else f"{min(max(x, 0.1), 99.9):.1f}%"


def run_all(data: Path) -> dict[str, Any]:
    evs = Q.events(data)
    clock = Q.Clock.from_events(evs)
    reps: dict[str, Any] = {
        "kraken": Q.kraken_quality(data, clock, connects=Q.connects(evs, "kraken")),
        "binance": Q.binance_quality(data, Q.connects(evs, "binance"), clock),
    }
    out: dict[str, Any] = {"events": Q.event_summary(evs), "clock_offsets_ms": clock.offsets,
                           "venues": {}}  # fmt: skip
    for venue, rep in reps.items():
        cov = rep.coverage
        hours = 0.0 if cov.first_ns is None else (cov.last_ns - cov.first_ns) / 3.6e12
        minutes, counts = Q.per_minute_series(cov)
        out["venues"][venue] = {
            "first": _utc(cov.first_ns), "last": _utc(cov.last_ns), "hours": hours,
            "messages": dict(cov.by_channel),
            "silences": Q.silences_by_cause(cov, evs, venue, reps[_other(venue)].coverage.silences),
            "clock_steps_back": cov.clock_steps_back, "max_step_back_ms": cov.max_step_back_ms,
            "delays": _delays(rep.delays),
            "trades": {"seen": rep.trades.trades, "missing": rep.trades.missing,
                       "missing_across_breaks": rep.trades.missing_across_breaks,
                       "out_of_order": rep.trades.out_of_order},
            "per_minute": {"minute_ns": minutes.tolist(), "count": counts.tolist()},
            "delay_hist": rep.delays.counts.tolist(),
        }  # fmt: skip
        if venue == "kraken":
            out["venues"][venue] |= {
                "verified": rep.verified, "mismatched": rep.mismatched,
                "unverified": rep.unverified, "snapshots": rep.snapshots}  # fmt: skip
        else:
            out["venues"][venue] |= {"applied": rep.applied, "gaps": rep.gaps,
                                     "syncs": rep.syncs, "sessions": rep.sessions}  # fmt: skip
    return out


def _figure(res: dict[str, Any], t: plotting.Theme) -> plt.Figure:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.0))
    for i, v in enumerate(VENUES):
        pm = res["venues"][v]["per_minute"]
        if not pm["minute_ns"]:
            continue
        # the first and last minutes are only partly recorded: leave them out
        x = [dt.datetime.fromtimestamp(n / 1e9, tz=dt.UTC) for n in pm["minute_ns"]][1:-1]
        ax1.plot(x, pm["count"][1:-1], color=t.series[i], lw=1.0, label=v.capitalize())
        for s in res["venues"][v]["silences"]:
            a = dt.datetime.fromtimestamp(s["start_ns"] / 1e9, tz=dt.UTC)
            ax1.axvspan(a, a + dt.timedelta(seconds=s["seconds"]), color=t.series[i], alpha=0.2)
    ax1.set_yscale("log")
    top = max((max(r["per_minute"]["count"], default=1) for r in res["venues"].values()),
              default=1)  # fmt: skip
    ax1.set_ylim(top=top * 30)  # room for the legend above the lines
    ax1.set_ylabel("messages per minute")
    fmt = mdates.DateFormatter("%d %b %H:%M", tz=dt.UTC)  # type: ignore[no-untyped-call]
    ax1.xaxis.set_major_formatter(fmt)
    ax1.tick_params(axis="x", labelrotation=20)
    plotting.title(ax1, "Messages recorded", "shaded: silences over 5 seconds", t)
    plotting.legend_top(ax1, ncol=2, t=t, loc="upper left")
    edges = Q.DELAY_EDGES_MS
    for i, v in enumerate(VENUES):
        h = np.array(res["venues"][v]["delay_hist"], dtype=float)
        if h.sum() == 0:
            continue
        cdf = np.cumsum(h[1:-1]) / h.sum()
        ax2.plot(edges[1:], 100 * cdf, color=t.series[i], lw=1.5, label=v.capitalize())
    ax2.set_xscale("symlog", linthresh=10)
    ax2.set_xlim(-100, 10_000)
    ax2.set_xlabel("delay: local receive time minus exchange time (ms)")
    ax2.set_ylabel("share of messages at or below (%)")
    corrected = sum(r["delays"]["corrected"] for r in res["venues"].values())
    note = ("corrected by the logged clock offset" if corrected
            else "not corrected: no clock offset was logged")  # fmt: skip
    plotting.title(ax2, "Delay from the exchange", note, t)
    plotting.legend_top(ax2, t=t, loc="lower right")
    fig.tight_layout()
    return fig


def _ms(x: float | None) -> str:
    return "n/a" if x is None else f"{x:,.0f}"


def readme_block(res: dict[str, Any]) -> str:
    k, b, e = res["venues"]["kraken"], res["venues"]["binance"], res["events"]
    rows = []
    for name, v in (("Kraken", k), ("Binance", b)):
        causes: dict[str, int] = {}
        for s in v["silences"]:
            causes[s["cause"]] = causes.get(s["cause"], 0) + 1
        total = sum(v["messages"].values())
        silent = sum(s["seconds"] for s in v["silences"]) / 3600
        rows.append([name, f"{v['first']} to {v['last']}", f"{v['hours']:.1f}",
                     f"{silent:.2f} ({_pct(int(silent * 1e6), int(v['hours'] * 1e6))})",
                     f"{total:,}",
                     ", ".join(f"{n} {c}" for c, n in causes.items()) or "none"])  # fmt: skip
    cov = md_table(["venue", "window", "hours", "hours silent", "messages",
                    "silences over 5 s, by cause"], rows)  # fmt: skip
    integ = md_table(["check", "result"], [
        ["Kraken book messages re-verified against the checksum",
         f"{k['verified']:,} verified, {k['mismatched']} mismatched"],
        ["Binance depth events replayed from recorded snapshots",
         f"{b['applied']:,} applied, {b['gaps']} gaps, {b['syncs']} syncs"],
        ["Binance books against fresh snapshots while recording",
         f"{e['checks']} checks, {e['levels_compared']:,} levels compared, "
         f"{e['levels_mismatched']} mismatched"],
        ["Trades missing inside a session (Kraken; Binance)",
         f"{k['trades']['missing']} of {k['trades']['seen']:,}; "
         f"{b['trades']['missing']} of {b['trades']['seen']:,}"],
    ])  # fmt: skip
    delay = md_table(["venue", "1%", "median", "90%", "99%", "corrected for the clock"], [
        [name, *(_ms(v["delays"][p]) for p in ("p1", "p50", "p90", "p99")),
         _pct(v["delays"]["corrected"], v["delays"]["n"])]
        for name, v in (("Kraken", k), ("Binance", b))])  # fmt: skip
    offsets = res["clock_offsets_ms"]
    clock = (f"The local clock's logged offset ranged from {min(offsets):+.0f} to "
             f"{max(offsets):+.0f} ms ({len(offsets)} readings)." if offsets
             else "No clock offsets were logged, so delays are uncorrected.")  # fmt: skip
    fig = plotting.picture_md("reports/figures/quality.png", "Recording quality")
    return f"""
Generated by `uv run python -m quant_micro.studies.quality_study` from a recording made with
`make record` (data window below; the raw data are not committed, and the numbers change with
each recording). Everything is checked again offline from the raw messages, not taken from the
recorder's own verdicts.

{fig}

{cov}

{integ}

Delay from the exchange's timestamp to arrival on the recording machine, in ms (corrected by
the recorder's logged NTP clock offset; delays before the first reading are uncorrected).
{clock}

{delay}
"""


def run(repo: Path, data: Path) -> dict[str, Any]:
    res = run_all(data)
    plotting.save_light_dark(
        lambda t: _figure(res, t), repo / "reports" / "figures" / "quality.png"
    )
    slim = {k: v for k, v in res.items() if k != "venues"}
    slim["venues"] = {v: {k: x for k, x in r.items() if k not in ("per_minute", "delay_hist")}
                      for v, r in res["venues"].items()}  # fmt: skip
    (repo / "reports" / "quality.json").write_text(json.dumps(slim, indent=2) + "\n")
    inject_file(repo / "README.md", "QUALITY", readme_block(res))
    return res


if __name__ == "__main__":
    repo = Path(__file__).resolve().parents[3]
    run(repo, Path(sys.argv[1]) if len(sys.argv) > 1 else repo / "data" / "raw")
