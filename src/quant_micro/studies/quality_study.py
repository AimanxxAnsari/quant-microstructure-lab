"""Data quality of the live recording (H1.6):

    uv run python -m quant_micro.studies.quality_study [--data data/raw] [--until 2026-12-04T18:00]
    (or make quality, optionally with UNTIL=...)

Reads the recorder's raw files and event log, checks everything again offline
(``quality.py``), and writes reports/quality.json, a chart and the README's QUALITY block. The
data are the reader's own recording (never committed), so the numbers state their window and
change with each recording. ``--until`` (UTC) fixes the end of the window, so a published
result does not move while the recorder keeps running.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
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


def _parse_utc(text: str | None) -> int | None:
    """'2026-12-04T18:00' (UTC) as ns since the epoch."""
    if text is None:
        return None
    t = dt.datetime.fromisoformat(text).replace(tzinfo=dt.UTC)
    return int(t.timestamp()) * 1_000_000_000


def _other(venue: str) -> str:
    return next(v for v in VENUES if v != venue)


def _pct(part: int, whole: int) -> str:
    """A share that never rounds up to 100% or down to 0% unless it is exactly that."""
    x = 100 * part / max(whole, 1)
    return f"{x:.0f}%" if x in (0, 100) else f"{min(max(x, 0.1), 99.9):.1f}%"


def run_all(data: Path, until: str | None = None) -> dict[str, Any]:
    until_ns = _parse_utc(until)
    evs = Q.events(data, until_ns)
    clock = Q.Clock.from_events(evs)
    reps: dict[str, Any] = {
        "kraken": Q.kraken_quality(data, clock, connects=Q.connects(evs, "kraken"),
                                   until_ns=until_ns),
        "binance": Q.binance_quality(data, Q.connects(evs, "binance"), clock, until_ns),
    }  # fmt: skip
    out: dict[str, Any] = {"events": Q.event_summary(evs), "clock_offsets_ms": clock.offsets,
                           "until": until, "venues": {}}  # fmt: skip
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
    ax2.set_xlabel("delay: local receive time minus exchange time (ms; linear within +-10)")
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


def _negative_share(hist: list[int]) -> float:
    """Share of delays below zero: bin i holds [edge i-1, edge i), bin 0 everything below."""
    h = np.asarray(hist, dtype=float)
    zero = int(np.searchsorted(Q.DELAY_EDGES_MS, 0.0))
    total = float(h.sum())
    return float(h[: zero + 1].sum()) / total if total else 0.0


def _notes(res: dict[str, Any]) -> str:
    k, b = res["venues"]["kraken"], res["venues"]["binance"]
    neg = {n: 100 * _negative_share(v["delay_hist"]) for n, v in (("Kraken", k), ("Binance", b))}
    shared = [s for s in k["silences"] if s["cause"] == "both venues"]
    longest = max((s["seconds"] for s in shared), default=0.0) / 3600
    steps = k["clock_steps_back"] + b["clock_steps_back"]
    biggest = max(k["max_step_back_ms"], b["max_step_back_ms"])
    out = [f"- {neg['Kraken']:.1f}% of Kraken and {neg['Binance']:.1f}% of Binance messages "
           "show a negative delay after correction. Nothing arrives before it is sent, so "
           "these measure what the correction leaves: one NTP reading every 10 minutes, "
           "and readings that jitter by tens of ms. Delays below a few tens of ms are at "
           "the limit of what this clock can resolve."]  # fmt: skip
    if shared:
        out.append(f"- {len(shared)} silences hit both venues at once (a local network or "
                   f"machine cause, not the exchanges); the longest lasted {longest:.1f} "
                   "hours, with DNS lookups failing in the event log.")  # fmt: skip
    if steps:
        out.append(f"- The wall clock stepped backwards {steps} times (by up to "
                   f"{biggest:.0f} ms) as it synced. The replay keeps the order messages "
                   "arrived in, so this affects only delays, not the books.")  # fmt: skip
    return "\n".join(out)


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
    cmd = "uv run python -m quant_micro.studies.quality_study" + (
        f" --until {res['until']}" if res.get("until") else "")  # fmt: skip
    return f"""
Generated by `{cmd}`
from a recording made with `make record` (data window below, in UTC; the raw data are not
committed, and the numbers change with each recording). Everything is
checked again offline from the raw messages, not taken from the recorder's own verdicts.

{fig}

{cov}

{integ}

Delay from the exchange's timestamp to arrival on the recording machine, in ms (corrected by
the recorder's logged NTP clock offset; delays before the first reading are uncorrected).
{clock}

{delay}

{_notes(res)}
"""


def run(repo: Path, data: Path, until: str | None = None) -> dict[str, Any]:
    res = run_all(data, until)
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
    ap = argparse.ArgumentParser(description="Data quality of the live recording")
    ap.add_argument("--data", type=Path, default=repo / "data" / "raw")
    ap.add_argument("--until", help="end of the window, UTC, e.g. 2026-12-04T18:00")
    args = ap.parse_args()
    run(repo, args.data, args.until)
