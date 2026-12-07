"""Realised volatility, the signature plot and the Epps effect (H2.5):

    uv run python -m quant_micro.studies.volatility_study [--source kraken]

Kraken: BTC/USD and ETH/USD over the recording's window, sampled inside each session only,
volatility scaled to a 24-hour day; the BTC-ETH correlation uses the time both books were
live. ITCH, below:

AAPL and MSFT on 30 July 2019 (cached tape), market hours. Log mid prices at every change and
log trade prices at every execution. Realised volatility at sampling intervals from 0.01 s to
30 minutes (averaged over up to ten shifted grids) and tick by tick; two-scale RV; the
AAPL-MSFT correlation by sampling interval against Hayashi-Yoshida; and the lead-lag profile.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from quant_micro import plotting
from quant_micro import volatility as V
from quant_micro.reporting import inject_file, md_table
from quant_micro.studies.signs_study import SYMBOLS
from quant_micro.studies.sources import ITCH, Source, coverage, kraken_intro, parse_source
from quant_micro.studies.sources import window_text as _window
from quant_micro.tape import TapeData

S = 1_000_000_000
STEPS_S = (0.01, 0.1, 1.0, 5.0, 10.0, 30.0, 60.0, 300.0, 900.0, 1800.0)
SHIFTS_S = (-5.0, -2.0, -1.0, -0.5, -0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0)
SHIFTS = np.array(SHIFTS_S)


def _series(t: TapeData) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    q = t.quotes
    ok = (q["bid"] > 0) & (q["ask"] > 0)
    ts, x = q["ts"][ok], np.log((q["bid"][ok] + q["ask"][ok]) / 2.0)
    moved = np.concatenate([[True], np.diff(x) != 0])
    return {"mid": (ts[moved], x[moved]),
            "trade": (t.trades["ts"], np.log(t.trades["price"].astype(float)))}  # fmt: skip


def _in_hours(ts: np.ndarray, x: np.ndarray, t: TapeData) -> tuple[np.ndarray, np.ndarray]:
    i = (ts > t.open_ns) & (ts <= t.close_ns)
    return ts[i], x[i]


def _shifts(step_s: float) -> int:
    return int(min(10, max(1, round(step_s / 0.01))))


def run_all(repo: Path, source: Source = ITCH) -> dict[str, Any]:
    if source.key != "itch":
        return run_spans(repo, source)
    tapes = {s: source.load(repo, s) for s in SYMBOLS}
    out: dict[str, Any] = {"day": "2019-07-30", "symbols": {}}
    series, tsrv = {}, {}
    for sym, t in tapes.items():
        ser = series[sym] = _series(t)
        res: dict[str, Any] = {}
        for kind, (ts, x) in ser.items():
            rv = [V.realised_variance(ts, x, t.open_ns, t.close_ns, int(st * S), _shifts(st))
                  for st in STEPS_S]  # fmt: skip
            th, xh = _in_hours(ts, x, t)
            k = int(round(xh.size ** (2 / 3)))
            tv, w2 = V.tsrv(xh, k)
            res[kind] = {"rv": rv, "tick_rv": float(np.sum(np.diff(xh) ** 2)),
                         "observations": int(xh.size), "mean_interval_s": 23_400 / xh.size,
                         "tsrv": tv, "tsrv_k": k,
                         "noise_bound_bps": 1e4 * float(np.sqrt(w2))}  # fmt: skip
        tsrv[sym] = res["mid"]["tsrv"]
        out["symbols"][sym] = res
    a, b = tapes["AAPL"], tapes["MSFT"]
    (ta, xa), (tb, xb) = series["AAPL"]["mid"], series["MSFT"]["mid"]
    corr = []
    for st in STEPS_S:
        ra = V.returns_on_grid(ta, xa, a.open_ns, a.close_ns, int(st * S), _shifts(st))
        rb = V.returns_on_grid(tb, xb, b.open_ns, b.close_ns, int(st * S), _shifts(st))
        corr.append({"corr": V.grid_correlation(ra, rb), "n": int(ra[0].size)})
    ha, hb = _in_hours(ta, xa, a), _in_hours(tb, xb, b)
    norm = float(np.sqrt(tsrv["AAPL"] * tsrv["MSFT"]))
    profile = V.lead_lag(*ha, *hb, SHIFTS * S) / norm
    out["epps"] = {"steps_s": list(STEPS_S), "grid": corr,
                   "hy": V.hy_correlation(*ha, *hb, tsrv["AAPL"], tsrv["MSFT"]),
                   "shifts_s": list(SHIFTS_S), "lead_lag": profile.tolist()}  # fmt: skip
    return out


DAY = 86_400 * S
MIN_OBS = 100  # fewer observations in a session: too few for two-scale RV


def _span_tsrv(ps: list[V.Piece]) -> tuple[float, float, float, int]:
    """Two-scale RV summed over the pieces with enough observations, the time they cover,
    and RV_all and the number of returns behind the noise bound."""
    tv = rv_all = covered = 0.0
    n = 0
    for p in ps:
        if p.x.size < MIN_OBS:
            continue
        k = int(round(p.x.size ** (2 / 3)))
        v, w2 = V.tsrv(p.x, k)
        tv += v
        rv_all += 2 * (p.x.size - 1) * w2
        n += p.x.size - 1
        covered += p.end - p.start
    return tv, covered, rv_all, n


def _daily(rv: float, covered: float) -> float:
    """Variance over ``covered`` ns as a volatility per 24-hour day, %."""
    return 100 * float(np.sqrt(rv / covered * DAY))


def _joint(pa: list[V.Piece], pb: list[V.Piece],
           spans: np.ndarray) -> tuple[list[V.Piece], list[V.Piece]]:  # fmt: skip
    """Pieces of both series over the spans where both books are live, starting where both
    have been observed, so both are sampled on the same grids."""
    out_a, out_b = [], []
    for a, b in spans:
        ia = [p for p in pa if p.start <= b and a < p.end]
        ib = [p for p in pb if p.start <= b and a < p.end]
        if not ia or not ib:
            continue
        xa, xb = ia[0], ib[0]
        start = int(max(a, xa.ts[0], xb.ts[0]))
        if start >= b:
            continue
        ka, kb = np.searchsorted(xa.ts, b), np.searchsorted(xb.ts, b)
        out_a.append(V.Piece(xa.ts[:ka], xa.x[:ka], start, int(b)))
        out_b.append(V.Piece(xb.ts[:kb], xb.x[:kb], start, int(b)))
    return out_a, out_b


def run_spans(repo: Path, source: Source) -> dict[str, Any]:
    """The same study over session spans (Kraken)."""
    tapes = {s: source.load(repo, s) for s in source.symbols}
    out: dict[str, Any] = {"day": source.window, "source": source.key, "symbols": {}}
    series: dict[str, dict[str, list[V.Piece]]] = {}
    for sym, t in tapes.items():
        ser = _series(t)
        series[sym] = {k: V.pieces(ts, x, t.span_array) for k, (ts, x) in ser.items()}
        mid_ticks = np.median(t.quotes["bid"] + t.quotes["ask"]) / 2
        res: dict[str, Any] = {"coverage": coverage(t), "tick_bps": 1e4 * t.tick / mid_ticks}
        for kind, ps in series[sym].items():
            rv = []
            for st in STEPS_S:
                v, cov, _ = V.rv_pieces(ps, int(st * S), _shifts(st))
                rv.append(_daily(v, cov))
            tick = sum(float(np.sum(np.diff(p.x) ** 2)) for p in ps)
            span = sum(p.end - p.start for p in ps)
            nobs = sum(p.x.size for p in ps)
            tv, tcov, rv_all, n = _span_tsrv(ps)
            res[kind] = {"vol_daily": rv, "tick_vol_daily": _daily(tick, span),
                         "observations": nobs, "mean_interval_s": span / S / nobs,
                         "tsrv_vol_daily": _daily(tv, tcov), "tsrv_share": tcov / span,
                         "noise_bound_bps": 1e4 * float(np.sqrt(rv_all / (2 * n))),
                         "ratio_tick_tsrv": float(np.sqrt(tick / span / (tv / tcov)))}  # fmt: skip
        out["symbols"][sym] = res
    a, b = source.symbols
    both = V.intersect(tapes[a].span_array, tapes[b].span_array)
    ja, jb = _joint(series[a]["mid"], series[b]["mid"], both)
    corr = []
    for st in STEPS_S:
        _, _, ra = V.rv_pieces(ja, int(st * S), _shifts(st))
        _, _, rb = V.rv_pieces(jb, int(st * S), _shifts(st))
        corr.append({"corr": V.grid_correlation(ra, rb), "n": int(ra[0].size)})
    va, _, _, _ = _span_tsrv(ja)
    vb, _, _, _ = _span_tsrv(jb)
    use = [i for i, (p, q) in enumerate(zip(ja, jb, strict=True))
           if p.x.size >= MIN_OBS and q.x.size >= MIN_OBS]  # fmt: skip
    hy = sum(V.hayashi_yoshida(ja[i].ts, ja[i].x, jb[i].ts, jb[i].x) for i in use)
    ll = sum(V.lead_lag(ja[i].ts, ja[i].x, jb[i].ts, jb[i].x, SHIFTS * S) for i in use)
    norm = float(np.sqrt(va * vb))
    out["epps"] = {"steps_s": list(STEPS_S), "grid": corr, "hy": hy / norm,
                   "shifts_s": list(SHIFTS_S), "lead_lag": (np.asarray(ll) / norm).tolist(),
                   "joint_hours": float(np.sum(both[:, 1] - both[:, 0]) / 3.6e12)}  # fmt: skip
    return out


def _vol(rv: float) -> float:
    return 100 * float(np.sqrt(rv))


def _figure(res: dict[str, Any], t: plotting.Theme) -> plt.Figure:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.5, 4.2))
    steps = np.array(STEPS_S)
    for i, sym in enumerate(SYMBOLS):
        c = t.series[i]
        for kind, ls, mk in (("mid", "-", "o"), ("trade", "--", "s")):
            r = res["symbols"][sym][kind]
            vol = np.array([_vol(v) for v in r["rv"]])
            n = 23_400 / steps
            if kind == "mid":  # sampling error of a single-grid estimate, about vol / sqrt(2 n)
                band = vol / np.sqrt(2 * n)
                ax1.fill_between(steps, vol - 2 * band, vol + 2 * band, color=c, alpha=0.12, lw=0)
            ax1.plot(steps, vol, ls, marker=mk, ms=3.2, color=c, lw=1.3, label=f"{sym}, {kind}")
            ax1.plot([r["mean_interval_s"]], [_vol(r["tick_rv"])], mk, ms=6, color=c,
                     mfc="none")  # fmt: skip
        ax1.axhline(_vol(res["symbols"][sym]["mid"]["tsrv"]), color=c, lw=0.9, ls=":")
    ax1.set_xscale("log")
    ax1.set_ylim(0, 1.5)
    ax1.set_xlabel("sampling interval (s); open markers: every change")
    ax1.set_ylabel("realised volatility over the day (%)")
    plotting.title(ax1, "Signature plot",
                   "dotted: two-scale RV; band: about 2 sampling errors (mid)", t)  # fmt: skip
    ax1.legend(loc="upper right", ncol=2, frameon=False, fontsize=7.5, labelcolor=t.ink2)
    e = res["epps"]
    ax2.plot(steps, [g["corr"] for g in e["grid"]], marker="o", ms=3.5, color=t.series[0],
             lw=1.4, label="returns on a common grid")  # fmt: skip
    n = np.array([g["n"] for g in e["grid"]], float)
    r = np.array([g["corr"] for g in e["grid"]])
    se = (1 - r**2) / np.sqrt(n)
    ax2.fill_between(steps, r - 2 * se, r + 2 * se, color=t.series[0], alpha=0.12, lw=0)
    ax2.axhline(e["hy"], color=t.series[1], lw=1.3, ls="--", label="Hayashi-Yoshida (every change)")
    ax2.set_xscale("log")
    ax2.set_ylim(-0.2, 0.9)
    ax2.set_xlabel("sampling interval (s)")
    ax2.set_ylabel("AAPL-MSFT correlation of mid returns")
    plotting.title(ax2, "Epps effect", "band: about 2 standard errors", t)
    ax2.legend(loc="upper left", frameon=False, fontsize=7.5, labelcolor=t.ink2)
    ax3.axhline(0, color=t.baseline, lw=0.8)
    ax3.plot(SHIFTS, e["lead_lag"], marker="o", ms=3.5, color=t.series[2], lw=1.4)
    ax3.set_xscale("symlog", linthresh=0.05)
    ticks = [-5.0, -1.0, -0.2, 0.0, 0.2, 1.0, 5.0]
    ax3.set_xticks(ticks, [f"{x:g}" for x in ticks])
    ax3.minorticks_off()
    ax3.set_xlabel("MSFT clock moved back by (s); positive: MSFT follows AAPL")
    ax3.set_ylabel("HY covariance / (vol AAPL x vol MSFT)")
    plotting.title(ax3, "Lead-lag between AAPL and MSFT",
                   "negative: MSFT leads; positive: AAPL leads", t)  # fmt: skip
    fig.tight_layout()
    return fig


def half_width(shifts: np.ndarray, profile: np.ndarray) -> tuple[float, float]:
    """How far below and above zero shift the profile first falls to half its zero-shift
    value (linear interpolation; the last shift if it never does)."""
    zero = int(np.flatnonzero(shifts == 0)[0])
    half = profile[zero] / 2
    out = []
    for step in (-1, 1):
        i, last = zero, shifts[zero]
        while 0 <= i + step < shifts.size and profile[i + step] > half:
            i += step
        if not 0 <= i + step < shifts.size:
            out.append(abs(float(shifts[i])))
            continue
        x0, x1, y0, y1 = shifts[i], shifts[i + step], profile[i], profile[i + step]
        last = x0 + (half - y0) * (x1 - x0) / (y1 - y0)
        out.append(abs(float(last)))
    return out[0], out[1]


def readme_block(res: dict[str, Any]) -> str:
    rows = []
    for sym in SYMBOLS:
        for kind in ("mid", "trade"):
            r = res["symbols"][sym][kind]
            rows.append([sym, kind, f"{r['observations']:,}", f"{_vol(r['tick_rv']):.2f}",
                         *(f"{_vol(r['rv'][STEPS_S.index(s)]):.2f}" for s in (1.0, 300.0)),
                         f"{_vol(r['tsrv']):.2f}", f"{r['noise_bound_bps']:.2f}"])  # fmt: skip
    vol_table = md_table(["stock", "price", "observations", "every change", "1 s", "5 min",
                          "two-scale", "noise at most (bps)"], rows)  # fmt: skip
    e = res["epps"]
    erows = [[f"{s:g} s", f"{g['corr']:.2f}", f"{g['n']:,}"]
             for s, g in zip(STEPS_S, e["grid"], strict=True)]  # fmt: skip
    epps_table = md_table(["sampling", "correlation", "returns per grid"], erows)
    corr = [g["corr"] for g in e["grid"]]
    k_max = int(np.argmax(corr))
    ll = np.array(e["lead_lag"])
    zero = SHIFTS_S.index(0.0)
    before, after = half_width(SHIFTS, ll)
    one = (ll[SHIFTS_S.index(-1.0)], ll[SHIFTS_S.index(1.0)])
    ratio = {s: _vol(res["symbols"][s]["mid"]["tick_rv"]) / _vol(res["symbols"][s]["mid"]["tsrv"])
             for s in SYMBOLS}  # fmt: skip
    lower = all(r < 1 for r in ratio.values())
    sampling = [100 / np.sqrt(2 * 23_400 / s) for s in (900.0, 1800.0)]
    fig = plotting.picture_md("reports/figures/volatility.png", "Realised volatility")
    return f"""
Generated by `uv run python -m quant_micro.studies.volatility_study` from the Nasdaq ITCH day of
{res["day"]}, market hours. Realised variance with sampling interval $\\Delta$ is
$RV(\\Delta) = \\sum_i r_i^2$ on log prices (averaged over up to ten shifted grids). With
observation noise of variance $\\omega^2$, $E[RV] \\approx \\int \\sigma^2 dt + 2 n \\omega^2$, so
noise shows as RV rising at fine sampling. Two-scale RV (Zhang, Mykland and Ait-Sahalia 2005)
uses every observation and removes it. Volatility below is over the day, in %.

{fig}

{vol_table}

- There is no rise at fine sampling: from 1 s to 5 minutes the signature plot is flat within
  its sampling error, and trade prices barely differ from mids. The noise is a fraction of a
  basis point (the bound $RV_{{all}} / 2n$ counts all variance as noise, so the true noise is
  smaller still); with spreads under one basis point there is little bid-ask bounce to see.
  The classic rising signature plot belongs to wider spreads.
- Sampling every change gives {ratio["AAPL"]:.2f} (AAPL) and {ratio["MSFT"]:.2f} (MSFT) times
  the two-scale estimate{", lower rather than higher" if lower else ""}: mid changes tend to
  come in runs (a quote that ticks once tends to tick again the same way), the pattern of
  prices adjusting gradually that Hansen and Lunde (2006) report for mid quotes.
- At 15 and 30 minutes the day has only 26 and 13 returns, so those estimates carry sampling
  errors of about {sampling[0]:.0f}% and {sampling[1]:.0f}%; the band shows it.

AAPL-MSFT correlation of mid returns by sampling interval, against Hayashi-Yoshida
({e["hy"]:.2f}), which uses every change of both and needs no common grid:

{epps_table}

- The correlation is {corr[0]:.2f} at {STEPS_S[0]:g} s and peaks at {corr[k_max]:.2f} at
  {STEPS_S[k_max]:g} s (the Epps effect); at long intervals there are too few returns to say
  more.
- Hayashi-Yoshida corrects for the two stocks being observed at different moments, yet it
  gives only {e["hy"]:.2f}, below the {corr[k_max]:.2f} seen at {STEPS_S[k_max]:g} s. The
  lead-lag profile shows why: shifting one clock, the covariance peaks at zero shift
  ({ll[zero]:.2f}) but falls only to half of that {before:.2f} s away with MSFT leading and
  {after:.2f} s away with AAPL leading, and is still {one[0]:.2f} and {one[1]:.2f} a full
  second away. The stocks move together with delays of up to about a second in both
  directions, which an estimator that
  pairs only overlapping intervals cannot see. On this day much of the Epps effect comes from
  delayed reactions, not only from observing the stocks at different moments.
"""


def _figure_spans(res: dict[str, Any], t: plotting.Theme) -> plt.Figure:
    syms = tuple(res["symbols"])
    names = [s.split("/")[0] for s in syms]
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.5, 4.2))
    steps = np.array(STEPS_S)
    top = 0.0
    for i, sym in enumerate(syms):
        c = t.series[i]
        for kind, ls, mk in (("mid", "-", "o"), ("trade", "--", "s")):
            r = res["symbols"][sym][kind]
            vol = np.array(r["vol_daily"])
            top = max(top, float(vol.max()), r["tick_vol_daily"])
            ax1.plot(steps, vol, ls, marker=mk, ms=3.2, color=c, lw=1.3,
                     label=f"{names[i]}, {kind}")  # fmt: skip
            ax1.plot([r["mean_interval_s"]], [r["tick_vol_daily"]], mk, ms=6, color=c, mfc="none")
        ax1.axhline(res["symbols"][sym]["mid"]["tsrv_vol_daily"], color=c, lw=0.9, ls=":")
    ax1.set_xscale("log")
    ax1.set_ylim(0, top * 1.35)
    ax1.set_xlabel("sampling interval (s); open markers: every change")
    ax1.set_ylabel("realised volatility per 24-hour day (%)")
    plotting.title(ax1, "Signature plot", "dotted: two-scale RV (mid)", t)
    ax1.legend(loc="upper right", ncol=2, frameon=False, fontsize=7.5, labelcolor=t.ink2)
    e = res["epps"]
    r = np.array([g["corr"] for g in e["grid"]])
    n = np.array([g["n"] for g in e["grid"]], float)
    se = (1 - r**2) / np.sqrt(n)
    ax2.plot(steps, r, marker="o", ms=3.5, color=t.series[0], lw=1.4,
             label="returns on a common grid")  # fmt: skip
    ax2.fill_between(steps, r - 2 * se, r + 2 * se, color=t.series[0], alpha=0.12, lw=0)
    ax2.axhline(e["hy"], color=t.series[1], lw=1.3, ls="--", label="Hayashi-Yoshida (every change)")
    ax2.set_xscale("log")
    ax2.set_ylim(-0.1, 1.15)
    ax2.set_xlabel("sampling interval (s)")
    ax2.set_ylabel(f"{names[0]}-{names[1]} correlation of mid returns")
    plotting.title(ax2, "Epps effect", "band: about 2 standard errors", t)
    ax2.legend(loc="upper left", frameon=False, fontsize=7.5, labelcolor=t.ink2)
    ax3.axhline(0, color=t.baseline, lw=0.8)
    ax3.plot(SHIFTS, e["lead_lag"], marker="o", ms=3.5, color=t.series[2], lw=1.4)
    ax3.set_xscale("symlog", linthresh=0.05)
    ticks = [-5.0, -1.0, -0.2, 0.0, 0.2, 1.0, 5.0]
    ax3.set_xticks(ticks, [f"{x:g}" for x in ticks])
    ax3.minorticks_off()
    ax3.set_xlabel(f"{names[1]} clock moved back by (s); positive: {names[1]} follows {names[0]}")
    ax3.set_ylabel(f"HY covariance / (vol {names[0]} x vol {names[1]})")
    plotting.title(ax3, f"Lead-lag between {names[0]} and {names[1]}",
                   f"negative: {names[1]} leads; positive: {names[0]} leads", t)  # fmt: skip
    fig.tight_layout()
    return fig


def readme_block_kraken(res: dict[str, Any], itch: dict[str, Any] | None) -> str:
    syms = tuple(res["symbols"])
    names = [s.split("/")[0] for s in syms]
    rows = []
    for sym in syms:
        for kind in ("mid", "trade"):
            r = res["symbols"][sym][kind]
            rows.append([sym, kind, f"{r['observations']:,}", f"{r['tick_vol_daily']:.2f}",
                         *(f"{r['vol_daily'][STEPS_S.index(s)]:.2f}" for s in (1.0, 300.0)),
                         f"{r['tsrv_vol_daily']:.2f}", f"{r['noise_bound_bps']:.3f}"])  # fmt: skip
    vol_table = md_table(["pair", "price", "observations", "every change", "1 s", "5 min",
                          "two-scale", "noise at most (bps)"], rows)  # fmt: skip
    e = res["epps"]
    erows = [[f"{s:g} s", f"{g['corr']:.2f}", f"{g['n']:,}"]
             for s, g in zip(STEPS_S, e["grid"], strict=True)]  # fmt: skip
    epps_table = md_table(["sampling", "correlation", "returns per grid"], erows)
    corr = [g["corr"] for g in e["grid"]]
    k_max = int(np.argmax(corr))
    ll = np.array(e["lead_lag"])
    zero = SHIFTS_S.index(0.0)
    before, after = half_width(SHIFTS, ll)
    S_ = res["symbols"]
    sig = {n: S_[s]["mid"]["vol_daily"][STEPS_S.index(1.0)] / S_[s]["mid"]["vol_daily"][
        STEPS_S.index(300.0)] for n, s in zip(names, syms, strict=True)}  # fmt: skip
    ratio = {n: S_[s]["mid"]["ratio_tick_tsrv"] for n, s in zip(names, syms, strict=True)}
    noise = {n: S_[s]["mid"]["noise_bound_bps"] for n, s in zip(names, syms, strict=True)}
    ticks = [S_[s]["mid"]["noise_bound_bps"] / S_[s]["tick_bps"] for s in syms]
    comp = ""
    if itch is not None:
        ic = [g["corr"] for g in itch["epps"]["grid"]]
        comp = (f" AAPL and MSFT went from {ic[0]:.2f} to a peak of {max(ic):.2f}, with "
                f"Hayashi-Yoshida at {itch['epps']['hy']:.2f}.")  # fmt: skip
    cov = {s: S_[s]["coverage"] for s in syms}
    fig = plotting.picture_md(
        "reports/figures/volatility-kraken.png", "Realised volatility, Kraken"
    )
    note = (
        "Returns are taken inside one session only; volatility is scaled to a 24-hour day "
        "from the time covered, and two-scale RV is summed over sessions with at least "
        f"{MIN_OBS} observations."
    )
    return f"""
{kraken_intro("volatility_study", cov, note)}

{fig}

{vol_table}

- {_sig_text(sig)} Sampling every change gives {ratio[names[0]]:.2f} ({names[0]}) and
  {ratio[names[1]]:.2f} ({names[1]}) times the two-scale volatility. The noise bound is
  {noise[names[0]]:.3f} and {noise[names[1]]:.3f} bps, or {ticks[0]:.1f} and {ticks[1]:.1f}
  ticks (AAPL and MSFT: {_itch_noise(itch)}).
- Trade prices sampled at every fill give {_trade_ratio(res, syms[0]):.2f} ({names[0]}) and
  {_trade_ratio(res, syms[1]):.2f} ({names[1]}) times the two-scale volatility of the mid: fills
  that bounce between the bid and the ask, and fills deep in the book, add variance that is not
  in the price.
- Volatility sampled at 5 minutes is {S_[syms[0]]["mid"]["vol_daily"][STEPS_S.index(300.0)]:.2f}%
  ({names[0]}) and {S_[syms[1]]["mid"]["vol_daily"][STEPS_S.index(300.0)]:.2f}% ({names[1]}) a
  day over these {_window(cov)}.

{names[0]}-{names[1]} correlation of mid returns by sampling interval, over the
{e["joint_hours"]:.1f} hours both books were live, against Hayashi-Yoshida ({e["hy"]:.2f}):

{epps_table}

- The correlation is {corr[0]:.2f} at {STEPS_S[0]:g} s and peaks at {corr[k_max]:.2f} at
  {STEPS_S[k_max]:g} s ({e["grid"][k_max]["n"]:,} returns, so the peak's place is rough; it is
  {corr[STEPS_S.index(60.0)]:.2f} at 60 s).{comp}
- Hayashi-Yoshida gives {e["hy"]:.2f}{_hy_text(e["hy"], corr[STEPS_S.index(10.0)])}. Shifting
  one clock, the covariance is
  {ll[zero]:.2f} at zero shift and falls to half of that {before:.2f} s away with
  {names[1]} leading and {after:.2f} s away with {names[0]} leading.
  {_lead_text(before, after, names)}
- One week of two pairs: the level of volatility is that week's, and the correlation of two
  coins that share most of their news may be higher or lower in other weeks.
"""


def _sig_text(sig: dict[str, float]) -> str:
    up = [n for n, r in sig.items() if r > 1.15]
    down = [n for n, r in sig.items() if r < 0.87]
    parts = ", ".join(f"{r:.2f} ({n})" for n, r in sig.items())
    if up:
        return (
            f"Volatility sampled at 1 s is {parts} times that at 5 minutes: a rise at fine "
            "sampling, the mark of noise."
        )
    if down:
        return (
            f"Volatility sampled at 1 s is {parts} times that at 5 minutes: lower at fine "
            "sampling, as when prices adjust in runs."
        )
    return (
        f"Volatility sampled at 1 s is {parts} times that at 5 minutes: no clear rise at "
        "fine sampling."
    )


def _trade_ratio(res: dict[str, Any], sym: str) -> float:
    s = res["symbols"][sym]
    return float(s["trade"]["tick_vol_daily"] / s["mid"]["tsrv_vol_daily"])


def _hy_text(hy: float, at10: float) -> str:
    if hy >= 0.5 * at10:
        return ""
    return (
        f", under half the {at10:.2f} seen on a 10 s grid: the two move together with "
        "delays, which an estimator pairing only overlapping intervals cannot see"
    )


def _itch_noise(itch: dict[str, Any] | None) -> str:
    if itch is None:
        return "not run"
    v = [s["mid"]["noise_bound_bps"] for s in itch["symbols"].values()]
    return f"{min(v):.2f} to {max(v):.2f} bps"


def _lead_text(before: float, after: float, names: list[str]) -> str:
    """Which side the comovement reaches further on, from the two half-widths."""
    if max(before, after) < 1.5 * min(before, after):
        return "The two half-widths are within a factor of 1.5: neither pair clearly leads."
    lead = names[1] if before > after else names[0]
    return f"The profile reaches further on the side where {lead} leads."


def run(repo: Path, source: Source = ITCH) -> dict[str, Any]:
    res = run_all(repo, source)
    if source.key == "itch":
        plotting.save_light_dark(lambda t: _figure(res, t),
                                 repo / "reports" / "figures" / "volatility.png")  # fmt: skip
        (repo / "reports" / "volatility.json").write_text(json.dumps(res, indent=2) + "\n")
        inject_file(repo / "README.md", "VOLATILITY", readme_block(res))
        return res
    tag = f"-{source.key}"
    plotting.save_light_dark(lambda t: _figure_spans(res, t),
                             repo / "reports" / "figures" / f"volatility{tag}.png")  # fmt: skip
    (repo / "reports" / f"volatility{tag}.json").write_text(json.dumps(res, indent=2) + "\n")
    prior_path = repo / "reports" / "volatility.json"
    prior = json.loads(prior_path.read_text()) if prior_path.exists() else None
    inject_file(repo / "README.md", "VOLATILITY_KRAKEN", readme_block_kraken(res, prior))
    return res


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[3], parse_source(None, __doc__))
