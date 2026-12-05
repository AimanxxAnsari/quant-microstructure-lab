"""Realised volatility, the signature plot and the Epps effect on a Nasdaq ITCH day (H2.5):

    uv run python -m quant_micro.studies.volatility_study   (or make volatility)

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
from quant_micro.studies.signs_study import DAY, SYMBOLS
from quant_micro.tape import TapeData, extract, load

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


def run_all(repo: Path) -> dict[str, Any]:
    tape_dir = repo / "data" / "itch" / "tape" / DAY
    extract(repo / "data" / "itch" / f"{DAY}.NASDAQ_ITCH50.gz", SYMBOLS, tape_dir)
    tapes = {s: load(tape_dir, s) for s in SYMBOLS}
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


def run(repo: Path) -> dict[str, Any]:
    res = run_all(repo)
    plotting.save_light_dark(lambda t: _figure(res, t),
                             repo / "reports" / "figures" / "volatility.png")  # fmt: skip
    (repo / "reports" / "volatility.json").write_text(json.dumps(res, indent=2) + "\n")
    inject_file(repo / "README.md", "VOLATILITY", readme_block(res))
    return res


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[3])
