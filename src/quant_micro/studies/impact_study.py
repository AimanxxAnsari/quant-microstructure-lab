"""Price impact of market orders on a Nasdaq ITCH day (H2.4):

    uv run python -m quant_micro.studies.impact_study   (or make impact)

AAPL and MSFT on 30 July 2019 (cached tape). Executions are merged into market orders; then
the response function R(l) for l = 1 to 300 orders, the autocorrelation of order signs and
its power-law exponent over lags 1 to 50 (where it stays above the noise floor for both
stocks), and the one-order response against order size in ten volume buckets.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from quant_micro import impact as im
from quant_micro import plotting
from quant_micro.reporting import inject_file, md_table
from quant_micro.studies.signs_study import DAY, SYMBOLS
from quant_micro.tape import extract, load

LAGS = np.unique(np.round(np.logspace(0, np.log10(300), 22)).astype(int))
ACF_LAGS = np.arange(1, 201)
GAMMA_RANGE = (1, 50)
N_SIZE = 10


def run_all(repo: Path) -> dict[str, Any]:
    tape_dir = repo / "data" / "itch" / "tape" / DAY
    extract(repo / "data" / "itch" / f"{DAY}.NASDAQ_ITCH50.gz", SYMBOLS, tape_dir)
    out: dict[str, Any] = {"day": "2019-07-30", "symbols": {}}
    for sym in SYMBOLS:
        o = im.orders(load(tape_dir, sym))
        r, se = im.response(o, LAGS)
        acf = im.sign_acf(o, ACF_LAGS)
        sel = (ACF_LAGS >= GAMMA_RANGE[0]) & (ACF_LAGS <= GAMMA_RANGE[1])
        g = im.power_fit(ACF_LAGS[sel].astype(float), acf[sel])
        b = im.by_size(o, N_SIZE)
        p = im.power_fit(b.volume, b.response)
        out["symbols"][sym] = {
            "executions": o.executions, "orders": int(o.sign.size),
            "buy_share": float(np.mean(o.sign > 0)), "median_volume": float(np.median(o.volume)),
            "response": {"lags": LAGS.tolist(), "r": r.tolist(), "se": se.tolist()},
            "acf": acf.tolist(), "noise_floor": 2 / np.sqrt(o.sign.size),
            "gamma": {"value": -g.beta, "se": g.beta_se, "r2": g.r2, "intercept": g.alpha},
            "size": {"volume": b.volume.tolist(), "response": b.response.tolist(),
                     "se": b.se.tolist(), "count": b.count.tolist()},
            "psi": {"value": p.beta, "se": p.beta_se, "r2": p.r2, "intercept": p.alpha},
        }  # fmt: skip
    return out


def _figure(res: dict[str, Any], t: plotting.Theme) -> plt.Figure:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.5, 4.2))
    for i, sym in enumerate(SYMBOLS):
        s, c = res["symbols"][sym], t.series[i]
        lag, r, se = (np.array(s["response"][k]) for k in ("lags", "r", "se"))
        ax1.fill_between(lag, r - 2 * se, r + 2 * se, color=c, alpha=0.15, lw=0)
        ax1.plot(lag, r, marker="o", ms=3, color=c, lw=1.4, label=sym)
        acf = np.array(s["acf"])
        pos = acf > 0
        ax2.plot(ACF_LAGS[pos], acf[pos], "o", ms=2.5, color=c, alpha=0.7, label=sym)
        g = s["gamma"]
        x = np.arange(GAMMA_RANGE[0], GAMMA_RANGE[1] + 1, dtype=float)
        ax2.plot(x, np.exp(g["intercept"]) * x ** -g["value"], color=c, lw=1.4)
        ax2.axhline(s["noise_floor"], color=c, lw=0.9, ls=":")
        z = s["size"]
        v, rr, ee = np.array(z["volume"]), np.array(z["response"]), np.array(z["se"])
        ax3.errorbar(v, rr, yerr=2 * ee, fmt="o", ms=4, color=c, lw=1.0, capsize=2, label=sym)
        p = s["psi"]
        grid = np.geomspace(v.min(), v.max(), 30)
        ax3.plot(grid, np.exp(p["intercept"]) * grid ** p["value"], color=c, lw=1.2)
    ax1.axhline(0, color=t.baseline, lw=0.8)
    ax1.set_ylim(-1.0, 3.0)  # the band runs off the panel at long lags; the curve stays visible
    ax1.set_xscale("log")
    ax1.set_xlabel("orders later (l)")
    ax1.set_ylabel("mid move in the order's direction (ticks)")
    plotting.title(ax1, "Response function R(l)",
                   "band: about 2 standard errors (clipped at long lags)", t)  # fmt: skip
    plotting.legend_top(ax1, t=t, loc="upper left")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("lag (orders)")
    ax2.set_ylabel("autocorrelation of order signs")
    plotting.title(ax2, "Order flow has long memory",
                   f"lines: power law over lags {GAMMA_RANGE[0]} to {GAMMA_RANGE[1]}; "
                   "dotted: noise floor", t)  # fmt: skip
    plotting.legend_top(ax2, t=t, loc="upper right")
    ax3.set_xscale("log")
    ax3.set_yscale("log")
    ax3.set_xlabel("order size (shares, bucket mean)")
    ax3.set_ylabel("one-order response R(1 | v) (ticks)")
    plotting.title(ax3, "Impact grows slowly with order size",
                   "lines: power law; bars: about 2 standard errors", t)  # fmt: skip
    plotting.legend_top(ax3, t=t, loc="upper left")
    fig.tight_layout()
    return fig


def readme_block(res: dict[str, Any]) -> str:
    rows = []
    for sym in SYMBOLS:
        s = res["symbols"][sym]
        r, se = np.array(s["response"]["r"]), np.array(s["response"]["se"])
        k = int(np.argmin(np.abs(LAGS - 30)))
        rows.append([sym, f"{s['executions']:,}", f"{s['orders']:,}",
                     f"{100 * s['buy_share']:.0f}%", f"{r[0]:.2f}",
                     f"{r[k]:.2f} +- {se[k]:.2f}",
                     f"{s['gamma']['value']:.2f} +- {s['gamma']['se']:.2f}",
                     f"{s['psi']['value']:.2f} +- {s['psi']['se']:.2f}"])  # fmt: skip
    table = md_table(["stock", "executions", "market orders", "buys", "R(1) (ticks)",
                      f"R({LAGS[int(np.argmin(np.abs(LAGS - 30)))]}) (ticks)", "gamma",
                      "psi"], rows)  # fmt: skip
    a, m = res["symbols"]["AAPL"], res["symbols"]["MSFT"]
    se300 = max(s["response"]["se"][-1] for s in (a, m))
    ratio = {s: res["symbols"][s]["size"]["response"][-1] / res["symbols"][s]["size"]["response"][0]
             for s in SYMBOLS}  # fmt: skip
    vratio = {s: res["symbols"][s]["size"]["volume"][-1] / res["symbols"][s]["size"]["volume"][0]
              for s in SYMBOLS}  # fmt: skip
    first_below = {s: int(ACF_LAGS[np.argmax(np.array(res["symbols"][s]["acf"])
                                             < res["symbols"][s]["noise_floor"])])
                   for s in SYMBOLS}  # fmt: skip
    late = [s for s in SYMBOLS if first_below[s] < GAMMA_RANGE[1]]
    below_one = [
        s
        for s in SYMBOLS
        if res["symbols"][s]["gamma"]["value"] + 2 * res["symbols"][s]["gamma"]["se"] < 1
    ]
    gamma_text = (f"gamma below 1 by more than two standard errors for {' and '.join(below_one)}"
                  if below_one else "gamma not clearly below 1")  # fmt: skip
    caveat = (f" ({' and '.join(late)} dips into the noise before lag {GAMMA_RANGE[1]}, so "
              f"{'its' if len(late) == 1 else 'their'} exponent is the less certain)"
              if late else "")  # fmt: skip
    fig = plotting.picture_md("reports/figures/impact.png", "Price impact")
    return f"""
Generated by `uv run python -m quant_micro.studies.impact_study` from the Nasdaq ITCH day of
{res["day"]}. A market order that sweeps several resting orders shows as several executions
with one timestamp and side, so those are merged back into one order. With order signs
$\\varepsilon_n$ and $m_n$ the mid just before order $n$ (ticks):

$$ R(\\ell) = \\operatorname{{Cov}}(\\varepsilon_n,\\, m_{{n+\\ell}} - m_n), \\qquad
C(\\ell) = \\operatorname{{Corr}}(\\varepsilon_n, \\varepsilon_{{n+\\ell}})
\\sim \\ell^{{-\\gamma}}, \\qquad R(1 \\mid v) \\sim v^{{\\psi}}. $$

{fig}

{table}

- One order moves the mid {a["response"]["r"][0]:.2f} (AAPL) and {m["response"]["r"][0]:.2f}
  (MSFT) ticks its way, and the move keeps growing over the next tens of orders, because orders
  that follow tend to have the same sign. Past a few dozen orders the error band widens to
  about {se300:.1f} ticks at l = 300: one day cannot tell whether impact then decays.
- Order signs stay correlated: the autocorrelation starts near
  {a["acf"][0]:.2f} and stays above the noise floor until lag {first_below["AAPL"]} (AAPL) and
  {first_below["MSFT"]} (MSFT). Over lags {GAMMA_RANGE[0]} to {GAMMA_RANGE[1]} it falls like
  a power law, with {gamma_text}{caveat}: long memory, usually explained by large orders being
  split into many small ones. Studies on years of data find gamma nearer 0.5; one day pins
  down only the short lags.
- Impact is strongly concave in size: the largest orders are {vratio["AAPL"]:.0f} (AAPL) and
  {vratio["MSFT"]:.0f} (MSFT) times the smallest but move the mid only {ratio["AAPL"]:.1f} and
  {ratio["MSFT"]:.1f} times as far (psi well below 1, in line with published values of 0.1 to
  0.5). This is the impact of single orders; anonymous data cannot link orders into
  metaorders, so the square-root law for metaorders is not tested here.
"""


def run(repo: Path) -> dict[str, Any]:
    res = run_all(repo)
    plotting.save_light_dark(lambda t: _figure(res, t), repo / "reports" / "figures" / "impact.png")
    (repo / "reports" / "impact.json").write_text(json.dumps(res, indent=2) + "\n")
    inject_file(repo / "README.md", "IMPACT", readme_block(res))
    return res


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[3])
