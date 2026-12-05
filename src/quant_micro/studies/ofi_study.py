"""Order-flow imbalance on a Nasdaq ITCH day (H2.2):

    uv run python -m quant_micro.studies.ofi_study   (or make ofi)

AAPL and MSFT on 30 July 2019 (cached tape). Following Cont, Kukanov and Stoikov: OFI and the
mid change in ticks over intervals of 1, 10 and 60 seconds; a regression in each 30-minute
window of market hours (13 windows); trade imbalance (true signs) as the comparison; and the
window slopes against the window's mean depth at the best quotes, in logs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from quant_micro import ofi, plotting
from quant_micro.reporting import inject_file, md_table
from quant_micro.studies.signs_study import DAY, SYMBOLS
from quant_micro.tape import extract, load

HORIZONS_S = (1, 10, 60)
WINDOW_NS = 30 * 60 * 10**9
MAIN = 10  # the paper's interval


def _windows(fits: list[tuple[ofi.Fit, float]]) -> dict[str, Any]:
    return {"n": len(fits), "mean_r2": float(np.mean([f.r2 for f, _ in fits])),
            "median_beta": float(np.median([f.beta for f, _ in fits])),
            "betas": [f.beta for f, _ in fits], "depths": [d for _, d in fits]}  # fmt: skip


def run_all(repo: Path) -> dict[str, Any]:
    tape_dir = repo / "data" / "itch" / "tape" / DAY
    extract(repo / "data" / "itch" / f"{DAY}.NASDAQ_ITCH50.gz", SYMBOLS, tape_dir)
    out: dict[str, Any] = {"day": "2019-07-30", "symbols": {}}
    for sym in SYMBOLS:
        t = load(tape_dir, sym)
        res: dict[str, Any] = {}
        for h in HORIZONS_S:
            iv = ofi.intervals(t, h * 10**9)
            pooled = ofi.ols(iv.ofi, iv.dmid_ticks)
            res[str(h)] = {
                "ofi": _windows(ofi.window_fits(iv, t.open_ns, WINDOW_NS, "ofi")),
                "trade_imbalance": _windows(
                    ofi.window_fits(iv, t.open_ns, WINDOW_NS, "trade_imbalance")),
                "pooled_r2": pooled.r2, "pooled_beta": pooled.beta,
            }  # fmt: skip
            if h == MAIN:
                res["scatter"] = {"ofi": iv.ofi.tolist(), "dmid": iv.dmid_ticks.tolist(),
                                  "beta": pooled.beta, "alpha": pooled.alpha}  # fmt: skip
        w = res[str(MAIN)]["ofi"]
        slope = ofi.ols(np.log(np.array(w["depths"])), np.log(np.array(w["betas"])))
        res["depth_slope"] = {"slope": slope.beta, "se": slope.beta_se, "r2": slope.r2,
                              "intercept": slope.alpha}  # fmt: skip
        out["symbols"][sym] = res
    return out


def _figure(res: dict[str, Any], t: plotting.Theme) -> plt.Figure:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.5, 4.2))
    sc = res["symbols"]["AAPL"]["scatter"]
    x, y = np.array(sc["ofi"]), np.array(sc["dmid"])
    ax1.scatter(x / 1e3, y, s=4, color=t.series[0], alpha=0.35, lw=0)
    xs = np.linspace(np.nanpercentile(x, 0.5), np.nanpercentile(x, 99.5), 50)
    ax1.plot(xs / 1e3, sc["alpha"] + sc["beta"] * xs, color=t.ink, lw=1.2)
    ax1.set_xlim(xs[0] / 1e3 * 1.1, xs[-1] / 1e3 * 1.1)
    ax1.set_xlabel("OFI over 10 s (thousand shares)")
    ax1.set_ylabel("mid change (ticks)")
    plotting.title(ax1, "AAPL: price change against OFI", "every 10 s of market hours", t)
    for i, sym in enumerate(SYMBOLS):
        r = res["symbols"][sym]
        for reg, ls in (("ofi", "-"), ("trade_imbalance", "--")):
            ax2.plot(HORIZONS_S, [r[str(h)][reg]["mean_r2"] for h in HORIZONS_S], ls,
                     marker="o", ms=4, color=t.series[i], lw=1.4,
                     label=f"{sym}, {'OFI' if reg == 'ofi' else 'trade imbalance'}")  # fmt: skip
    ax2.set_xscale("log")
    ax2.set_xticks(HORIZONS_S, [f"{h} s" for h in HORIZONS_S])
    ax2.set_ylim(0, 1.15)
    ax2.set_ylabel("R-squared (mean of 30-minute windows)")
    ax2.set_xlabel("interval length")
    plotting.title(ax2, "OFI explains far more than trades",
                   "solid OFI, dashed trade imbalance", t)  # fmt: skip
    ax2.legend(loc="upper left", ncol=2, frameon=False, fontsize=7.5, labelcolor=t.ink2)
    for i, sym in enumerate(SYMBOLS):
        w = res["symbols"][sym][str(MAIN)]["ofi"]
        d, b = np.array(w["depths"]), np.array(w["betas"])
        ax3.scatter(d, b, s=18, color=t.series[i], label=sym)
        ds = res["symbols"][sym]["depth_slope"]
        grid = np.linspace(d.min(), d.max(), 20)
        ax3.plot(grid, np.exp(ds["intercept"]) * grid ** ds["slope"], color=t.series[i], lw=1.2)
        mid = np.exp(np.mean(np.log(d)))
        ref = np.exp(np.mean(np.log(b))) * (grid / mid) ** -1.0
        ax3.plot(grid, ref, color=t.series[i], lw=0.9, ls=":")
    ax3.set_xscale("log")
    ax3.set_yscale("log")
    ax3.set_xlabel("mean depth at the best quotes (shares)")
    ax3.set_ylabel("slope (ticks per share)")
    plotting.title(ax3, "Deeper book, smaller impact", "dotted: slope -1 (the paper)", t)
    plotting.legend_top(ax3, t=t, loc="upper right")
    fig.tight_layout()
    return fig


def _verdict(away: dict[str, float]) -> str:
    fits = [s for s in SYMBOLS if away[s] < 2]
    steeper = [s for s in SYMBOLS if away[s] >= 2]
    parts = []
    if fits:
        parts.append(f"{' and '.join(fits)} {'is' if len(fits) == 1 else 'are'} consistent "
                     "with it")  # fmt: skip
    if steeper:
        parts.append(f"for {' and '.join(steeper)} impact fell faster than one over depth")
    return "; ".join(parts)


def readme_block(res: dict[str, Any]) -> str:
    rows = []
    for sym in SYMBOLS:
        for h in HORIZONS_S:
            r = res["symbols"][sym][str(h)]
            rows.append([sym, f"{h} s", f"{r['ofi']['mean_r2']:.2f}",
                         f"{r['trade_imbalance']['mean_r2']:.2f}", f"{r['pooled_r2']:.2f}",
                         f"{r['ofi']['median_beta']:.2e}"])  # fmt: skip
    table = md_table(["stock", "interval", "OFI R-squared (window mean)",
                      "trade imbalance R-squared", "OFI R-squared (whole day)",
                      "median slope (ticks per share)"], rows)  # fmt: skip
    m = {s: res["symbols"][s][str(MAIN)] for s in SYMBOLS}
    ds = {s: res["symbols"][s]["depth_slope"] for s in SYMBOLS}
    away = {s: abs(ds[s]["slope"] + 1) / ds[s]["se"] for s in SYMBOLS}
    fig = plotting.picture_md("reports/figures/ofi.png", "Order-flow imbalance")
    return f"""
Generated by `uv run python -m quant_micro.studies.ofi_study` from the Nasdaq ITCH day of
{res["day"]}. Following Cont, Kukanov and Stoikov (2014), every change n of the best quotes
contributes

$$ e_n = \\mathbb{{1}}_{{P^b_n \\ge P^b_{{n-1}}}} q^b_n
 - \\mathbb{{1}}_{{P^b_n \\le P^b_{{n-1}}}} q^b_{{n-1}}
 - \\mathbb{{1}}_{{P^a_n \\le P^a_{{n-1}}}} q^a_n
 + \\mathbb{{1}}_{{P^a_n \\ge P^a_{{n-1}}}} q^a_{{n-1}}, $$

OFI over an interval is their sum, and $\\Delta P = \\alpha + \\beta\\,\\text{{OFI}} + \\varepsilon$
(mid change in ticks) is fitted in each 30-minute window of market hours. Trade imbalance
(signed traded shares, true signs) over the same intervals is the comparison.

{fig}

{table}

- Over {MAIN} s intervals OFI explains {100 * m["AAPL"]["ofi"]["mean_r2"]:.0f}% (AAPL) and
  {100 * m["MSFT"]["ofi"]["mean_r2"]:.0f}% (MSFT) of the mid's moves on average across windows;
  trade imbalance {100 * m["AAPL"]["trade_imbalance"]["mean_r2"]:.0f}% and
  {100 * m["MSFT"]["trade_imbalance"]["mean_r2"]:.0f}%. Prices respond to the queues at the best
  quotes, of which trades are only one part.
- The slope falls as depth rises, as the paper finds: regressing log slope on log mean depth
  across the 13 windows gives {ds["AAPL"]["slope"]:.2f} +- {ds["AAPL"]["se"]:.2f} (AAPL) and
  {ds["MSFT"]["slope"]:.2f} +- {ds["MSFT"]["se"]:.2f} (MSFT). The paper's -1 lies
  {away["AAPL"]:.1f} and {away["MSFT"]:.1f} standard errors away: {_verdict(away)}. Thirteen
  windows on one day; not a test of the paper.
"""


def run(repo: Path) -> dict[str, Any]:
    res = run_all(repo)
    plotting.save_light_dark(lambda t: _figure(res, t), repo / "reports" / "figures" / "ofi.png")
    symbols = {s: {k: v for k, v in r.items() if k != "scatter"}
               for s, r in res["symbols"].items()}  # fmt: skip
    slim = {"day": res["day"], "symbols": symbols}
    (repo / "reports" / "ofi.json").write_text(json.dumps(slim, indent=2) + "\n")
    inject_file(repo / "README.md", "OFI", readme_block(res))
    return res


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[3])
