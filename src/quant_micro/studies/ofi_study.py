"""Order-flow imbalance (H2.2), on the Nasdaq ITCH day or the Kraken recording:

    uv run python -m quant_micro.studies.ofi_study [--source kraken]   (or make ofi)

AAPL and MSFT on 30 July 2019, or BTC/USD and ETH/USD over the Kraken window (cached tapes;
intervals never straddle a session break). Following Cont, Kukanov and Stoikov: OFI and the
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
from quant_micro.studies.signs_study import SYMBOLS
from quant_micro.studies.sources import ITCH, Source, coverage, kraken_intro, parse_source
from quant_micro.studies.sources import window_text as _window

HORIZONS_S = (1, 10, 60)
WINDOW_NS = 30 * 60 * 10**9
MAIN = 10  # the paper's interval
NOTE_KRAKEN = (
    "The same fits in 30-minute windows; each interval lies inside one session, "
    "and sizes are in coins."
)
LABELS = {"ofi": "OFI", "trade_imbalance": "trade imbalance"}


def _windows(fits: list[tuple[ofi.Fit, float]]) -> dict[str, Any]:
    return {"n": len(fits), "mean_r2": float(np.mean([f.r2 for f, _ in fits])),
            "median_beta": float(np.median([f.beta for f, _ in fits])),
            "betas": [f.beta for f, _ in fits], "depths": [d for _, d in fits]}  # fmt: skip


def run_all(repo: Path, source: Source = ITCH) -> dict[str, Any]:
    out: dict[str, Any] = {"day": source.window, "source": source.key, "symbols": {}}
    for sym in source.symbols:
        t = source.load(repo, sym)
        res: dict[str, Any] = {"coverage": coverage(t)}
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
        ld, lb = np.log(np.array(w["depths"])), np.log(np.array(w["betas"]))
        slope = ofi.ols(ld, lb)
        lags = ofi.newey_west_lags(slope.n)
        res["depth_slope"] = {"slope": slope.beta, "se": slope.beta_se, "r2": slope.r2,
                              "intercept": slope.alpha, "windows": len(w["betas"]),
                              "hac_se": ofi.hac_se(ld, lb, lags), "hac_lags": lags}  # fmt: skip
        out["symbols"][sym] = res
    return out


def _figure(res: dict[str, Any], t: plotting.Theme) -> plt.Figure:
    syms = tuple(res["symbols"])
    names = [s.split("/")[0] for s in syms]
    unit = "shares" if res["source"] == "itch" else "coins"
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.5, 4.2))
    sc = res["symbols"][syms[0]]["scatter"]
    x, y = np.array(sc["ofi"]), np.array(sc["dmid"])
    scale = 1e3 if unit == "shares" else 1.0
    xlab = "thousand shares" if unit == "shares" else names[0]
    ax1.scatter(x / scale, y, s=4, color=t.series[0], alpha=0.35, lw=0)
    xs = np.linspace(np.nanpercentile(x, 0.5), np.nanpercentile(x, 99.5), 50)
    ax1.plot(xs / scale, sc["alpha"] + sc["beta"] * xs, color=t.ink, lw=1.2)
    ax1.set_xlim(xs[0] / scale * 1.1, xs[-1] / scale * 1.1)
    if unit == "coins":
        lo, hi = np.nanpercentile(y, [0.5, 99.5])
        ax1.set_ylim(lo * 1.3, hi * 1.3)
    ax1.set_xlabel(f"OFI over 10 s ({xlab})")
    ax1.set_ylabel("mid change (ticks)")
    where = "every 10 s of market hours" if unit == "shares" else "every 10 s of data"
    plotting.title(ax1, f"{names[0]}: price change against OFI", where, t)
    for i, sym in enumerate(syms):
        r = res["symbols"][sym]
        for reg, ls in (("ofi", "-"), ("trade_imbalance", "--")):
            ax2.plot(HORIZONS_S, [r[str(h)][reg]["mean_r2"] for h in HORIZONS_S], ls,
                     marker="o", ms=4, color=t.series[i], lw=1.4,
                     label=f"{names[i]}, {LABELS[reg]}")  # fmt: skip
    ax2.set_xscale("log")
    ax2.set_xticks(HORIZONS_S, [f"{h} s" for h in HORIZONS_S])
    ax2.set_ylim(0, 1.15)
    ax2.set_ylabel("R-squared (mean of 30-minute windows)")
    ax2.set_xlabel("interval length")
    plotting.title(ax2, "OFI explains far more than trades",
                   "solid OFI, dashed trade imbalance", t)  # fmt: skip
    ax2.legend(loc="upper left", ncol=2, frameon=False, fontsize=7.5, labelcolor=t.ink2)
    for i, sym in enumerate(syms):
        w = res["symbols"][sym][str(MAIN)]["ofi"]
        d, b = np.array(w["depths"]), np.array(w["betas"])
        keep = b > 0  # a log axis cannot show the rare negative window slope
        d, b = d[keep], b[keep]
        ax3.scatter(d, b, s=18 if unit == "shares" else 8, color=t.series[i], label=names[i])
        ds = res["symbols"][sym]["depth_slope"]
        grid = np.linspace(d.min(), d.max(), 20)
        ax3.plot(grid, np.exp(ds["intercept"]) * grid ** ds["slope"], color=t.series[i], lw=1.2)
        mid = np.exp(np.mean(np.log(d)))
        ref = np.exp(np.mean(np.log(b))) * (grid / mid) ** -1.0
        ax3.plot(grid, ref, color=t.series[i], lw=0.9, ls=":")
    ax3.set_xscale("log")
    ax3.set_yscale("log")
    ax3.set_xlabel(f"mean depth at the best quotes ({unit})")
    ax3.set_ylabel(f"slope (ticks per {unit[:-1]})")
    plotting.title(
        ax3,
        "Deeper book, smaller impact" if unit == "shares" else "Slope against depth",
        "dotted: slope -1 (the paper)",
        t,
    )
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


def readme_block_kraken(res: dict[str, Any], itch: dict[str, Any] | None) -> str:
    syms = tuple(res["symbols"])
    rows = []
    for sym in syms:
        for h in HORIZONS_S:
            r = res["symbols"][sym][str(h)]
            rows.append([sym, f"{h} s", f"{r['ofi']['mean_r2']:.2f}",
                         f"{r['trade_imbalance']['mean_r2']:.2f}", f"{r['pooled_r2']:.2f}",
                         f"{r['ofi']['median_beta']:.2f}", str(r["ofi"]["n"])])  # fmt: skip
    table = md_table(["pair", "interval", "OFI R-squared (window mean)",
                      "trade imbalance R-squared", "OFI R-squared (whole window)",
                      "median slope (ticks per coin)", "windows"], rows)  # fmt: skip
    m = {s: res["symbols"][s][str(MAIN)] for s in syms}
    ds = {s: res["symbols"][s]["depth_slope"] for s in syms}
    away = {s: abs(ds[s]["slope"] + 1) / ds[s]["hac_se"] for s in syms}
    b, e = syms
    ofi = {s: 100 * m[s]["ofi"]["mean_r2"] for s in syms}
    ti = {s: 100 * m[s]["trade_imbalance"]["mean_r2"] for s in syms}
    comp = ""
    if itch is not None:
        io = [100 * v[str(MAIN)]["ofi"]["mean_r2"] for v in itch["symbols"].values()]
        it = [100 * v[str(MAIN)]["trade_imbalance"]["mean_r2"] for v in itch["symbols"].values()]
        comp = (f" On the ITCH day the same numbers were {min(io):.0f} to {max(io):.0f}% for OFI "
                f"and {min(it):.0f} to {max(it):.0f}% for trades.")  # fmt: skip

    def verdict(sym: str) -> str:
        zero = abs(ds[sym]["slope"]) / ds[sym]["hac_se"] < 2
        if away[sym] < 2 and zero:
            return "too uncertain to tell -1 from 0"
        if away[sym] < 2:
            return "consistent with the paper's -1"
        if ds[sym]["slope"] < -1:
            return f"{away[sym]:.1f} standard errors steeper than -1"
        if zero:
            return "no fall with depth at all: within two standard errors of 0"
        if ds[sym]["slope"] > 0:
            return "the slope rises with depth, the opposite of the paper"
        return f"{away[sym]:.1f} standard errors flatter than -1"

    cov = {s: res["symbols"][s]["coverage"] for s in syms}
    fig = plotting.picture_md("reports/figures/ofi-kraken.png", "Order-flow imbalance, Kraken")
    return f"""
{kraken_intro("ofi_study", cov, NOTE_KRAKEN)}

{fig}

{table}

- Over {MAIN} s intervals OFI explains {ofi[b]:.0f}% (BTC) and {ofi[e]:.0f}% (ETH) of the mid's
  moves on average across windows; signed trade volume {ti[b]:.0f}% and {ti[e]:.0f}%.{comp}
- Across {ds[b]["windows"]} and {ds[e]["windows"]} windows, log slope on log mean depth gives
  {ds[b]["slope"]:.2f} +- {ds[b]["hac_se"]:.2f} (BTC, {verdict(b)}) and
  {ds[e]["slope"]:.2f} +- {ds[e]["hac_se"]:.2f} (ETH, {verdict(e)}). Errors are Newey-West with
  {ds[b]["hac_lags"]} lags, since neighbouring windows move together; the classical errors
  would be {ds[b]["se"]:.2f} and {ds[e]["se"]:.2f}.
- Depth here is the size at the best price only, and on these books the next level is often
  far away, so it may measure the cost of a move badly. {_window(cov)} of one venue in one
  week cannot say whether any of this holds elsewhere.
"""


def run(repo: Path, source: Source = ITCH) -> dict[str, Any]:
    res = run_all(repo, source)
    tag = "" if source.key == "itch" else f"-{source.key}"
    plotting.save_light_dark(lambda t: _figure(res, t),
                             repo / "reports" / "figures" / f"ofi{tag}.png")  # fmt: skip
    symbols = {s: {k: v for k, v in r.items() if k != "scatter"}
               for s, r in res["symbols"].items()}  # fmt: skip
    slim = {"day": res["day"], "source": res["source"], "symbols": symbols}
    (repo / "reports" / f"ofi{tag}.json").write_text(json.dumps(slim, indent=2) + "\n")
    if source.key == "itch":
        inject_file(repo / "README.md", "OFI", readme_block(res))
    else:
        prior_path = repo / "reports" / "ofi.json"
        prior = json.loads(prior_path.read_text()) if prior_path.exists() else None
        inject_file(repo / "README.md", "OFI_KRAKEN", readme_block_kraken(res, prior))
    return res


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[3], parse_source(None, __doc__))
