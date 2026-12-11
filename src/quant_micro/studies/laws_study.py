"""Whole-market laws on the 7 free ITCH days (H6, ADR-0023):

    make itch-days h6-tables
    uv run python -m quant_micro.studies.laws_study   (or make laws)

Reads the per-stock tables (data/h6, built by ``cross_section``) and tests, across every stock
in the universe ($1+, 500+ market orders):

* H6.1 the spread against volatility per trade (Wyart, Bouchaud, Kockelkoren, Potters and
  Vettorazzo 2008): log spread at market orders on log sigma_1, pooled over days with
  intervals from resampling stocks, per day with the stability rule, by tick class, without
  ETPs;
* H6.2 where the tick binds: time at one tick against price, and Dayri and Rosenbaum's eta
  (every print, displayed trades, one move per market order) by tick class;
* H6.3 the impact of one market order against its size, in units of sigma_1 and of the
  stock's average order (Lillo, Farmer and Mantegna 2003);
* H6.4 intraday patterns: spread, volume and volatility per 15 minutes against each
  stock-day's own level, medians across stock-days.

Writes reports/laws.json (statistics across stocks only), the figures and the README section.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from matplotlib.ticker import FormatStrFormatter

from quant_micro import laws, plotting
from quant_micro.book_stats import N_BUCKETS, TICK
from quant_micro.cross_section import universe
from quant_micro.errors import DataInputError
from quant_micro.reporting import inject_file, md_table

LARGE_TICK = 0.7  # share of two-sided time at one tick
SMALL_TICK = 0.3
BOOT = 2000
BOOT_DAY = 500
MIN_BUCKET_ORDERS = 20  # impact: orders in a size bucket for it to count
SIZE_EDGES = np.arange(-3.0, 4.01, 0.5)  # log of order size over the stock-day's average
FIT_RANGE = (-2.0, 2.5)  # where the impact power law is fitted


def load(h6_dir: Path) -> pa.Table:
    """Every day's table, universe rows only, with a ``day`` column."""
    parts = []
    for f in sorted(h6_dir.glob("*.parquet")):
        t = pq.read_table(f)
        t = t.filter(pa.array(universe(t)))
        parts.append(t.append_column("day", pa.array([f.stem] * t.num_rows)))
    if not parts:
        raise DataInputError(f"no day tables in {h6_dir}: run make itch-days h6-tables")
    return pa.concat_tables(parts)


def col(t: pa.Table, name: str) -> np.ndarray:
    return np.asarray(t.column(name).to_numpy(zero_copy_only=False))


# ------------------------------------------------------------------ H6.1


def _slope_fn(x: np.ndarray, y: np.ndarray):  # type: ignore[no-untyped-def]
    return lambda rows: laws.ols(x[rows], y[rows]).slope


def spread_law(t: pa.Table) -> dict[str, Any]:
    s, sig = col(t, "spread_at_orders").astype(float), col(t, "sigma1").astype(float)
    ok = (s > 0) & (sig > 0)
    x, y = np.log(sig[ok]), np.log(s[ok])
    sym, day = col(t, "symbol")[ok], col(t, "day")[ok]
    one, etp = col(t, "one_tick_share").astype(float)[ok], col(t, "etp").astype(bool)[ok]
    fit = laws.ols(x, y)
    se, lo, hi = laws.bootstrap_by_group(sym, _slope_fn(x, y), BOOT)
    ratio = s[ok] / sig[ok]
    r_se, r_lo, r_hi = laws.bootstrap_by_group(sym, lambda r: float(np.median(ratio[r])), BOOT)
    out: dict[str, Any] = {
        "n": fit.n, "stocks": len(np.unique(sym)), "slope": fit.slope, "r2": fit.r2,
        "intercept": fit.intercept, "slope_se": se, "slope_ci": [lo, hi],
        "theil_sen": laws.theil_sen(x, y), "median_ratio": float(np.median(ratio)),
        "median_ratio_ci": [r_lo, r_hi], "days": {}, "classes": {},
    }  # fmt: skip
    for d in sorted(set(day)):
        m = day == d
        f = laws.ols(x[m], y[m])
        dse, dlo, dhi = laws.bootstrap_by_group(sym[m], _slope_fn(x[m], y[m]), BOOT_DAY)
        out["days"][d] = {"n": f.n, "slope": f.slope, "r2": f.r2, "se": dse, "ci": [dlo, dhi],
                          "stable": laws.stable(f.slope, dse, fit.slope, se)}  # fmt: skip
    groups = {"large tick": one >= LARGE_TICK, "small tick": one < SMALL_TICK,
              "between": (one >= SMALL_TICK) & (one < LARGE_TICK),
              "without ETPs": ~etp}  # fmt: skip
    for name, m in groups.items():
        if len(np.unique(sym[m])) < 10:  # too few stocks to fit and resample
            out["classes"][name] = {"n": int(m.sum()), "slope": float("nan")}
            continue
        f = laws.ols(x[m], y[m])
        cse, clo, chi = laws.bootstrap_by_group(sym[m], _slope_fn(x[m], y[m]), BOOT_DAY)
        out["classes"][name] = {"n": f.n, "slope": f.slope, "r2": f.r2, "se": cse,
                                "ci": [clo, chi],
                                "median_ratio": float(np.median(ratio[m]))}  # fmt: skip
    out["scatter"] = {"log_sigma1": x.tolist()[::5], "log_spread": y.tolist()[::5]}
    return out


# ------------------------------------------------------------------ H6.2


def tick(t: pa.Table) -> dict[str, Any]:
    one, price = col(t, "one_tick_share").astype(float), col(t, "mid").astype(float)
    edges = np.log(np.array([1, 2, 5, 10, 20, 50, 100, 200, 500, 5000.0]))
    lp = np.log(price)
    by_price = []
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        m = (lp >= a) & (lp < b)
        if m.sum() >= 30:
            q = np.quantile(one[m], [0.25, 0.5, 0.75])
            by_price.append({"price_from": float(np.exp(a)), "price_to": float(np.exp(b)),
                             "n": int(m.sum()), "quartiles": q.tolist()})  # fmt: skip
    classes = {"large tick": one >= LARGE_TICK, "between": (one >= SMALL_TICK) & (one < LARGE_TICK),
               "small tick": one < SMALL_TICK}  # fmt: skip
    eta: dict[str, dict[str, Any]] = {}
    for name, m in classes.items():
        eta[name] = {"n": int(m.sum())}
        for k in ("eta", "eta_lit", "eta_order"):
            v = col(t, k).astype(float)[m]
            v = v[np.isfinite(v)]
            eta[name][k] = (np.quantile(v, [0.25, 0.5, 0.75]).tolist() if v.size
                            else [float("nan")] * 3)  # fmt: skip
    lit = col(t, "eta_lit").astype(float)
    ok = np.isfinite(lit)
    rank = np.corrcoef(_ranks(one[ok]), _ranks(lit[ok]))[0, 1]
    return {"one_tick_quartiles": np.quantile(one, [0.25, 0.5, 0.75]).tolist(),
            "large_share": float(np.mean(one >= LARGE_TICK)),
            "small_share": float(np.mean(one < SMALL_TICK)), "by_price": by_price,
            "eta": eta, "spearman_one_tick_eta_lit": float(rank)}  # fmt: skip


def _ranks(v: np.ndarray) -> np.ndarray:
    """Ranks from 0, tied values sharing the average of their positions (Spearman's rule)."""
    _, inverse, counts = np.unique(v, return_inverse=True, return_counts=True)
    start = np.concatenate([[0], np.cumsum(counts)[:-1]])
    return (start + (counts - 1) / 2.0)[inverse]


# ------------------------------------------------------------------ H6.3


def _impact_points(t: pa.Table) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(log size over average, impact over sigma_1, orders, row) for every size bucket of
    every stock-day with enough orders."""
    n_b = np.array(t.column("impact_by_size_n").to_pylist(), dtype=float)
    s_b = np.array(t.column("impact_by_size_sum").to_pylist(), dtype=float)
    avg = col(t, "shares").astype(float) / col(t, "orders").astype(float)
    sig = col(t, "sigma1").astype(float)
    mid_size = 1.5 * 2.0 ** np.arange(n_b.shape[1])
    rows, buckets = np.nonzero(n_b >= MIN_BUCKET_ORDERS)
    resp = s_b[rows, buckets] / n_b[rows, buckets] / (2 * TICK)  # ticks
    x = np.log(mid_size[buckets] / avg[rows])
    y = resp / sig[rows]
    return x, y, n_b[rows, buckets], rows


def _impact_fit(
    x: np.ndarray, y: np.ndarray, w: np.ndarray
) -> tuple[float, dict[str, list[float]]]:
    c, m, tw = laws.binned_means(x, y, w, SIZE_EDGES)
    keep = (m > 0) & (c >= FIT_RANGE[0]) & (c <= FIT_RANGE[1])
    return laws.ols(c[keep], np.log(m[keep])).slope, {"x": c.tolist(), "mean": m.tolist(),
                                                      "orders": tw.tolist()}  # fmt: skip


def impact(t: pa.Table) -> dict[str, Any]:
    x, y, w, rows = _impact_points(t)
    beta, curve = _impact_fit(x, y, w)
    sym = col(t, "symbol")[rows]

    def stat(r: np.ndarray) -> float:
        return _impact_fit(x[r], y[r], w[r])[0]

    se, lo, hi = laws.bootstrap_by_group(sym, stat, BOOT_DAY)
    small = curve["mean"][int(np.argmin(np.abs(np.array(curve["x"]))))]
    # the curve need not be one power law: the exponent below and above the average size
    cx, cm = np.array(curve["x"]), np.array(curve["mean"])
    below = (cx >= FIT_RANGE[0]) & (cx <= 0) & (cm > 0)
    above = (cx >= 0) & (cx <= FIT_RANGE[1]) & (cm > 0)
    return {"beta": beta, "beta_se": se, "beta_ci": [lo, hi], "curve": curve,
            "beta_below_average": laws.ols(cx[below], np.log(cm[below])).slope,
            "beta_above_average": laws.ols(cx[above], np.log(cm[above])).slope,
            "at_average_size": small, "points": len(x), "stocks": len(np.unique(sym))}  # fmt: skip


# ------------------------------------------------------------------ H6.4


def intraday(t: pa.Table) -> dict[str, Any]:
    secs = np.array(t.column("b_seconds").to_pylist(), dtype=float)
    sp = np.array(t.column("b_spread_time").to_pylist(), dtype=float) / 1e9
    sh = np.array(t.column("b_shares").to_pylist(), dtype=float)
    pairs = np.array(t.column("b_pairs").to_pylist(), dtype=float)
    d2 = np.array(t.column("b_sum_d2").to_pylist(), dtype=float)
    day_spread = col(t, "spread").astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        spread = sp / secs / TICK / day_spread[:, None]
        volume = sh / sh.sum(axis=1, keepdims=True) * N_BUCKETS
        vol = np.sqrt(d2 / pairs) / (2 * TICK) / col(t, "sigma1").astype(float)[:, None]
    series = (("spread", spread), ("volume", volume), ("volatility", vol))
    return {name: [float(np.nanmedian(a[:, b])) for b in range(N_BUCKETS)] for name, a in series}


def run_all(repo: Path) -> dict[str, Any]:
    t = load(repo / "data" / "h6")
    days = sorted(set(col(t, "day")))
    return {"days": days, "stock_days": t.num_rows, "stocks": len(set(col(t, "symbol"))),
            "etp_share": float(col(t, "etp").astype(bool).mean()), "spread_law": spread_law(t),
            "tick": tick(t), "impact": impact(t), "intraday": intraday(t)}  # fmt: skip


# ------------------------------------------------------------------ report


def _figure_laws(res: dict[str, Any], t: plotting.Theme) -> plt.Figure:
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(14, 4.3))
    sl = res["spread_law"]
    x, y = np.array(sl["scatter"]["log_sigma1"]), np.array(sl["scatter"]["log_spread"])
    a1.scatter(np.exp(x), np.exp(y), s=2, alpha=0.25, color=t.series[0], linewidths=0)
    xs = np.linspace(x.min(), x.max(), 50)
    a1.plot(np.exp(xs), np.exp(sl["intercept"] + sl["slope"] * xs), color=t.series[1], lw=1.6,
            label=f"fit: slope {sl['slope']:.2f}")  # fmt: skip
    a1.set_xscale("log")
    a1.set_yscale("log")
    a1.set_xlabel(r"volatility per trade, $\sigma_1$ (ticks)")
    a1.set_ylabel("spread at market orders (ticks)")
    a1.legend(loc="upper left", frameon=False, fontsize=8, labelcolor=t.ink2)
    plotting.title(a1, "Spread against volatility", "one dot per stock-day (every fifth)", t)
    days = list(sl["days"])
    for k, d in enumerate(days):
        v = sl["days"][d]
        c = t.series[2] if v["stable"] else t.series[1]
        a2.errorbar([k], [v["slope"]], yerr=[[v["slope"] - v["ci"][0]], [v["ci"][1] - v["slope"]]],
                    fmt="o", color=c, ms=5, capsize=3)  # fmt: skip
    a2.axhspan(*sl["slope_ci"], color=t.grid, alpha=0.8, lw=0, label="pooled 95% interval")
    a2.axhline(1.0, color=t.baseline, lw=1, ls="--")
    a2.set_xticks(range(len(days)), [d[2:7] for d in days])
    a2.set_ylabel(r"slope of log spread on log $\sigma_1$")
    a2.legend(loc="lower left", frameon=False, fontsize=8, labelcolor=t.ink2)
    plotting.title(a2, "Day by day", "green: stable by the rule; orange: not", t)
    cv = res["impact"]["curve"]
    a3.plot(np.exp(cv["x"]), cv["mean"], "o-", color=t.series[0], ms=4, lw=1.4)
    a3.set_xscale("log")
    a3.set_yscale("log")
    a3.set_xlabel("order size / the stock-day's average order")
    a3.set_ylabel(r"mid move after the order ($\sigma_1$)")
    a3.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    a3.yaxis.set_minor_formatter(FormatStrFormatter("%.1f"))
    plotting.title(a3, "Impact of one market order", f"beta {res['impact']['beta']:.2f}", t)
    fig.tight_layout()
    return fig


def _figure_tick(res: dict[str, Any], t: plotting.Theme) -> plt.Figure:
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(14, 4.3))
    bp = res["tick"]["by_price"]
    mids = [np.sqrt(b["price_from"] * b["price_to"]) for b in bp]
    q = np.array([b["quartiles"] for b in bp])
    a1.fill_between(mids, q[:, 0], q[:, 2], color=t.series[0], alpha=0.2, lw=0)
    a1.plot(mids, q[:, 1], "o-", color=t.series[0], ms=4, lw=1.4)
    a1.set_xscale("log")
    a1.set_xlabel("price ($, time-weighted mid)")
    a1.set_ylabel("share of time at one tick")
    a1.set_ylim(0, 1.05)
    plotting.title(a1, "Where the tick binds", "median and quartiles", t)
    eta = res["tick"]["eta"]
    names = ["large tick", "between", "small tick"]
    for k, (key, label) in enumerate((("eta", "every print"), ("eta_lit", "displayed trades"),
                                      ("eta_order", "one move per order"))):  # fmt: skip
        med = [eta[n][key][1] for n in names]
        a2.bar(np.arange(3) + (k - 1) * 0.26, med, width=0.25, color=t.series[k], label=label)
    a2.axhline(0.5, color=t.baseline, lw=1, ls="--")
    a2.set_xticks(range(3), names)
    a2.set_ylabel("median eta")
    a2.set_ylim(0, 1.2)
    a2.legend(loc="upper left", frameon=False, fontsize=8, labelcolor=t.ink2)
    plotting.title(a2, "Dayri and Rosenbaum's eta", "dashed: 1/2", t)
    hours = 9.5 + 0.25 * (np.arange(N_BUCKETS) + 0.5)
    for k, name in enumerate(("spread", "volume", "volatility")):
        a3.plot(hours, res["intraday"][name], "-", color=t.series[k], lw=1.5, label=name)
    a3.axhline(1.0, color=t.baseline, lw=1)
    a3.set_xlabel("time of day (hours, US Eastern)")
    a3.set_ylabel("against the stock-day's own level")
    a3.legend(loc="upper center", frameon=False, fontsize=8, labelcolor=t.ink2)
    plotting.title(a3, "Through the day", "median across stock-days", t)
    fig.tight_layout()
    return fig


def _day_table(res: dict[str, Any]) -> str:
    rows = [[d, f"{v['n']:,}", f"{v['slope']:.3f}", f"{v['ci'][0]:.3f} to {v['ci'][1]:.3f}",
             f"{v['r2']:.2f}", "yes" if v["stable"] else "no"]
            for d, v in res["spread_law"]["days"].items()]  # fmt: skip
    return md_table(["day", "stocks", "slope", "95% interval", "$R^2$", "stable"], rows)


def _class_table(res: dict[str, Any]) -> str:
    sl = res["spread_law"]
    rows = [["all", f"{sl['n']:,}", f"{sl['slope']:.3f}",
             f"{sl['slope_ci'][0]:.3f} to {sl['slope_ci'][1]:.3f}", f"{sl['r2']:.2f}",
             f"{sl['median_ratio']:.2f}"]]  # fmt: skip
    for name, v in sl["classes"].items():
        rows.append([name, f"{v['n']:,}", f"{v['slope']:.3f}",
                     f"{v['ci'][0]:.3f} to {v['ci'][1]:.3f}", f"{v['r2']:.2f}",
                     f"{v['median_ratio']:.2f}"])  # fmt: skip
    head = ["stock-days", "n", "slope", "95% interval", "$R^2$", "median spread / $\\sigma_1$"]
    return md_table(head, rows)


def _share(v: float) -> str:
    return f"{v:.2f}" if v >= 0.005 else "almost none (below 0.005)"


def _summary(res: dict[str, Any]) -> list[str]:
    sl, tk, im, iday = res["spread_law"], res["tick"], res["impact"], res["intraday"]
    lo, hi = sl["slope_ci"]
    unstable = [d for d, v in sl["days"].items() if not v["stable"]]
    one_in = lo <= 1.0 <= hi
    out = [
        f"- Spread and volatility per trade: across {sl['n']:,} stock-days ({sl['stocks']:,} "
        f"stocks), the log spread rises with log $\\sigma_1$ with slope {sl['slope']:.3f} (95% "
        f"{lo:.3f} to {hi:.3f}, resampling stocks; Theil-Sen {sl['theil_sen']:.3f}) and $R^2$ "
        f"{sl['r2']:.2f}; the spread is {sl['median_ratio']:.2f} times $\\sigma_1$ at the median. "
        + (
            "Proportionality (slope 1) is inside the interval."
            if one_in
            else "Strict proportionality (slope 1) is outside the interval: the "
            "spread grows slightly less than in proportion."
        )  # fmt: skip
    ]
    out.append(
        f"- Day by day, {len(sl['days']) - len(unstable)} of {len(sl['days'])} days pass the "
        "stability rule (agreed before the intervals were computed, though after a first look "
        "at the per-day slopes)"
        + (
            f"; {', '.join(unstable)} do not, so the slope moves more between days than its "
            "errors allow."
            if unstable
            else "."
        )  # fmt: skip
    )
    c = sl["classes"]
    out.append(
        f"- The law is a small-tick law: for stock-days at one tick less than "
        f"{SMALL_TICK:.0%} of the time the slope is {c['small tick']['slope']:.2f} ($R^2$ "
        f"{c['small tick']['r2']:.2f}); for those at one tick {LARGE_TICK:.0%} of the time or "
        f"more it is {c['large tick']['slope']:.2f} ($R^2$ {c['large tick']['r2']:.2f}), because "
        "their spread cannot go below the tick while $\\sigma_1$ still varies. Without ETPs: "
        f"{c['without ETPs']['slope']:.3f}."
    )
    e = tk["eta"]
    out.append(
        f"- The tick binds for cheap stocks: {tk['large_share']:.0%} of stock-days sit at one "
        f"tick {LARGE_TICK:.0%} of the time or more, and the median share falls from "
        f"{tk['by_price'][0]['quartiles'][1]:.2f} under \\$2 to "
        + _share(tk["by_price"][-1]["quartiles"][1])
        + f" above \\${tk['by_price'][-1]['price_from']:.0f}."
    )
    out.append(
        f"- Eta falls as the tick binds more (rank correlation with time at one tick "
        f"{tk['spearman_one_tick_eta_lit']:.2f}, displayed trades): median "
        f"{e['large tick']['eta_lit'][1]:.2f} for large-tick against "
        f"{e['small tick']['eta_lit'][1]:.2f} for small-tick stock-days. But it stays above "
        "Dayri and Rosenbaum's 1/2 even for large-tick stocks. Dropping hidden prints "
        f"(every print {e['large tick']['eta'][1]:.2f}) and counting one move per market order "
        f"({e['large tick']['eta_order'][1]:.2f}) explain little of the gap; it is not "
        "explained here."
    )
    out.append(
        f"- Impact of one market order grows as its size to the power {im['beta']:.2f} (95% "
        f"{im['beta_ci'][0]:.2f} to {im['beta_ci'][1]:.2f}), measured in $\\sigma_1$ against size "
        f"over the stock-day's average order: strongly concave. One exponent is a summary: it is "
        f"{im['beta_below_average']:.2f} for orders smaller than average and "
        f"{im['beta_above_average']:.2f} for larger ones. An order of average size moves the "
        f"mid by about {im['at_average_size']:.2f} $\\sigma_1$."
    )
    out.append(
        f"- Through the day, against each stock-day's own level: the spread is "
        f"{iday['spread'][0]:.1f} times wider in the first 15 minutes and "
        f"{iday['spread'][-1]:.2f} times in the last; volatility {iday['volatility'][0]:.1f} "
        f"times at the open; volume {iday['volume'][-1]:.1f} times an even share in the last "
        "15 minutes."
    )
    return out


def readme_block(res: dict[str, Any]) -> str:
    f1 = plotting.picture_md("reports/figures/laws.png", "Whole-market laws")
    f2 = plotting.picture_md("reports/figures/laws-tick.png", "Tick size and the day")
    return f"""
Generated by `uv run python -m quant_micro.studies.laws_study` from the {len(res["days"])} free
Nasdaq ITCH days ({res["days"][0]} to {res["days"][-1]}): every stock priced at \\$1 or more
with at least {500} market orders that day, {res["stock_days"]:,} stock-days of
{res["stocks"]:,} stocks ({res["etp_share"]:.0%} ETPs). Intervals resample whole stocks
({BOOT:,} draws, fixed seed).

{f1}

{_class_table(res)}

{_day_table(res)}

{f2}

{chr(10).join(_summary(res))}
- Seven days, one exchange; the tables come from Nasdaq's data and stay local, so only these
  cross-stock statistics are published.
"""


def run(repo: Path) -> dict[str, Any]:
    res = run_all(repo)
    (repo / "reports").mkdir(exist_ok=True)
    keep = {k: v for k, v in res.items() if k != "spread_law"}
    keep["spread_law"] = {k: v for k, v in res["spread_law"].items() if k != "scatter"}
    (repo / "reports/laws.json").write_text(json.dumps(keep, indent=1) + "\n")
    plotting.save_light_dark(lambda t: _figure_laws(res, t), repo / "reports/figures/laws.png")
    plotting.save_light_dark(lambda t: _figure_tick(res, t),
                             repo / "reports/figures/laws-tick.png")  # fmt: skip
    inject_file(repo / "README.md", "LAWS", readme_block(res))
    return res


if __name__ == "__main__":
    run(Path.cwd())
