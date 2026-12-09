"""A passive market maker replayed with queue position (H4.1):

    uv run python -m quant_micro.studies.passive_study [--source kraken]   (after make predict)

One order of negligible size rests at the best bid and one at the best ask, rejoining the back
of the queue after a latency when a better price appears, at most ``MAX_INVENTORY`` units
long or short (``passive.simulate``). Queue models: exact (ITCH only), conservative and
probabilistic. Optionally the H3 least-squares 1 s prediction (out of sample) skips the side it
expects to be picked off. Everything runs over the H3 test blocks, so the signal is never
in sample, and every variant covers the same period.

Per fill, in bps of the price: half the spread our order quoted just before it filled, and the
markout, the mid 1, 10 and 60 s later against the fill price. A maker breaks even at a fee per
fill equal to the 60 s markout; a negative markout needs a rebate that large.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq

from quant_micro import passive as PV
from quant_micro import plotting
from quant_micro.reporting import inject_file, md_table
from quant_micro.studies import prediction_study as PS
from quant_micro.studies.sources import ITCH, Source, coverage, kraken_intro, parse_source
from quant_micro.studies.sources import window_text as _window
from quant_micro.tape import load_orders

S = 1_000_000_000
MS = 1_000_000
HORIZONS_NS = (S, 10 * S, 60 * S)
LATENCIES_MS = (0, 50, 250)
THRESHOLDS = (None, 0.0, 0.1, 0.25, 0.5)  # None: no signal
MAX_INVENTORY = 10
HALF = "half the quoted spread at the fill (bps)"
NASDAQ_TOP_CREDIT = 0.00305  # $ per share for adding liquidity, top tier (SEC 34-87708)
KRAKEN_MAKER_BPS = {"entry tier": 40.0, "$100K+ a month": 12.0, "top tier": 0.0}


def _key(th: float | None) -> str:
    return "none" if th is None else f"{th:g}"


def _models(source: Source) -> tuple[str, ...]:
    return ("exact", "conservative", "probabilistic") if source.key == "itch" else (
        "conservative", "probabilistic")  # fmt: skip


def _run(tape: Any, model: str, rules: PV.Rules, orders: Any, start: int) -> dict[str, Any]:
    f = PV.simulate(tape, model, rules, orders, start_ns=start)
    mk = PV.markouts(tape, f, HORIZONS_NS)
    a = f.arrays()
    out: dict[str, Any] = {"joins": f.joins, "fills": len(f.ts),
                           "price": float(np.mean(a["price"])) * tape.price_scale
                           if len(f.ts) else float("nan")}  # fmt: skip
    for k, v in mk.items():
        ok = v[np.isfinite(v)]
        out[k] = float(np.mean(ok)) if ok.size else float("nan")
        out[f"{k}_se"] = float(np.std(ok, ddof=1) / np.sqrt(ok.size)) if ok.size > 1 else np.nan
    return out


def run_all(repo: Path, source: Source = ITCH) -> dict[str, Any]:
    out: dict[str, Any] = {"day": source.window, "source": source.key, "symbols": {}}
    for sym in source.symbols:
        t = source.load(repo, sym)
        orders = load_orders(source.tape_dir(repo), sym) if source.key == "itch" else None
        c = pq.read_table(PS.cache_path(repo, source, sym)).to_pydict()
        ts, pred = np.asarray(c["ts"]), np.asarray(c["ols_1s"], float)
        start = int(ts[np.isfinite(pred)][0])
        res: dict[str, Any] = {"coverage": coverage(t), "start_ns": start}
        for model in _models(source):
            for lat in LATENCIES_MS:
                for th in THRESHOLDS:
                    rules = PV.Rules(lat * MS, MAX_INVENTORY,
                                     None if th is None else ts, None if th is None else pred,
                                     0.0 if th is None else th)  # fmt: skip
                    res[f"{model}|{lat}|{_key(th)}"] = _run(t, model, rules, orders, start)
        out["symbols"][sym] = res
    return out


def _main(source_key: str) -> str:
    return "exact" if source_key == "itch" else "conservative"


def _cell(res: dict[str, Any], sym: str, model: str, lat: int, th: float | None) -> dict[str, Any]:
    c: dict[str, Any] = res["symbols"][sym][f"{model}|{lat}|{_key(th)}"]
    return c


def _model_table(res: dict[str, Any]) -> str:
    rows = []
    for sym in res["symbols"]:
        for m in _models_of(res):
            c = _cell(res, sym, m, 0, None)
            rows.append([sym, m, f"{c['fills']:,}", f"{c['edge']:+.3f}",
                         *(f"{c[f'{h // S}s']:+.3f} +- {c[f'{h // S}s_se']:.3f}"
                           for h in HORIZONS_NS)])  # fmt: skip
    first = "stock" if res["source"] == "itch" else "pair"
    return md_table([first, "queue model", "fills", HALF,
                     *(f"markout at {h // S} s (bps)" for h in HORIZONS_NS)], rows)  # fmt: skip


def _models_of(res: dict[str, Any]) -> tuple[str, ...]:
    return ("exact", "conservative", "probabilistic") if res["source"] == "itch" else (
        "conservative", "probabilistic")  # fmt: skip


def _signal_table(res: dict[str, Any]) -> str:
    m = _main(res["source"])
    rows = []
    for sym in res["symbols"]:
        for th in THRESHOLDS:
            c = _cell(res, sym, m, 0, th)
            rows.append([sym, "no signal" if th is None else f"skip above {th:g} bps",
                         f"{c['fills']:,}", f"{c['edge']:+.3f}", f"{c['1s']:+.3f}",
                         f"{c['60s']:+.3f} +- {c['60s_se']:.3f}"])  # fmt: skip
    first = "stock" if res["source"] == "itch" else "pair"
    return md_table([first, f"quoting ({m} queue)", "fills", HALF,
                     "markout at 1 s (bps)", "markout at 60 s (bps)"], rows)  # fmt: skip


def _bracket_text(res: dict[str, Any]) -> str:
    """Whether the exact fills lie between the two models, and how far each model's markout
    is from the exact one (ITCH only)."""
    parts, inside = [], True
    for sym in res["symbols"]:
        e, c, p = (_cell(res, sym, m, 0, None) for m in ("exact", "conservative", "probabilistic"))
        inside &= c["fills"] <= e["fills"] <= p["fills"]
        parts.append(f"{sym}: {c['fills'] / e['fills']:.2f} and {p['fills'] / e['fills']:.2f} "
                     f"times the exact fills, 1 s markout off by {c['1s'] - e['1s']:+.3f} and "
                     f"{p['1s'] - e['1s']:+.3f} bps")  # fmt: skip
    head = ("The exact fills lie between the two models for both stocks, so the bracket holds "
            "where the truth is known" if inside else
            "The exact fills do not always lie between the two models")  # fmt: skip
    return (
        f"- {head} ({'; '.join(parts)}). The models get adverse selection wrong as well "
        "as the number of fills."
    )


def _signal_text(res: dict[str, Any]) -> str:
    m = _main(res["source"])
    parts = []
    for sym in res["symbols"]:
        base = _cell(res, sym, m, 0, None)
        best = max((th for th in THRESHOLDS if th is not None),
                   key=lambda th: _cell(res, sym, m, 0, th)["1s"])  # fmt: skip
        b = _cell(res, sym, m, 0, best)
        parts.append(
            f"{sym.split('/')[0]} {base['1s']:+.3f} to {b['1s']:+.3f} bps at 1 s "
            f"(skip above {best:g} bps, {b['fills'] / base['fills']:.0%} of the fills)"
        )
    pos = [(sym.split("/")[0], th, _cell(res, sym, m, 0, th)) for sym in res["symbols"]
           for th in THRESHOLDS if _cell(res, sym, m, 0, th)["60s"] > 0]  # fmt: skip
    tried = len(res["symbols"]) * (len(THRESHOLDS) - 1)
    if pos:
        listed = "; ".join(f"{n} {'no signal' if th is None else f'skip above {th:g} bps'}: "
                           f"{c['60s']:+.3f} +- {c['60s_se']:.3f} ({c['fills']:,} fills)"
                           for n, th, c in pos)  # fmt: skip
        tail = (
            f" Positive at 60 s before fees only for {listed}. These are the best of "
            f"{tried} signal settings tried, so they overstate what a rule chosen in "
            "advance would earn."
        )
    else:
        tail = " Every 60 s markout stays negative: the strategy loses before fees."
    return (
        "- Skipping the side the H3 prediction expects to be picked off cuts adverse "
        f"selection most at the lowest thresholds: {'; '.join(parts)}.{tail}"
    )


def _latency_text(res: dict[str, Any]) -> str:
    """How much each latency step costs, without the signal."""
    m = _main(res["source"])
    parts = []
    for sym in res["symbols"]:
        v = [_cell(res, sym, m, lat, None)["1s"] for lat in LATENCIES_MS]
        parts.append(f"{sym.split('/')[0]} " + ", ".join(f"{x:+.3f}" for x in v))
    lats = ", ".join(f"{lat}" for lat in LATENCIES_MS)
    return f"- Latency makes it worse: the 1 s markout at {lats} ms is {'; '.join(parts)} bps."


def _fee_text(res: dict[str, Any]) -> str:
    m = _main(res["source"])
    if res["source"] == "itch":
        out = []
        for sym in res["symbols"]:
            c = _cell(res, sym, m, 0, None)
            credit = 1e4 * NASDAQ_TOP_CREDIT / c["price"]
            net = c["60s"] + credit
            out.append(f"{sym} {c['60s']:+.3f} + {credit:.3f} = {net:+.3f}")
        nets = [_cell(res, sym, m, 0, None)["60s"] + 1e4 * NASDAQ_TOP_CREDIT
                / _cell(res, sym, m, 0, None)["price"] for sym in res["symbols"]]  # fmt: skip
        verdict = ("even at the top tier the credit leaves a loss" if max(nets) < 0 else
                   "at the top tier the credit turns the loss into a gain" if min(nets) > 0
                   else "at the top tier the credit roughly cancels the loss")  # fmt: skip
        return (
            "- Nasdaq paid makers a credit, up to $0.00305 a share at its top tier in 2019 "
            "(lower tiers paid less). Added to the 60 s markout without the signal it gives "
            f"{'; '.join(out)} bps a fill: {verdict}."
        )
    best = max(((sym, th) for sym in res["symbols"] for th in THRESHOLDS),
               key=lambda x: _cell(res, x[0], m, 0, x[1])["60s"])  # fmt: skip
    c = _cell(res, best[0], m, 0, best[1])
    tiers = ", ".join(f"{v:g} bps ({k})" for k, v in KRAKEN_MAKER_BPS.items())
    noisy = abs(c["60s"]) < 2 * c["60s_se"]
    verdict = (
        f"within two standard errors of zero ({c['60s']:+.3f} +- {c['60s_se']:.3f} bps), "
        "so at best it breaks even at the top tier's zero fee"
        if noisy and c["60s"] > 0
        else f"{c['60s']:+.3f} bps, so it loses at every tier"
        if c["60s"] <= 0
        else f"{c['60s']:+.3f} +- {c['60s_se']:.3f} bps, below the lowest non-zero fee"
    )
    return (
        f"- Kraken Pro's spot maker fee is {tiers} a fill. The best 60 s markout, "
        f"{best[0].split('/')[0]} with "
        f"{'no signal' if best[1] is None else f'skip above {best[1]:g} bps'}, is {verdict}."
    )


def _figure(res: dict[str, Any], t: plotting.Theme) -> plt.Figure:
    m = _main(res["source"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))
    x = np.arange(len(THRESHOLDS))
    for i, sym in enumerate(res["symbols"]):
        name = sym.split("/")[0]
        for h, ls in zip(("1s", "60s"), ("-", "--"), strict=True):
            ax1.plot(x, [_cell(res, sym, m, 0, th)[h] for th in THRESHOLDS], ls, marker="o",
                     ms=3.5, color=t.series[i], lw=1.4, label=f"{name}, {h[:-1]} s")  # fmt: skip
            ax2.plot(LATENCIES_MS, [_cell(res, sym, m, lat, None)[h] for lat in LATENCIES_MS],
                     ls, marker="o", ms=3.5, color=t.series[i], lw=1.4,
                     label=f"{name}, {h[:-1]} s")  # fmt: skip
    ax1.set_xticks(x, ["none" if th is None else f"{th:g}" for th in THRESHOLDS])
    ax1.set_xlabel("skip a side when the prediction is above (bps)")
    for ax in (ax1, ax2):
        ax.axhline(0, color=t.baseline, lw=0.8)
        ax.set_ylabel("markout per fill (bps)")
        ys = [y for line in ax.get_lines() if len(line.get_ydata()) > 2 for y in line.get_ydata()]
        lo, hi = min(ys), max(max(ys), 0.0)
        ax.set_ylim(lo - 0.15 * (hi - lo), hi + 0.6 * (hi - lo))  # room for the legend
        ax.legend(loc="upper right", ncol=2, frameon=False, fontsize=7.5, labelcolor=t.ink2)
    ax2.set_xlabel("latency (ms)")
    plotting.title(ax1, "The H3 signal as a filter", f"{m} queue; solid 1 s, dashed 60 s", t)
    plotting.title(ax2, "Latency, no signal", f"{m} queue; below 0 loses before fees", t)
    fig.tight_layout()
    return fig


def _intro() -> str:
    return (
        f"One order of negligible size rests at the best bid and one at the best ask, "
        f"rejoining the back of the queue when a better price appears (an order left alone at "
        f"its price stays, and fills at the next order to reach it), at most "
        f"{MAX_INVENTORY} units long or short. Everything runs over the H3 test blocks, so the "
        "signal is out of sample. Per fill: half the spread our order quoted just "
        "before it, and the markout, the mid 1, 10 and 60 s later against the fill price, in "
        "bps; the difference is adverse selection. Our own orders are too small to move the "
        "book, which is replayed as recorded."
    )


def readme_block(res: dict[str, Any]) -> str:
    fig = plotting.picture_md("reports/figures/passive.png", "Passive market making")
    return f"""
Generated by `uv run python -m quant_micro.studies.passive_study` from the Nasdaq ITCH day of
{res["day"]}. {_intro()} ITCH names every order, so the exact queue position of a hypothetical
order is known; the two queue models, which see only the total at each price, are run on the
same day to measure their error.

{fig}

{_model_table(res)}

{_bracket_text(res)}

{_signal_table(res)}

{_signal_text(res)}
{_latency_text(res)}
{_fee_text(res)}
- One day, two stocks, latency 0 in the tables (the chart shows 50 and 250 ms): the bracket
  check is the firm result; the profit figures are small next to their errors.
"""


def readme_block_kraken(res: dict[str, Any], itch: dict[str, Any] | None) -> str:
    cov = {s: res["symbols"][s]["coverage"] for s in res["symbols"]}
    fig = plotting.picture_md("reports/figures/passive-kraken.png", "Passive, Kraken")
    note = (
        f"{_intro()} Kraken publishes totals per price only, so the queue is modelled; on "
        "the ITCH day the exact queue fell between the two models."
    )
    return f"""
{kraken_intro("passive_study", cov, note)}

{fig}

{_model_table(res)}

{_signal_table(res)}

{_signal_text(res)}
{_latency_text(res)}
{_fee_text(res)}
{_vs_itch(res, itch)}
- {_window(cov)} of one venue: these markouts are this week's, and the queue is modelled.
"""


def _vs_itch(res: dict[str, Any], itch: dict[str, Any] | None) -> str:
    """Adverse selection on crypto against the ITCH day, from both results."""
    if itch is None:
        return ""
    k = [-_cell(res, s, "conservative", 0, None)["1s"] for s in res["symbols"]]
    i = [-_cell(itch, s, "exact", 0, None)["1s"] for s in itch["symbols"]]
    e = [_cell(res, s, "conservative", 0, None)["edge"] for s in res["symbols"]]
    ie = [_cell(itch, s, "exact", 0, None)["edge"] for s in itch["symbols"]]
    return (
        f"- Without the signal the 1 s markout is -{max(k):.2f} to -{min(k):.2f} bps a fill "
        f"here against -{max(i):.2f} to -{min(i):.2f} on the ITCH day, "
        f"{min(k) / max(i):.1f} to {max(k) / min(i):.1f} times as bad, while half the quoted "
        f"spread at a fill is {min(e):.2f} to {max(e):.2f} bps here against "
        f"{min(ie):.2f} to {max(ie):.2f}: the move against the maker after a fill grows more "
        "than the spread it earns."
    )


def run(repo: Path, source: Source = ITCH) -> dict[str, Any]:
    res = run_all(repo, source)
    tag = "" if source.key == "itch" else f"-{source.key}"
    plotting.save_light_dark(lambda t: _figure(res, t),
                             repo / "reports" / "figures" / f"passive{tag}.png")  # fmt: skip
    (repo / "reports" / f"passive{tag}.json").write_text(json.dumps(res, indent=2) + "\n")
    if source.key == "itch":
        inject_file(repo / "README.md", "PASSIVE", readme_block(res))
    else:
        prior_path = repo / "reports" / "passive.json"
        prior = json.loads(prior_path.read_text()) if prior_path.exists() else None
        inject_file(repo / "README.md", "PASSIVE_KRAKEN", readme_block_kraken(res, prior))
    return res


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[3], parse_source(None, __doc__))
