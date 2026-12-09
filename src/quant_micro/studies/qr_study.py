"""A queue-reactive simulator calibrated on the tapes, and checked against them (H4.2):

    uv run python -m quant_micro.studies.qr_study [--source kraken]   (or make qr)

``qr.events`` and ``qr.fit`` estimate the model from the one-tick stretches of each tape;
``qr.simulate`` runs it for as long as the data spent at one tick (seeded). Checked against the
data: mid moves per hour, the share of mid moves that reverse the one before, the
autocorrelation of market-order signs, the distribution of queue sizes, and the probability
that an order joining the back of the best queue fills before the best price moves, by queue
size ahead, against the replay of ``passive.simulate`` (exact queue on ITCH; the two modelled
queues on Kraken), using joins made at a one-tick spread.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from quant_micro import passive as PV
from quant_micro import plotting, qr
from quant_micro.reporting import inject_file, md_table
from quant_micro.studies.sources import ITCH, Source, coverage, kraken_intro, parse_source
from quant_micro.studies.sources import window_text as _window
from quant_micro.tape import TapeData, load_orders

K_MAX = 30
SEED = 7
AHEAD = (1, 2, 3, 5, 10)  # units ahead for the fill check
BUCKETS = {1: (1, 1), 2: (2, 2), 3: (3, 3), 5: (4, 6), 10: (7, 14)}  # replay joins per point
TRIALS = 2_000
ACF_LAGS = 20


def _acf(signs: np.ndarray, lags: int) -> list[float]:
    s = signs.astype(float) - signs.mean()
    v = float(np.mean(s**2))
    return [float(np.mean(s[:-k] * s[k:]) / v) for k in range(1, lags + 1)]


def _replay_fills(tape: TapeData, model: qr.Model, queue: str,
                  orders: Any) -> dict[str, Any]:  # fmt: skip
    """Fill share of replayed joins at a one-tick spread, by units ahead."""
    f = PV.simulate(tape, queue, PV.Rules(max_inventory=10**9), orders)
    lvl, ok = np.array(f.join_level), np.array(f.join_spread) == tape.tick
    filled = np.array(f.join_filled)
    n = np.ceil(lvl / model.aes).astype(int)
    out: dict[str, Any] = {}
    for k, (lo, hi) in BUCKETS.items():
        sel = ok & (n >= lo) & (n <= hi)
        out[str(k)] = {"n": int(sel.sum()),
                       "p": float(filled[sel].mean()) if sel.any() else float("nan")}  # fmt: skip
    return out


def run_all(repo: Path, source: Source = ITCH) -> dict[str, Any]:
    out: dict[str, Any] = {"day": source.window, "source": source.key, "symbols": {}}
    for sym in source.symbols:
        t = source.load(repo, sym)
        ev = qr.events(t)
        m = qr.fit(ev, K_MAX)
        sim = qr.simulate(m, ev.one_tick_seconds, SEED)
        hours = ev.one_tick_seconds / 3600
        orders = load_orders(source.tape_dir(repo), sym) if source.key == "itch" else None
        queues = ("exact",) if source.key == "itch" else ("conservative", "probabilistic")
        out["symbols"][sym] = {
            "coverage": coverage(t), "one_tick_share": ev.one_tick_seconds / ev.seconds,
            "aes": m.aes, "theta": m.theta, "rates": m.rates.tolist(),
            "data": {"moves_per_hour": (len(ev.reversals) + 1) / hours,
                     "reversals": float(np.mean(ev.reversals)),
                     "acf": _acf(np.array(ev.signs), ACF_LAGS),
                     "stationary": m.stationary.tolist()},
            "sim": {"moves_per_hour": sim.mid_moves / (sim.seconds / 3600),
                    "reversals": sim.reversals, "acf": _acf(sim.signs, ACF_LAGS),
                    "stationary": sim.stationary.tolist(),
                    "fill": {str(a): qr.fill_probability(m, a, TRIALS, SEED) for a in AHEAD}},
            "replay": {q: _replay_fills(t, m, q, orders) for q in queues},
        }  # fmt: skip
    return out


def _table(res: dict[str, Any]) -> str:
    rows = []
    for sym, r in res["symbols"].items():
        d, s = r["data"], r["sim"]
        rows.append([sym, f"{100 * r['one_tick_share']:.0f}%", f"{r['theta']:.2f}",
                     f"{d['moves_per_hour']:,.0f} / {s['moves_per_hour']:,.0f}",
                     f"{d['reversals']:.2f} / {s['reversals']:.2f}",
                     f"{d['acf'][0]:.2f} / {s['acf'][0]:.2f}",
                     f"{d['acf'][9]:.2f} / {s['acf'][9]:.2f}"])  # fmt: skip
    first = "stock" if res["source"] == "itch" else "pair"
    return md_table([first, "time at one tick", "theta", "mid moves per hour (data / model)",
                     "moves that reverse", "sign autocorrelation, lag 1", "lag 10"],
                    rows)  # fmt: skip


def _fill_table(res: dict[str, Any]) -> str:
    rows = []
    for sym, r in res["symbols"].items():
        for q, rep in r["replay"].items():
            rows.append(
                [
                    sym,
                    f"replay, {q} queue",
                    *(f"{rep[str(a)]['p']:.2f} ({rep[str(a)]['n']:,})" for a in AHEAD),
                ]
            )
        rows.append([sym, "model", *(f"{r['sim']['fill'][str(a)]:.2f}" for a in AHEAD)])
    first = "stock" if res["source"] == "itch" else "pair"
    heads = [f"{a} unit{'s' if a > 1 else ''} ahead" for a in AHEAD]
    return md_table([first, "fill probability (joins)", *heads], rows)


def _summary(res: dict[str, Any]) -> list[str]:
    """Commentary computed from the comparisons."""
    out = []
    ratio = {s.split("/")[0]: r["sim"]["moves_per_hour"] / r["data"]["moves_per_hour"]
             for s, r in res["symbols"].items()}  # fmt: skip
    share = {s.split("/")[0]: r["one_tick_share"] for s, r in res["symbols"].items()}
    best = max(ratio, key=lambda s: -abs(np.log(ratio[s])))
    most = max(share, key=lambda s: share[s])
    why = (
        "the model describes a large-tick book, where the mid moves only when a queue "
        "empties, and moves that pass through a wider spread are not in it"
        if best == most
        else f"yet {most} spent more of the time at one tick "
        f"({100 * share[most]:.0f}%), so time at one tick alone does not explain the fit"
    )
    out.append("- The model produces " + ", ".join(f"{v:.2f} times ({s})" for s, v in ratio.items())
               + f" the mid moves seen in the data. It is closest for {best} "
               f"({100 * share[best]:.0f}% of the time at one tick): {why}.")  # fmt: skip
    tv = ", ".join(f"{0.5 * np.abs(np.array(r['data']['stationary'])
                                   - np.array(r['sim']['stationary'])).sum():.2f} "
                   f"({s.split('/')[0]})" for s, r in res["symbols"].items())  # fmt: skip
    out.append(
        f"- Queue sizes: the share of time the model puts at the wrong size (half the "
        f"summed difference of the two distributions; 0 identical, 1 no overlap) is {tv}."
    )
    a1 = [r["data"]["acf"][0] for r in res["symbols"].values()]
    s1 = [r["sim"]["acf"][0] for r in res["symbols"].values()]
    out.append(
        f"- Market-order signs: the data's lag-1 autocorrelation is {min(a1):.2f} to "
        f"{max(a1):.2f}, the model's {min(s1):.2f} to {max(s1):.2f}. Rates that depend "
        "only on queue sizes cannot produce the long memory of order flow (H2's gamma); "
        "this is the model's known gap."
    )
    gaps = []
    for s, r in res["symbols"].items():
        q = next(iter(r["replay"]))
        d = [r["replay"][q][str(a)]["p"] - r["sim"]["fill"][str(a)] for a in AHEAD
             if r["replay"][q][str(a)]["n"] >= 100]  # fmt: skip
        if d:
            gaps.append(f"{s.split('/')[0]} {min(d):+.2f} to {max(d):+.2f}")
    out.append(
        "- Fill probability before the best price moves, replay minus model, where at "
        f"least 100 joins: {'; '.join(gaps)}."
    )
    return out


def _figure(res: dict[str, Any], t: plotting.Theme) -> plt.Figure:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.5, 4.2))
    n = np.arange(1, 21)
    for i, (sym, r) in enumerate(res["symbols"].items()):
        name, c = sym.split("/")[0], t.series[i]
        ax1.plot(n, np.array(r["data"]["stationary"])[1:21], "-", color=c, lw=1.4,
                 label=f"{name}, data")  # fmt: skip
        ax1.plot(n, np.array(r["sim"]["stationary"])[1:21], "--", color=c, lw=1.4,
                 label=f"{name}, model")  # fmt: skip
        q = next(iter(r["replay"]))
        ax2.plot(AHEAD, [r["replay"][q][str(a)]["p"] for a in AHEAD], "o", color=c, ms=5,
                 label=f"{name}, replay ({q})")  # fmt: skip
        ax2.plot(AHEAD, [r["sim"]["fill"][str(a)] for a in AHEAD], "--", color=c, lw=1.3,
                 label=f"{name}, model")  # fmt: skip
        lags = np.arange(1, ACF_LAGS + 1)
        ax3.plot(lags, r["data"]["acf"], "-", marker="o", ms=3, color=c, lw=1.3,
                 label=f"{name}, data")  # fmt: skip
        ax3.plot(lags, r["sim"]["acf"], "--", color=c, lw=1.3, label=f"{name}, model")
    ax1.set_xlabel("queue size (units of the average event)")
    ax1.set_ylabel("share of time")
    plotting.title(ax1, "Queue sizes", "best bid and ask, one-tick stretches", t)
    ax2.set_xlabel("units ahead when the order joins")
    ax2.set_ylabel("fills before the best price moves")
    ax2.set_ylim(0, 1.15)
    plotting.title(ax2, "Will a resting order fill?", "dots: replay; dashed: model", t)
    ax3.set_xlabel("lag (market events)")
    ax3.set_ylabel("autocorrelation of signs")
    ax3.axhline(0, color=t.baseline, lw=0.8)
    top = max(max(r["data"]["acf"]) for r in res["symbols"].values())
    ax3.set_ylim(-0.1, top * 1.45)
    plotting.title(ax3, "Order-flow memory", "the model has none", t)
    for ax in (ax1, ax2, ax3):
        ax.legend(loc="upper right", frameon=False, fontsize=7, labelcolor=t.ink2)
    fig.tight_layout()
    return fig


def _intro() -> str:
    return (
        "The queue-reactive model of Huang, Lehalle and Rosenbaum (2015): best-queue sizes "
        "in units of the average event size; limit orders, cancels and market orders arrive "
        "at rates that depend on their queue's size; when a queue empties, the mid moves a "
        "tick with probability $\\theta$, otherwise the level refills. Estimated from the "
        "one-tick stretches of the tape and run for as long as the data spent at one tick."
    )


def readme_block(res: dict[str, Any]) -> str:
    fig = plotting.picture_md("reports/figures/qr.png", "Queue-reactive simulator")
    return f"""
Generated by `uv run python -m quant_micro.studies.qr_study` from the Nasdaq ITCH day of
{res["day"]}. {_intro()} The fill check uses the exact queue of the replay above.

{fig}

{_table(res)}

{_fill_table(res)}

{chr(10).join(_summary(res))}
- One day, one seed, and the simplest version of the model (rates depend on one queue only).
"""


def readme_block_kraken(res: dict[str, Any], itch: dict[str, Any] | None) -> str:
    cov = {s: res["symbols"][s]["coverage"] for s in res["symbols"]}
    fig = plotting.picture_md("reports/figures/qr-kraken.png", "Queue-reactive, Kraken")
    note = f"{_intro()} The fill check compares the model with both modelled replay queues."
    return f"""
{kraken_intro("qr_study", cov, note)}

{fig}

{_table(res)}

{_fill_table(res)}

{chr(10).join(_summary(res))}
- {_window(cov)} of one venue, one seed; {_wide(res)} of the time had a wider spread, which
  the model does not describe.
"""


def _wide(res: dict[str, Any]) -> str:
    v = [100 * (1 - r["one_tick_share"]) for r in res["symbols"].values()]
    return f"{min(v):.0f} to {max(v):.0f}%"


def run(repo: Path, source: Source = ITCH) -> dict[str, Any]:
    res = run_all(repo, source)
    tag = "" if source.key == "itch" else f"-{source.key}"
    plotting.save_light_dark(lambda t: _figure(res, t),
                             repo / "reports" / "figures" / f"qr{tag}.png")  # fmt: skip
    (repo / "reports" / f"qr{tag}.json").write_text(json.dumps(res, indent=2) + "\n")
    if source.key == "itch":
        inject_file(repo / "README.md", "QR", readme_block(res))
    else:
        prior_path = repo / "reports" / "qr.json"
        prior = json.loads(prior_path.read_text()) if prior_path.exists() else None
        inject_file(repo / "README.md", "QR_KRAKEN", readme_block_kraken(res, prior))
    return res


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[3], parse_source(None, __doc__))
