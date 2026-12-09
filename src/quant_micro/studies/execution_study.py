"""Executing a large order in the replay and the simulator (H4.3):

    uv run python -m quant_micro.studies.execution_study [--source kraken]   (or make execution)

Parent orders buy or sell over 10 minutes in 10 slices, starting every 15 minutes inside each
session (a minute after its start). Strategies: everything at once; market orders on the
Almgren-Chriss schedule with kappa T = 0 (TWAP), 2 and 5; and a passive child each slice that
crosses at the slice's end if unfilled (exact queue on ITCH, conservative on Kraken). Cost is
the shortfall against the starting mid in bps; each strategy is also compared with TWAP on the
same parents (paired), which removes most of the market's own noise.

The same strategies run in the queue-reactive simulator (``execution.simulate_parent``) at two
sizes, 1 and 5 units of the average event per slice, on 400 parents with the same random
stream for every strategy, so the paired comparison is again on matching market paths.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from quant_micro import execution as X
from quant_micro import plotting, qr
from quant_micro.passive import ASK, BID
from quant_micro.reporting import inject_file, md_table
from quant_micro.signs import quote_at
from quant_micro.studies.sources import ITCH, Source, coverage, kraken_intro, parse_source
from quant_micro.studies.sources import window_text as _window
from quant_micro.tape import TapeData, load_orders

S = 1_000_000_000
HORIZON_NS, N_SLICES, EVERY_NS, AFTER_START_NS = 600 * S, 10, 900 * S, 60 * S
TAKERS = {"at once": None, "TWAP": 0.0, "AC (kappa T = 2)": 2.0, "AC (kappa T = 5)": 5.0}
PASSIVE = "passive TWAP"
SIZES = (1, 5)  # units per slice in the simulator
SIM_PARENTS = 400
SEED = 7


def _parents(t: TapeData) -> tuple[np.ndarray, np.ndarray]:
    starts, sess = [], []
    for s, (a, b) in enumerate(t.span_array):
        g = np.arange(a + AFTER_START_NS, b - HORIZON_NS, EVERY_NS)
        starts += g.tolist()
        sess += [s] * g.size
    return np.array(starts, np.int64), np.array(sess, np.int64)


def _weights(kappa_t: float | None) -> np.ndarray:
    return np.r_[1.0, np.zeros(N_SLICES - 1)] if kappa_t is None else X.schedule(N_SLICES, kappa_t)


def replay(t: TapeData, queue: str, orders: Any) -> dict[str, Any]:
    """Per-parent costs of each strategy in the replay, buys then sells."""
    starts, sess = _parents(t)
    slice_ns = HORIZON_NS // N_SLICES
    costs: dict[str, list[float]] = {k: [] for k in (*TAKERS, PASSIVE)}
    share: list[float] = []
    i0 = quote_at(t, starts, sess)
    m0 = (t.quotes["bid"][i0] + t.quotes["ask"][i0]) / 2
    for side in (BID, ASK):
        for name, k in TAKERS.items():
            costs[name] += [X.taker_cost(t, st, slice_ns, _weights(k), side, se)
                            for st, se in zip(starts, sess, strict=True)]  # fmt: skip
        sl = (starts[:, None] + slice_ns * np.arange(N_SLICES)).ravel()
        px, pas = X.passive_slices(t, queue, side, sl, slice_ns, orders)
        costs[PASSIVE] += (side * (px.reshape(-1, N_SLICES).mean(axis=1) - m0) / m0 * 1e4).tolist()
        share += pas.reshape(-1, N_SLICES).mean(axis=1).tolist()
    return {"parents": int(starts.size), "costs": costs, "passive_share": share}


def simulator(model: qr.Model) -> dict[str, Any]:
    """Per-parent costs in the simulator (ticks), each size and strategy on the same seeds."""
    out: dict[str, Any] = {}
    for u in SIZES:
        res: dict[str, Any] = {}
        for name, k in (*TAKERS.items(), (PASSIVE, 0.0)):
            n = 1 if k is None else N_SLICES
            c, sh = X.simulate_parent(model, u * N_SLICES, n, HORIZON_NS / S, k or 0.0,
                                      name == PASSIVE, SIM_PARENTS, SEED)  # fmt: skip
            res[name] = {"costs": c.tolist(), "passive_share": float(sh.mean())}
        out[str(u)] = res
    return out


def run_all(repo: Path, source: Source = ITCH) -> dict[str, Any]:
    out: dict[str, Any] = {"day": source.window, "source": source.key, "symbols": {}}
    for sym in source.symbols:
        t = source.load(repo, sym)
        orders = load_orders(source.tape_dir(repo), sym) if source.key == "itch" else None
        queue = "exact" if source.key == "itch" else "conservative"
        model = qr.fit(qr.events(t))
        mid = float(np.median((t.quotes["bid"] + t.quotes["ask"]) / 2))
        out["symbols"][sym] = {"coverage": coverage(t), "queue": queue,
                               "tick_bps": 1e4 * t.tick / mid, "aes": model.aes,
                               "replay": replay(t, queue, orders),
                               "sim": simulator(model)}  # fmt: skip
    return out


def _stats(x: list[float], base: list[float] | None = None) -> dict[str, float]:
    """Mean, its error, the spread across parents, and the paired difference from ``base``."""
    a = np.array(x, float)
    ok = np.isfinite(a)
    out = {"mean": float(a[ok].mean()), "se": float(a[ok].std(ddof=1) / np.sqrt(ok.sum())),
           "sd": float(a[ok].std(ddof=1)), "n": int(ok.sum())}  # fmt: skip
    if base is not None:
        d = a - np.array(base, float)
        d = d[np.isfinite(d)]
        out["diff"], out["diff_se"] = float(d.mean()), float(d.std(ddof=1) / np.sqrt(d.size))
    return out


def summarise(res: dict[str, Any]) -> dict[str, Any]:
    """Statistics for every symbol, strategy and place (replay; simulator by size, in bps)."""
    out: dict[str, Any] = {}
    for sym, r in res["symbols"].items():
        rc = r["replay"]["costs"]
        rep = {k: _stats(v, rc["TWAP"]) for k, v in rc.items()}
        sim = {}
        for u, sr in r["sim"].items():
            base = [c * r["tick_bps"] for c in sr["TWAP"]["costs"]]
            sim[u] = {k: {**_stats([c * r["tick_bps"] for c in v["costs"]], base),
                          "passive_share": v["passive_share"]} for k, v in sr.items()}  # fmt: skip
        out[sym] = {"replay": rep, "sim": sim,
                    "passive_share": float(np.mean(r["replay"]["passive_share"]))}  # fmt: skip
    return out


def _row(name: str, s: dict[str, float]) -> list[str]:
    diff = "" if name == "TWAP" else f"{s['diff']:+.2f} +- {s['diff_se']:.2f}"
    return [name, f"{s['mean']:+.2f} +- {s['se']:.2f}", f"{s['sd']:.2f}", diff or "(baseline)"]


def _tables(res: dict[str, Any], sm: dict[str, Any]) -> str:
    rows = []
    for sym, s in sm.items():
        for name, st in s["replay"].items():
            rows.append([sym, "replay", *_row(name, st)])
        for u, sim in s["sim"].items():
            for name, st in sim.items():
                rows.append([sym, f"simulator, {u} unit{'s' if u != '1' else ''} a slice",
                             *_row(name, st)])  # fmt: skip
    first = "stock" if res["source"] == "itch" else "pair"
    return md_table([first, "where", "strategy", "cost (bps)", "spread across parents (bps)",
                     "against TWAP, same parents (bps)"], rows)  # fmt: skip


def _sig(d: dict[str, float]) -> bool:
    return abs(d["diff"]) > 2 * d["diff_se"]


def _passive_replay_text(sm: dict[str, Any]) -> str:
    """Whether passive children cost more or less than TWAP in the replay, where clear."""
    up = [s.split("/")[0] for s, v in sm.items()
          if _sig(v["replay"][PASSIVE]) and v["replay"][PASSIVE]["diff"] > 0]  # fmt: skip
    down = [s.split("/")[0] for s, v in sm.items()
            if _sig(v["replay"][PASSIVE]) and v["replay"][PASSIVE]["diff"] < 0]  # fmt: skip
    out = ""
    if up:
        out += (
            f"; for {', '.join(up)} a passive child, which rejoins every better bid and is "
            "filled when sellers arrive, costs more than crossing the spread"
        )
    if down:
        out += f"; for {', '.join(down)} the passive child saves a little"
    return out


def _summary(sm: dict[str, Any]) -> list[str]:
    """Commentary computed from the statistics."""
    out = []
    risk = "; ".join(
        f"{sym.split('/')[0]} " + ", ".join(f"{s['replay'][k]['sd']:.2f}" for k in TAKERS)
        for sym, s in sm.items())  # fmt: skip
    out.append(
        f"- In the replay, trading sooner cuts risk: the spread of cost across parents for "
        f"{'; '.join(TAKERS)} is {risk} bps. That is the variance half of Almgren and "
        "Chriss: a slower schedule leaves the order exposed to the price for longer."
    )
    sig = [(sym, k) for sym, s in sm.items() for k, d in s["replay"].items()
           if k != "TWAP" and _sig(d)]  # fmt: skip
    out.append("- Mean replay costs against TWAP on the same parents differ by more than two "
               "standard errors only for "
               + ", ".join(f"{s.split('/')[0]} {k} ({sm[s]['replay'][k]['diff']:+.2f} +- "
                           f"{sm[s]['replay'][k]['diff_se']:.2f})" for s, k in sig)
               + ". With our orders unable to move the recorded book, the replay sees spread and "
               "timing, not impact" + _passive_replay_text(sm) + "."
               if sig else "- Mean replay costs against TWAP on the same parents: none differs "
               "by more than two standard errors.")  # fmt: skip
    shares = ", ".join(f"{100 * s['passive_share']:.0f}% ({sym.split('/')[0]})"
                       for sym, s in sm.items())  # fmt: skip
    out.append(
        f"- Passive children filled before their slice ended {shares} of the time in the replay."
    )
    for u in (str(SIZES[0]), str(SIZES[-1])):
        parts = []
        for sym, s in sm.items():
            sim = s["sim"][u]
            clear = [k for k, d in sim.items() if k != "TWAP" and _sig(d)]
            parts.append(f"{sym.split('/')[0]}: " + (
                ", ".join(f"{k} {sim[k]['diff']:+.2f} +- {sim[k]['diff_se']:.2f}" for k in clear)
                if clear else "nothing differs clearly"))  # fmt: skip
        out.append(
            f"- In the simulator at {u} unit{'s' if u != '1' else ''} a slice, against "
            f"TWAP by more than two standard errors: {'; '.join(parts)}."
        )
    grow = ", ".join(f"{s['sim'][str(SIZES[0])]['at once']['mean']:+.2f} to "
                     f"{s['sim'][str(SIZES[-1])]['at once']['mean']:+.2f} ({sym.split('/')[0]})"
                     for sym, s in sm.items())  # fmt: skip
    worse = [sym.split("/")[0] for sym, s in sm.items()
             if _sig(s["sim"][str(SIZES[-1])]["at once"])
             and s["sim"][str(SIZES[-1])]["at once"]["diff"] > 0]  # fmt: skip
    tail = (
        f"; at the larger size it costs clearly more than TWAP for {', '.join(worse)}"
        if worse
        else ""
    )
    out.append(
        f"- Our own impact shows only in the simulator: buying everything at once costs "
        f"{grow} bps as the order grows from {SIZES[0] * N_SLICES} to "
        f"{SIZES[-1] * N_SLICES} units{tail}."
    )
    big = str(SIZES[-1])
    pas = [(sym.split("/")[0], s["sim"][big][PASSIVE]) for sym, s in sm.items()
           if _sig(s["sim"][big][PASSIVE]) and s["sim"][big][PASSIVE]["diff"] > 0]  # fmt: skip
    if pas:
        out.append(
            "- Passive children cost more than market orders in the simulator at "
            f"{big} units a slice ("
            + ", ".join(f"{n} {d['diff']:+.2f} bps" for n, d in pas)
            + "). The cause was not isolated; one candidate is the model itself, where a "
            "bid queue made larger by our own order empties less often, so the mid tends "
            "to drift up while we wait."
        )
    return out


def _figure(res: dict[str, Any], sm: dict[str, Any], t: plotting.Theme) -> plt.Figure:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    names = (*TAKERS, PASSIVE)
    marks = ("o", "s", "^", "D", "P")
    for i, (sym, s) in enumerate(sm.items()):
        for name, mk in zip(names, marks, strict=True):
            st = s["replay"][name]
            ax1.errorbar(st["sd"], st["mean"], yerr=2 * st["se"], fmt=mk, ms=5,
                         color=t.series[i], capsize=2, lw=1,
                         label=f"{sym.split('/')[0]}, {name}")  # fmt: skip
        x = np.arange(len(names))
        for j, u in enumerate(s["sim"]):
            ys = [s["sim"][u][n]["mean"] for n in names]
            es = [2 * s["sim"][u][n]["se"] for n in names]
            ax2.errorbar(
                x + 0.12 * (2 * i + j - 1.5),
                ys,
                yerr=es,
                fmt="o" if j == 0 else "s",
                ms=4.5,
                color=t.series[i],
                capsize=2,
                lw=1,
                label=f"{sym.split('/')[0]}, {u} unit{'s' if u != '1' else ''} a slice",
            )
        ax2.set_xticks(x, ["at once", "TWAP", "AC 2", "AC 5", "passive"])
    ax1.set_xlabel("spread of cost across parents (bps)")
    ax1.set_ylabel("mean cost (bps)")
    ax1.axhline(0, color=t.baseline, lw=0.8)
    plotting.title(ax1, "Replay: risk against cost", "bars: about 2 standard errors", t)
    ax1.legend(loc="upper left", ncol=2, frameon=False, fontsize=6.5, labelcolor=t.ink2)
    ys = [v for s in sm.values() for u in s["sim"].values() for v in
          (st["mean"] for st in u.values())]  # fmt: skip
    ax2.set_ylim(min(min(ys), 0) - 0.5, max(ys) * 1.8 + 0.5)
    ax2.axhline(0, color=t.baseline, lw=0.8)
    ax2.set_ylabel("mean cost (bps)")
    plotting.title(ax2, "Simulator: cost by strategy", "our orders move the book here", t)
    ax2.legend(loc="upper right", ncol=2, frameon=False, fontsize=7, labelcolor=t.ink2)
    fig.tight_layout()
    return fig


def _intro() -> str:
    return (
        f"Parent orders buy or sell over {HORIZON_NS // S // 60} minutes in {N_SLICES} "
        f"slices, starting every {EVERY_NS // S // 60} minutes. Strategies: everything at "
        "once; market orders on the Almgren-Chriss (2000) schedule, holdings "
        "$x(t) = X \\sinh(\\kappa(T-t)) / \\sinh(\\kappa T)$, with $\\kappa T$ = 0 (TWAP), 2 and "
        "5; and a passive child each slice that crosses the spread at the slice's end if it "
        "has not filled. Cost is the shortfall against the starting mid in bps; each "
        "strategy is also compared with TWAP on the same parents. In the replay our orders "
        "cannot move the recorded book (children are assumed no larger than the best "
        f"queue); in the simulator they can, at {SIZES[0]} and {SIZES[-1]} units of the "
        f"average event a slice, on {SIM_PARENTS} parents per strategy."
    )


def readme_block(res: dict[str, Any]) -> str:
    sm = res["summary"]
    fig = plotting.picture_md("reports/figures/execution.png", "Executing a large order")
    return f"""
Generated by `uv run python -m quant_micro.studies.execution_study` from the Nasdaq ITCH day of
{res["day"]}. {_intro()} Passive children use the exact queue.

{fig}

{_tables(res, sm)}

{chr(10).join(_summary(sm))}
- {next(iter(res["symbols"].values()))["parents"]} parents a side per stock in the replay, one
  simulator seed: the risk ordering is clear; most cost differences are not.
"""


def readme_block_kraken(res: dict[str, Any], itch: dict[str, Any] | None) -> str:
    sm = res["summary"]
    cov = {s: res["symbols"][s]["coverage"] for s in res["symbols"]}
    fig = plotting.picture_md("reports/figures/execution-kraken.png", "Execution, Kraken")
    note = f"{_intro()} Passive children use the conservative queue."
    return f"""
{kraken_intro("execution_study", cov, note)}

{fig}

{_tables(res, sm)}

{chr(10).join(_summary(sm))}
- {_window(cov)} of one venue; the simulator describes only the one-tick stretches.
"""


def run(repo: Path, source: Source = ITCH) -> dict[str, Any]:
    res = run_all(repo, source)
    sm = summarise(res)
    tag = "" if source.key == "itch" else f"-{source.key}"
    plotting.save_light_dark(lambda t: _figure(res, sm, t),
                             repo / "reports" / "figures" / f"execution{tag}.png")  # fmt: skip
    slim = {"day": res["day"], "source": res["source"], "summary": sm,
            "symbols": {s: {**{k: v for k, v in r.items() if k not in ("replay", "sim")},
                            "parents": r["replay"]["parents"]}
                        for s, r in res["symbols"].items()}}  # fmt: skip
    (repo / "reports" / f"execution{tag}.json").write_text(json.dumps(slim, indent=2) + "\n")
    if source.key == "itch":
        inject_file(repo / "README.md", "EXECUTION", readme_block(slim))
    else:
        inject_file(repo / "README.md", "EXECUTION_KRAKEN", readme_block_kraken(slim, None))
    return res


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[3], parse_source(None, __doc__))
