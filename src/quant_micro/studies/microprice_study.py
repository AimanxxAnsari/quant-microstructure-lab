"""The microprice (H2.3), on the Nasdaq ITCH day or the Kraken recording:

    uv run python -m quant_micro.studies.microprice_study [--source kraken]

AAPL and MSFT on 30 July 2019, or BTC/USD and ETH/USD over the Kraken window (cached tapes).
Stoikov's microprice is fitted on one half of market hours (Kraken: of the window) and tested
on the other, both ways round (10 imbalance buckets, spreads of 1 and 2
ticks). Each predictor is an adjustment to the mid: none (the mid), the weighted mid
(I - 1/2) S, and the microprice g*(S, I). They are scored by the share of the realised mid
change they explain, for the mid's next move and at clock horizons.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from quant_micro import microprice as mp
from quant_micro import plotting
from quant_micro.reporting import inject_file, md_table
from quant_micro.studies.signs_study import SYMBOLS
from quant_micro.studies.sources import ITCH, Source, coverage, kraken_intro, parse_source
from quant_micro.studies.sources import window_text as _window
from quant_micro.tape import TapeData

N_IMB, N_SPREAD = 10, 2
HORIZONS_S = (0.1, 1.0, 10.0, 60.0)
TARGETS = ("next move", *(f"{h:g} s" for h in HORIZONS_S))


def _targets(st: mp.States) -> dict[str, np.ndarray]:
    out = {"next move": mp.next_change(st)}
    for h in HORIZONS_S:
        out[f"{h:g} s"] = mp.future_mid(st, int(h * 1e9)) - st.mid
    return out


def _scores(st: mp.States, test: np.ndarray, f: mp.Fit,
            tg: dict[str, np.ndarray]) -> dict[str, Any]:  # fmt: skip
    micro = f.adjustment(st.spread, st.imbalance)
    weighted = (st.imbalance - 0.5) * st.spread
    ok = test & np.isfinite(micro)
    out: dict[str, Any] = {"coverage": float(ok.sum() / test.sum())}
    for name, sel in (("all", ok), *((f"spread {s}", ok & (st.spread == s))
                                     for s in range(1, N_SPREAD + 1))):  # fmt: skip
        out[name] = {t: {"weighted": mp.r2(weighted[sel], tg[t][sel]),
                         "micro": mp.r2(micro[sel], tg[t][sel])} for t in TARGETS}  # fmt: skip
    return out


N_SPREAD_BPS = 4


def run_bps(t: TapeData) -> dict[str, Any]:
    """The microprice on bps states (spread buckets, moves of any size), same two folds;
    weighted mid and microprice scored on the same states, in bps."""
    st = mp.states_bps(t)
    tg = _targets(st)
    am = st.ts < (t.open_ns + t.close_ns) // 2
    folds = {}
    for name, train, test in (("first half to second", am, ~am),
                              ("second half to first", ~am, am)):  # fmt: skip
        f = mp.fit_bps(st, train, N_SPREAD_BPS, N_IMB)
        micro = f.adjustment(st.spread, st.imbalance)
        weighted = (st.imbalance - 0.5) * st.spread
        folds[name] = {"edges": f.edges.tolist(), "transitions": f.transitions,
                       "all": {tg_: {"weighted": mp.r2(weighted[test], tg[tg_][test]),
                                     "micro": mp.r2(micro[test], tg[tg_][test])}
                               for tg_ in TARGETS}}  # fmt: skip
    whole = mp.fit_bps(st, np.ones(st.ts.size, bool), N_SPREAD_BPS, N_IMB)
    return {
        "folds": folds,
        "g": whole.g.tolist(),
        "edges": whole.edges.tolist(),
        "spread_mean": whole.spread_mean.tolist(),
        "states": int(st.ts.size),
    }


def run_all(repo: Path, source: Source = ITCH) -> dict[str, Any]:
    out: dict[str, Any] = {"day": source.window, "source": source.key, "symbols": {}}
    for sym in source.symbols:
        t = source.load(repo, sym)
        st = mp.states(t)
        tg = _targets(st)
        am = st.ts < (t.open_ns + t.close_ns) // 2
        folds, fits = {}, []
        for name, train, test in (("morning to afternoon", am, ~am),
                                  ("afternoon to morning", ~am, am)):  # fmt: skip
            f = mp.fit(st, train, N_IMB, N_SPREAD)
            fits.append(f)
            folds[name] = {"kept": f.kept, "iterations": f.iterations,
                           "transitions": f.transitions, **_scores(st, test, f, tg)}  # fmt: skip
        whole = mp.fit(st, np.ones(st.ts.size, bool), N_IMB, N_SPREAD)
        out["symbols"][sym] = {
            "states": int(st.ts.size),
            "spread_share": {str(s): float(np.mean(st.spread == s)) for s in (1, 2, 3)},
            "folds": folds, "g": whole.g.tolist(), "g1": whole.g1.tolist(),
            "g_folds": [f.g.tolist() for f in fits], "coverage": coverage(t),
            "kept_by_move": mp.kept_by_move(st, N_SPREAD),
            **({"bps": run_bps(t)} if source.key != "itch" else {}),
        }  # fmt: skip
    return out


def _mean(res: dict[str, Any], sym: str, part: str, target: str, model: str) -> float:
    folds = res["symbols"][sym]["folds"].values()
    return float(np.mean([f[part][target][model] for f in folds]))


def _figure(res: dict[str, Any], t: plotting.Theme) -> plt.Figure:
    syms = tuple(res["symbols"])
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    centres = (np.arange(N_IMB) + 0.5) / N_IMB
    whole = "fitted on the whole day" if res["source"] == "itch" else "fitted on the whole window"
    for ax, sym in zip(axes[:2], syms, strict=True):
        g = np.array(res["symbols"][sym]["g"])
        for s in range(1, N_SPREAD + 1):
            c = t.series[s - 1]
            ax.plot(centres, g[s - 1], marker="o", ms=3.5, color=c, lw=1.4,
                    label=f"microprice, spread {s}")  # fmt: skip
            ax.plot(centres, (centres - 0.5) * s, ls="--", color=c, lw=1.0,
                    label=f"weighted mid, spread {s}")  # fmt: skip
        ax.axhline(0, color=t.baseline, lw=0.8)
        ax.set_xlabel("imbalance I = bid size / (bid size + ask size)")
        ax.set_ylabel("adjustment to the mid (ticks)")
        ax.set_ylim(-1.15, 1.45)
        plotting.title(ax, f"{sym}: microprice against weighted mid", whole, t)
        ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=7.5, labelcolor=t.ink2)
    ax = axes[2]
    x = np.arange(len(TARGETS))
    for i, sym in enumerate(syms):
        for model, ls in (("micro", "-"), ("weighted", "--")):
            y = [100 * _mean(res, sym, "all", tg, model) for tg in TARGETS]
            name = "microprice" if model == "micro" else "weighted mid"
            ax.plot(x, y, ls, marker="o", ms=3.5, color=t.series[i], lw=1.4,
                    label=f"{sym.split('/')[0]}, {name}")  # fmt: skip
    ax.axhline(0, color=t.baseline, lw=0.8)
    ax.set_xticks(x, TARGETS)
    ax.set_xlabel("target: the mid's next move, or its change after a horizon")
    ax.set_ylabel("share of the mid change explained (%)")
    half = "half-day" if res["source"] == "itch" else "half-window"
    plotting.title(ax, f"Out of sample (mean of two {half} folds)",
                   "0 = no better than the mid itself", t)  # fmt: skip
    ax.legend(loc="upper right", frameon=False, fontsize=7.5, labelcolor=t.ink2)
    fig.tight_layout()
    return fig


def _table(res: dict[str, Any]) -> str:
    rows = []
    for sym in res["symbols"]:
        for part in ("all", *(f"spread {s}" for s in range(1, N_SPREAD + 1))):
            rows.append([sym, part, *(
                f"{100 * _mean(res, sym, part, tg, 'weighted'):+.1f} / "
                f"{100 * _mean(res, sym, part, tg, 'micro'):+.1f}" for tg in TARGETS)])  # fmt: skip
    first = "stock" if res["source"] == "itch" else "pair"
    return md_table([first, "states", *TARGETS], rows)


def _wins(res: dict[str, Any], target: str) -> str:
    out = []
    for sym in res["symbols"]:
        folds = res["symbols"][sym]["folds"].values()
        n = sum(f["all"][target]["micro"] > f["all"][target]["weighted"] for f in folds)
        out.append(f"{sym.split('/')[0]} {n} of {len(folds)}")
    return ", ".join(out)


def _horizons(res: dict[str, Any], sym: str) -> str:
    clock = TARGETS[1:]
    ahead = [tg for tg in clock if _mean(res, sym, "all", tg, "micro")
             > _mean(res, sym, "all", tg, "weighted")]  # fmt: skip
    name = sym.split("/")[0]
    if len(ahead) == len(clock):
        return f"for {name} the microprice is ahead at every horizon"
    if not ahead:
        return f"for {name} the weighted mid is ahead at every horizon"
    return f"for {name} the microprice is ahead at {', '.join(ahead)} only"


def readme_block(res: dict[str, Any]) -> str:
    g = {s: np.array(res["symbols"][s]["g"]) for s in SYMBOLS}
    edge = {s: (g[s][0, -1], g[s][1, -1]) for s in SYMBOLS}
    nm = {s: (_mean(res, s, "all", "next move", "weighted"),
              _mean(res, s, "all", "next move", "micro")) for s in SYMBOLS}  # fmt: skip

    def best(tg: str) -> float:
        return 100 * max(
            _mean(res, s, "all", tg, m) for s in SYMBOLS for m in ("micro", "weighted")
        )

    cover = {s: 100 * (res["symbols"][s]["spread_share"]["1"]
                       + res["symbols"][s]["spread_share"]["2"]) for s in SYMBOLS}  # fmt: skip
    w_edge = (1 - 0.5 / N_IMB) - 0.5  # weighted mid at the top bucket's centre, one tick
    fig = plotting.picture_md("reports/figures/microprice.png", "Microprice")
    return f"""
Generated by `uv run python -m quant_micro.studies.microprice_study` from the Nasdaq ITCH day of
{res["day"]}. Stoikov's (2018) microprice is the mid plus the expected total move of the mid
from the current state of the best quotes, spread $S$ and imbalance
$I = Q^b / (Q^b + Q^a)$:

$$ P^{{micro}} = M + g^*(S, I), \\qquad g^* = \\sum_{{k \\ge 0}} B^k G_1, $$

where $G_1$ is the expected move up to the mid's next change and $B$ is the chain of states
just after it, both estimated from every change of the best quotes (10 imbalance buckets,
spreads of 1 and 2 ticks, which cover {cover["AAPL"]:.0f}% of AAPL's states and
{cover["MSFT"]:.0f}% of MSFT's). The
weighted mid $I P^a + (1 - I) P^b$ is $M + (I - 1/2) S$. Each is fitted on one half of market
hours and scored on the other, both ways round.

{fig}

Share of the realised mid change explained, in %, weighted mid / microprice (mean of the two
folds; 0 means no better than the mid itself, negative means worse):

{_table(res)}

- For the mid's next move, the target the microprice is built from, it beats the weighted mid
  in {_wins(res, "next move")} folds: {100 * nm["AAPL"][1]:+.1f}% against
  {100 * nm["AAPL"][0]:+.1f}% for AAPL, {100 * nm["MSFT"][1]:+.1f}% against
  {100 * nm["MSFT"][0]:+.1f}% for MSFT.
  For AAPL that is still very little: its imbalance says almost nothing about the next move.
- In the most lopsided bucket at a one-tick spread the weighted mid adjusts by {w_edge:.2f} ticks
  and the microprice by {edge["AAPL"][0]:.2f} (AAPL) and {edge["MSFT"][0]:.2f} (MSFT). At two
  ticks the weighted mid doubles to {2 * w_edge:.2f} while the microprice stays at
  {edge["AAPL"][1]:.2f} and {edge["MSFT"][1]:.2f}: the weighted mid overreacts to imbalance when
  the spread is wide, as Stoikov argues, and that is where it loses most.
- At fixed clock horizons (the microprice forecasts where the mid settles, not where it is
  after a set time) {_horizons(res, "AAPL")}; {_horizons(res, "MSFT")}. The best score at
  10 s is {best("10 s"):.1f}% and at 60 s {best("60 s"):.1f}%: imbalance is a short-lived
  signal. One day, two stocks; samples overlap, so no standard errors are given.
"""


def readme_block_kraken(res: dict[str, Any], itch: dict[str, Any] | None) -> str:
    syms = tuple(res["symbols"])
    b, e = syms
    g = {s: np.array(res["symbols"][s]["g"]) for s in syms}
    nm = {s: (_mean(res, s, "all", "next move", "weighted"),
              _mean(res, s, "all", "next move", "micro")) for s in syms}  # fmt: skip
    cover = {s: 100 * (res["symbols"][s]["spread_share"]["1"]
                       + res["symbols"][s]["spread_share"]["2"]) for s in syms}  # fmt: skip
    one = {s: 100 * res["symbols"][s]["spread_share"]["1"] for s in syms}
    w_edge = (1 - 0.5 / N_IMB) - 0.5

    def best(tg: str) -> float:
        return 100 * max(_mean(res, s, "all", tg, m) for s in syms for m in ("micro", "weighted"))

    comp = ""
    if itch is not None:
        inm = [100 * _mean(itch, s, "all", "next move", "micro") for s in itch["symbols"]]
        comp = (f" On the ITCH day the microprice explained {min(inm):+.1f} to {max(inm):+.1f}% "
                "of the next move.")  # fmt: skip
    cov = {s: res["symbols"][s]["coverage"] for s in syms}
    fig = plotting.picture_md("reports/figures/microprice-kraken.png", "Microprice, Kraken")
    note = (
        f"The same design, fitted on one half of the window and scored on the other. "
        f"Spreads of 1 and 2 ticks cover {cover[b]:.0f}% of BTC's states and "
        f"{cover[e]:.0f}% of ETH's ({one[b]:.0f}% and {one[e]:.0f}% at one tick)."
    )
    return f"""
{kraken_intro("microprice_study", cov, note)}

{fig}

Share of the realised mid change explained, in %, weighted mid / microprice (mean of the two
folds):

{_table(res)}

- For the mid's next move the microprice beats the weighted mid in {_wins(res, "next move")}
  folds: {100 * nm[b][1]:+.1f}% against {100 * nm[b][0]:+.1f}% for BTC and
  {100 * nm[e][1]:+.1f}% against {100 * nm[e][0]:+.1f}% for ETH.{comp}
- In the most lopsided bucket at a one-tick spread the weighted mid adjusts by {w_edge:.2f}
  ticks and the microprice by {g[b][0, -1]:.2f} (BTC) and {g[e][0, -1]:.2f} (ETH); at two ticks
  the weighted mid moves {2 * w_edge:.2f} and the microprice {g[b][1, -1]:.2f} and
  {g[e][1, -1]:.2f}.
- At clock horizons {_horizons(res, b)}; {_horizons(res, e)}. The best score at 10 s is
  {best("10 s"):.1f}% and at 60 s {best("60 s"):.1f}%.
- {_bias(res)}

**On spread buckets in bps.** The same chain on every two-sided state, with the spread in bps
cut at quantiles into up to {N_SPREAD_BPS} buckets (edges {_edges(res)}) and the expected move
taken from the data, so moves of any size count. Scores in %, weighted mid / microprice, both
on the same states, mean of the two folds:

{_table_bps(res)}

{_bps_text(res)}
- Two folds of {_window(cov)} on one venue, and the halves fall either side of the change in
  spreads, so each fold is fitted on one regime and scored on the other; samples overlap, so no
  standard errors are given.
"""


def _bps_mean(res: dict[str, Any], sym: str, target: str, model: str) -> float:
    folds = res["symbols"][sym]["bps"]["folds"].values()
    return float(np.mean([f["all"][target][model] for f in folds]))


def _edges(res: dict[str, Any]) -> str:
    parts = []
    for sym in res["symbols"]:
        e = res["symbols"][sym]["bps"]["edges"]
        parts.append(f"{', '.join(f'{x:.3g}' for x in e)} bps for {sym.split('/')[0]}")
    return "; ".join(parts)


def _table_bps(res: dict[str, Any]) -> str:
    rows = [[sym, *(f"{100 * _bps_mean(res, sym, tg, 'weighted'):+.1f} / "
                    f"{100 * _bps_mean(res, sym, tg, 'micro'):+.1f}" for tg in TARGETS)]
            for sym in res["symbols"]]  # fmt: skip
    return md_table(["pair", *TARGETS], rows)


def _bps_text(res: dict[str, Any]) -> str:
    """Who wins, fold by fold and target by target, from the scores."""
    wins, total, ahead, pos = 0, 0, [], []
    for sym in res["symbols"]:
        folds = res["symbols"][sym]["bps"]["folds"].values()
        for f in folds:
            for tg in TARGETS:
                total += 1
                wins += f["all"][tg]["micro"] > f["all"][tg]["weighted"]
        name = sym.split("/")[0]
        best = max(TARGETS, key=lambda tg: _bps_mean(res, sym, tg, "micro"))
        pos.append(f"{100 * _bps_mean(res, sym, best, 'micro'):+.1f}% at {best} ({name})")
        micro = [_bps_mean(res, sym, tg, "micro") for tg in TARGETS]
        weighted = [_bps_mean(res, sym, tg, "weighted") for tg in TARGETS]
        if all(m >= w for m, w in zip(micro, weighted, strict=True)):
            ahead.append(name)
    nm = [100 * _bps_mean(res, s, "next move", "weighted") for s in res["symbols"]]
    out = (
        f"- The microprice beats the weighted mid in {wins} of {total} fold and target pairs; "
        f"its best mean score is {' and '.join(pos)}. That is a small gain over the mid "
        "itself: the wins come mostly from the weighted mid doing badly. "
    )
    if ahead:
        out += f"It is ahead at every target for {' and '.join(ahead)}. "
    if min(nm) < -50:
        out += (
            f"The weighted mid does far worse than the mid itself on the next move "
            f"({min(nm):+.0f} to {max(nm):+.0f}%): with wide spreads (I - 1/2) S overshoots, "
            "the overreaction Stoikov describes, now at full size."
        )
    return out.strip()


def _bias(res: dict[str, Any]) -> str:
    """Whether the paper's state space drops the moves it is meant to explain."""
    k = {s.split("/")[0]: res["symbols"][s]["kept_by_move"] for s in res["symbols"]}
    parts = [f"{100 * m:.0f}% of the transitions where the mid moved against {100 * q:.0f}% "
             f"where it did not ({s})" for s, (m, q) in k.items()]  # fmt: skip
    biased = any(m < 0.8 * q for m, q in k.values())
    tail = (" Almost every move of the mid leaves that state space: it jumps more than a tick "
            "or leaves the spread wider than two. Fitted on the few moves that remain, the "
            "microprice is pulled towards the mid, so this is not a fair test of it on these "
            "books; a state space with wider spreads and larger moves would be."
            if biased else "")  # fmt: skip
    return "The paper's state space (spreads of 1 and 2 ticks, moves of at most one) keeps " + (
        "; ".join(parts) + "." + tail
    )


def _figure_bps(res: dict[str, Any], t: plotting.Theme) -> plt.Figure:
    """Kraken: g* on bps states by spread bucket, and out-of-sample scores on those states."""
    syms = tuple(res["symbols"])
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    centres = (np.arange(N_IMB) + 0.5) / N_IMB
    for ax, sym in zip(axes[:2], syms, strict=True):
        b = res["symbols"][sym]["bps"]
        g = np.array(b["g"])
        for k, s_mean in enumerate(b["spread_mean"]):
            ax.plot(centres, g[k], marker="o", ms=3.5, color=t.series[k], lw=1.4,
                    label=f"spread about {s_mean:.2g} bps")  # fmt: skip
        ax.axhline(0, color=t.baseline, lw=0.8)
        top = float(np.max(np.abs(g)))
        ax.set_ylim(-1.2 * top, 2.0 * top)
        ax.set_xlabel("imbalance I = bid size / (bid size + ask size)")
        ax.set_ylabel("microprice adjustment to the mid (bps)")
        plotting.title(ax, f"{sym}: microprice on bps states",
                       "fitted on the whole window, by spread bucket", t)  # fmt: skip
        ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=7.5, labelcolor=t.ink2)
    ax = axes[2]
    x = np.arange(len(TARGETS))
    for i, sym in enumerate(syms):
        y = [100 * _bps_mean(res, sym, tg, "micro") for tg in TARGETS]
        ax.plot(x, y, marker="o", ms=3.5, color=t.series[i], lw=1.4,
                label=f"{sym.split('/')[0]}, microprice (bps states)")  # fmt: skip
    ax.axhline(0, color=t.baseline, lw=0.8)
    lo = min(100 * _bps_mean(res, s, tg, "micro") for s in syms for tg in TARGETS)
    hi = max(100 * _bps_mean(res, s, tg, "micro") for s in syms for tg in TARGETS)
    ax.set_ylim(min(lo, 0) - 0.5 * (hi - min(lo, 0)), 1.6 * hi)
    ax.set_xticks(x, TARGETS)
    ax.set_xlabel("target: the mid's next move, or its change after a horizon")
    ax.set_ylabel("share of the mid change explained (%)")
    plotting.title(ax, "Out of sample (mean of two half-window folds)",
                   "weighted mid off the scale below; see the table", t)  # fmt: skip
    ax.legend(loc="upper right", frameon=False, fontsize=7.5, labelcolor=t.ink2)
    fig.tight_layout()
    return fig


def run(repo: Path, source: Source = ITCH) -> dict[str, Any]:
    res = run_all(repo, source)
    tag = "" if source.key == "itch" else f"-{source.key}"
    draw = _figure if source.key == "itch" else _figure_bps
    plotting.save_light_dark(lambda t: draw(res, t),
                             repo / "reports" / "figures" / f"microprice{tag}.png")  # fmt: skip
    (repo / "reports" / f"microprice{tag}.json").write_text(json.dumps(res, indent=2) + "\n")
    if source.key == "itch":
        inject_file(repo / "README.md", "MICROPRICE", readme_block(res))
    else:
        prior_path = repo / "reports" / "microprice.json"
        prior = json.loads(prior_path.read_text()) if prior_path.exists() else None
        inject_file(repo / "README.md", "MICROPRICE_KRAKEN", readme_block_kraken(res, prior))
    return res


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[3], parse_source(None, __doc__))
