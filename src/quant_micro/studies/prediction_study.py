"""Short-horizon prediction of the mid (H3.2), on the Nasdaq ITCH day or the Kraken recording:

    uv run python -m quant_micro.studies.prediction_study [--source kraken]

Features on a 100 ms grid (``features.panel``: spread, imbalance, OFI, signed flow and past
returns over 1 and 10 s, and deeper-level OFI on Kraken); targets the mid's change 0.1, 1, 10
and 60 s ahead. Least squares, logistic regression and LightGBM, walk-forward over blocks of
time (6 on the ITCH day, about an hour each; 8 on Kraken, about 8.5 hours each), training
targets purged from each test block. Out-of-sample predictions are cached under
``data/h3/<source>/`` for the trading test (H3.3).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from quant_micro import features as F
from quant_micro import kraken_tape, plotting
from quant_micro import predict as P
from quant_micro.reporting import inject_file, md_table
from quant_micro.studies.sources import ITCH, Source, coverage, kraken_intro, parse_source
from quant_micro.studies.sources import window_text as _window

S = 1_000_000_000
STEP_NS = S // 10
WINDOWS_NS = (S, 10 * S)
HORIZONS_NS = (S // 10, S, 10 * S, 60 * S)
BLOCKS = {"itch": 6, "kraken": 8}
NAMES = {"ols": "least squares", "logit": "logistic", "gbm": "LightGBM"}


def _h(h: int) -> str:
    return f"{h / S:g}s"


def panel(repo: Path, source: Source, sym: str) -> F.Panel:
    t = source.load(repo, sym)
    bins = (kraken_tape.load_levels(source.tape_dir(repo), sym)
            if source.key != "itch" else None)  # fmt: skip
    return F.panel(t, STEP_NS, WINDOWS_NS, HORIZONS_NS, bins=bins)


def cache_path(repo: Path, source: Source, sym: str) -> Path:
    return repo / "data" / "h3" / source.key / f"{kraken_tape.file_stem(sym)}_predictions.parquet"


def run_all(repo: Path, source: Source = ITCH) -> dict[str, Any]:
    out: dict[str, Any] = {"day": source.window, "source": source.key, "symbols": {}}
    for sym in source.symbols:
        p = panel(repo, source, sym)
        res: dict[str, Any] = {"rows": int(p.ts.size), "features": list(p.names),
                               "coverage": coverage(source.load(repo, sym))}  # fmt: skip
        cache: dict[str, np.ndarray] = {"ts": p.ts, "session": p.session}
        for h in HORIZONS_NS:
            y = p.targets[_h(h)]
            cache[f"y_{_h(h)}"] = y
            res[_h(h)] = {"moved": float(np.mean(y[np.isfinite(y)] != 0))}
            for name, model in P.MODELS.items():
                pred = P.walk_forward(p.X, y, p.ts, h, BLOCKS[source.key], model)
                cache[f"{name}_{_h(h)}"] = pred
                res[_h(h)][name] = P.score(pred, y, magnitude=name != "logit").__dict__
        res["coefficients_1s"] = _coefficients(p)
        out["symbols"][sym] = res
        path = cache_path(repo, source, sym)
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table(cache), path, compression="zstd")
    return out


def _coefficients(p: F.Panel) -> dict[str, float]:
    """Least-squares coefficients on standardised features for the 1 s move, whole sample
    (descriptive only: in-sample)."""
    y = p.targets["1s"]
    ok = np.isfinite(y) & np.all(np.isfinite(p.X), axis=1)
    Z, _ = P.standardise(p.X[ok], p.X[ok][:1])
    A = np.column_stack([np.ones(ok.sum()), Z])
    beta, *_ = np.linalg.lstsq(A, y[ok], rcond=None)
    return {n: float(b) for n, b in zip(p.names, beta[1:], strict=True)}


def _figure(res: dict[str, Any], t: plotting.Theme) -> plt.Figure:
    syms = tuple(res["symbols"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))
    x = np.arange(len(HORIZONS_NS))
    styles = {"ols": "-", "logit": ":", "gbm": "--"}
    for i, sym in enumerate(syms):
        r = res["symbols"][sym]
        name = sym.split("/")[0]
        for m in ("ols", "gbm"):
            ax1.plot(x, [100 * r[_h(h)][m]["r2"] for h in HORIZONS_NS], styles[m], marker="o",
                     ms=3.5, color=t.series[i], lw=1.4, label=f"{name}, {NAMES[m]}")  # fmt: skip
        for m in P.MODELS:
            ax2.plot(x, [100 * r[_h(h)][m]["hit"] for h in HORIZONS_NS], styles[m], marker="o",
                     ms=3.5, color=t.series[i], lw=1.4, label=f"{name}, {NAMES[m]}")  # fmt: skip
    r2s = [100 * res["symbols"][s][_h(h)][m]["r2"] for s in syms for h in HORIZONS_NS
           for m in ("ols", "gbm")]  # fmt: skip
    lo = max(min(r2s), -10.0)
    ax1.set_ylim(lo - 0.3 * (max(r2s) - lo), max(r2s) + 0.9 * (max(r2s) - lo))
    for ax in (ax1, ax2):
        ax.set_xticks(x, [_h(h).replace("s", " s") for h in HORIZONS_NS])
        ax.set_xlabel("horizon")
    ax1.axhline(0, color=t.baseline, lw=0.8)
    ax1.set_ylabel("share of the mean square move explained (%)")
    plotting.title(ax1, "Out-of-sample R-squared",
                   "0 = no better than predicting no move; clipped at -10%", t)  # fmt: skip
    ax1.legend(loc="upper right", ncol=2, frameon=False, fontsize=7.5, labelcolor=t.ink2)
    ax2.axhline(50, color=t.baseline, lw=0.8)
    ax2.set_ylim(40, 95)
    ax2.set_ylabel("direction right, when the mid moved (%)")
    plotting.title(ax2, "Out-of-sample hit rate", "50 = a coin toss", t)
    ax2.legend(loc="upper right", ncol=2, frameon=False, fontsize=7.5, labelcolor=t.ink2)
    fig.tight_layout()
    return fig


def _table(res: dict[str, Any]) -> str:
    rows = []
    for sym in res["symbols"]:
        r = res["symbols"][sym]
        for h in HORIZONS_NS:
            c = r[_h(h)]
            rows.append([sym, _h(h).replace("s", " s"), f"{100 * c['moved']:.0f}%",
                         *(f"{100 * c[m]['r2']:+.2f}" for m in ("ols", "gbm")),
                         *(f"{100 * c[m]['hit']:.1f}" for m in P.MODELS)])  # fmt: skip
    first = "stock" if res["source"] == "itch" else "pair"
    return md_table([first, "horizon", "mid moved", "R-squared % (least squares)",
                     "R-squared % (LightGBM)", *(f"hit % ({NAMES[m]})" for m in P.MODELS)],
                    rows)  # fmt: skip


def _label(h: int) -> str:
    """'1 s' for the README."""
    return f"{h / S:g} s"


def _best_horizon(r: dict[str, Any]) -> int:
    """The horizon where least squares scores highest."""
    return max(HORIZONS_NS, key=lambda h: float(r[_h(h)]["ols"]["r2"]))


def _summary(res: dict[str, Any]) -> list[str]:
    """Commentary computed from the scores."""
    syms = tuple(res["symbols"])
    names = [s.split("/")[0] for s in syms]
    r = {s: res["symbols"][s] for s in syms}
    best = {s: _best_horizon(r[s]) for s in syms}
    where = ", ".join(f"{_label(best[s])} ({n}, {100 * r[s][_h(best[s])]['ols']['r2']:+.2f}%)"
                      for s, n in zip(syms, names, strict=True))  # fmt: skip
    hits = [100 * r[s][_h(S)]["logit"]["hit"] for s in syms]
    out = [
        f"- Least squares does best at {where}. A second ahead the logistic model calls the "
        f"direction right {hits[0]:.1f}% ({names[0]}) and {hits[1]:.1f}% ({names[1]}) of the "
        "time the mid moves."
    ]
    last = HORIZONS_NS[-1]
    dead = [n for s, n in zip(syms, names, strict=True) if r[s][_h(last)]["ols"]["r2"] <= 0.001]
    if dead:
        far = max(abs(100 * r[s][_h(last)][m]["hit"] - 50) for s in syms for m in P.MODELS)
        out.append(
            f"- By {_label(last)} nothing is left for {' and '.join(dead)}: R-squared "
            f"is at or below zero, and every hit rate is within {far:.1f} points of a "
            "coin toss."
        )
    cases = [(n, h) for s, n in zip(syms, names, strict=True) for h in HORIZONS_NS]
    better = [(n, h) for s, n in zip(syms, names, strict=True) for h in HORIZONS_NS
              if r[s][_h(h)]["gbm"]["r2"] > r[s][_h(h)]["ols"]["r2"]]  # fmt: skip
    which = f" ({', '.join(f'{n} {_label(h)}' for n, h in better)})" if better else ""
    out.append(
        f"- LightGBM beats least squares on R-squared in {len(better)} of {len(cases)} "
        f"cases{which}. Where it loses it loses most at long horizons, likely by fitting "
        "patterns in the training blocks that do not carry over."
    )
    moved = " and ".join(f"{100 * r[s][_h(S)]['moved']:.0f}% ({n})"
                         for s, n in zip(syms, names, strict=True))  # fmt: skip
    out.append(
        "- Hit rates count only rows where the mid moved and the model called a "
        f"direction; a move a second ahead happens in {moved} of rows. Whether any of "
        "this pays after the spread, fees and latency is the next step (H3.3)."
    )
    return out


def readme_block(res: dict[str, Any]) -> str:
    fig = plotting.picture_md("reports/figures/prediction.png", "Short-horizon prediction")
    return f"""
Generated by `uv run python -m quant_micro.studies.prediction_study` from the Nasdaq ITCH day of
{res["day"]}, market hours. Every 100 ms, features from data up to that moment (spread,
imbalance at the best quotes, OFI, signed traded volume and the past move over 1 s and 10 s)
predict the mid's change {", ".join(_h(h).replace("s", " s") for h in HORIZONS_NS)} ahead, in
bps. Walk-forward: the day is cut into {BLOCKS["itch"]} blocks and each block is predicted by
models fitted on the blocks before it, with training targets that reach into it removed.
R-squared is $1 - \\sum (y - \\hat y)^2 / \\sum y^2$, so predicting no move scores 0.

{fig}

{_table(res)}

{chr(10).join(_summary(res))}
- One day of two stocks, {BLOCKS["itch"] - 1} test blocks each: enough to see the edge decay
  with horizon, not to pin its size down.
"""


def readme_block_kraken(res: dict[str, Any], itch: dict[str, Any] | None) -> str:
    cov = {s: res["symbols"][s]["coverage"] for s in res["symbols"]}
    fig = plotting.picture_md("reports/figures/prediction-kraken.png", "Prediction, Kraken")
    note = (f"The same design, adding OFI of levels 2 to 10 over 1 s and 10 s (closed 1-second "
            f"bins only); {BLOCKS['kraken']} blocks of about 8.5 hours, and no feature or target "
            "crosses a session break.")  # fmt: skip
    comp = ""
    if itch is not None:
        v = [100 * itch["symbols"][s]["1s"]["ols"]["r2"] for s in itch["symbols"]]
        hv = [100 * itch["symbols"][s]["1s"]["logit"]["hit"] for s in itch["symbols"]]
        comp = (f"\n- On the ITCH day the 1 s numbers were R-squared {min(v):+.2f} to "
                f"{max(v):+.2f}% and hit rates {min(hv):.1f} to {max(hv):.1f}%.")  # fmt: skip
    return f"""
{kraken_intro("prediction_study", cov, note)}

{fig}

{_table(res)}

{chr(10).join(_summary(res))}{comp}
- {_window(cov)} of one venue, {BLOCKS["kraken"] - 1} test blocks per pair, some fitted in a
  different spread regime from the one they are scored in: the numbers show what is
  predictable this week, not a stable edge.
"""


def run(repo: Path, source: Source = ITCH) -> dict[str, Any]:
    res = run_all(repo, source)
    tag = "" if source.key == "itch" else f"-{source.key}"
    plotting.save_light_dark(lambda t: _figure(res, t),
                             repo / "reports" / "figures" / f"prediction{tag}.png")  # fmt: skip
    (repo / "reports" / f"prediction{tag}.json").write_text(json.dumps(res, indent=2) + "\n")
    if source.key == "itch":
        inject_file(repo / "README.md", "PREDICT", readme_block(res))
    else:
        prior_path = repo / "reports" / "prediction.json"
        prior = json.loads(prior_path.read_text()) if prior_path.exists() else None
        inject_file(repo / "README.md", "PREDICT_KRAKEN", readme_block_kraken(res, prior))
    return res


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[3], parse_source(None, __doc__))
