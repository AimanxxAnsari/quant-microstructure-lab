"""H5 report: the C++ ITCH book against the Python book, from the saved check and benchmark
results:

    make cpp-check   (scripts/cpp_check.py: the full day, two symbols and the whole market)
    make cpp-bench   (benchmarks/cpp_bench.cpp: the book alone, Google Benchmark)
    uv run python -m quant_micro.studies.cpp_study   (or make cpp-report)

Reads reports/cpp_check.json, reports/cpp_check_market.json and the raw Google Benchmark
output, keeps only the timings from the latter (reports/cpp_bench.json; the raw file names the
host), draws reports/figures/cpp.png and writes the README's H5 section. Every sentence of
commentary is computed from those numbers.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from quant_micro import plotting
from quant_micro.errors import DataInputError
from quant_micro.reporting import inject_file, md_table

READ = "read only (C++: decompress and frame)"
RAW_BENCH = Path("build/release/cpp_bench_raw.json")
_BENCH_NAME = re.compile(r"BM_Book<qml::(\w+)Storage>/(\d+)_median")


def bench_summary(raw: dict[str, Any]) -> dict[str, Any]:
    """Median throughput per storage and book depth from Google Benchmark's JSON, nothing
    else (the raw context holds the host name)."""
    out: dict[str, dict[str, float]] = {}
    for b in raw["benchmarks"]:
        m = _BENCH_NAME.fullmatch(b["name"])
        if m:
            out.setdefault(m.group(1).lower(), {})[m.group(2)] = b["items_per_second"] / 1e6
    if not out:
        raise DataInputError("no BM_Book medians in the benchmark output")
    ctx = raw.get("context", {})
    return {"million_messages_a_second": out,
            "repetitions": int(raw["benchmarks"][0].get("repetitions", 1)),
            "build": ctx.get("library_build_type", "unknown")}  # fmt: skip


def load(repo: Path) -> dict[str, Any]:
    rep = repo / "reports"
    two = json.loads((rep / "cpp_check.json").read_text())
    market = json.loads((rep / "cpp_check_market.json").read_text())
    raw = repo / RAW_BENCH
    if raw.exists():
        bench = bench_summary(json.loads(raw.read_text()))
        (rep / "cpp_bench.json").write_text(json.dumps(bench, indent=2) + "\n")
    bench = json.loads((rep / "cpp_bench.json").read_text())
    return {"two": two, "market": market, "bench": bench}


def _worker_seconds(r: dict[str, Any]) -> dict[int, float]:
    """Whole-market scan time of the fast book by number of book threads (H5.4)."""
    return {int(w): float(r["seconds"][f"C++ fast, {w} workers"]) for w in r.get("workers", {})}


def _best(r: dict[str, Any]) -> tuple[int, float]:
    ws = _worker_seconds(r)
    w = min(ws, key=lambda k: ws[k])
    return w, ws[w]


def _stages(r: dict[str, Any]) -> dict[str, float]:
    s = r["seconds"]
    out = {"Python book": s["Python book"], "C++ reference book": s["C++ reference book"],
           "C++ fast book": s["C++ fast book"]}  # fmt: skip
    if r.get("workers"):
        w, sec = _best(r)
        out[f"C++ fast book, {w} workers"] = sec
    out["reading the file only"] = s[READ]
    return out


def _book_seconds(r: dict[str, Any], key: str) -> float:
    """Time spent beyond reading the file: what the book itself costs."""
    return float(r["seconds"][key] - r["seconds"][READ])


def _figure(res: dict[str, Any], t: plotting.Theme) -> plt.Figure:
    fig, grid = plt.subplots(2, 2, figsize=(12.5, 8.2))
    axes = grid.ravel()
    for ax, key, head in ((axes[0], "market", "Whole market"), (axes[1], "two", "AAPL and MSFT")):
        st = _stages(res[key])
        names, secs = list(st)[::-1], list(st.values())[::-1]
        palette = {"Python book": t.series[1], "C++ reference book": t.series[3],
                   "C++ fast book": t.series[0], "reading the file only": t.muted}  # fmt: skip
        ax.barh(names, secs, color=[palette.get(n, t.series[2]) for n in names], height=0.6)
        for y, v in enumerate(secs):
            ax.text(v, y, f" {v:,.1f} s", va="center", ha="left", fontsize=8, color=t.ink2)
        ax.set_xlim(0, max(secs) * 1.25)
        ax.set_xlabel("seconds for the whole ITCH day")
        books = res[key].get("books", 2)
        plotting.title(ax, head, f"{books:,} books, {res[key]['messages'] / 1e6:,.0f}M messages",
                       t)  # fmt: skip
    _workers_panel(axes[2], res["market"], t)
    ax = axes[3]
    tp = res["bench"]["million_messages_a_second"]
    depths = sorted(tp["std"], key=int)
    x = np.arange(len(depths))
    for i, (store, label) in enumerate((("std", "reference"), ("fast", "fast"))):
        ax.bar(x + (i - 0.5) * 0.38, [tp[store][d] for d in depths], width=0.36,
               color=t.series[3] if store == "std" else t.series[0], label=label)  # fmt: skip
    ax.set_xticks(x, [f"{int(d):,}" for d in depths])
    ax.set_xlabel("live orders on the book")
    ax.set_ylabel("million messages a second")
    ax.legend(loc="upper right", frameon=False, fontsize=8, labelcolor=t.ink2)
    ax.set_ylim(0, max(max(v.values()) for v in tp.values()) * 1.3)
    plotting.title(ax, "The book alone", "in-memory synthetic stream", t)
    fig.tight_layout()
    return fig


def _workers_panel(ax: plt.Axes, mk: dict[str, Any], t: plotting.Theme) -> None:
    ws = _worker_seconds(mk)
    x = sorted(ws)
    ax.plot(x, [ws[w] for w in x], "-o", color=t.series[2], lw=1.6, ms=5,
            label="fast book on worker threads")  # fmt: skip
    one, read = mk["seconds"]["C++ fast book"], mk["seconds"][READ]
    ax.axhline(one, color=t.series[0], lw=1.2, ls="--", label=f"one thread ({one:.1f} s)")
    ax.axhline(read, color=t.muted, lw=1.2, ls=":", label=f"reading the file only ({read:.1f} s)")
    ax.set_xticks(x)
    ax.set_xlabel("worker threads running books (plus one reading, one decompressing)")
    ax.set_ylabel("seconds for the whole ITCH day")
    ax.set_ylim(0, one * 1.3)
    ax.legend(loc="upper right", frameon=False, fontsize=8, labelcolor=t.ink2)
    plotting.title(ax, "Books in parallel (H5.4)", "whole market, fast storage", t)


def _table(res: dict[str, Any]) -> str:
    rows = []
    for key, label in (("two", "AAPL and MSFT"), ("market", "Whole market")):
        r = res[key]
        n = r["messages"] / 1e6
        for name, sec in _stages(r).items():
            rows.append([label, name, f"{sec:,.1f}", f"{n / sec:,.1f}"])
    return md_table(["scan of the day", "stage", "seconds", "million messages a second"], rows)


def _summary(res: dict[str, Any]) -> list[str]:
    two, mk, tp = res["two"], res["market"], res["bench"]["million_messages_a_second"]
    s2, sm = two["seconds"], mk["seconds"]
    out = []
    eq = two["all_equal"] and mk["all_equal"]
    rows = {k: sum(v[f"{k}_rows"] for v in two["checks"]["fast"].values())
            for k in ("quotes", "trades", "orders")}  # fmt: skip
    agree = mk["books_agreeing_with_python"]
    out.append(
        f"- {'Identical' if eq else 'NOT identical'}: on the AAPL and MSFT day every C++ run "
        f"records the same {rows['quotes']:,} quotes, {rows['trades']:,} trades and "
        f"{rows['orders']:,} order events as the Python book, row for row; across the whole "
        f"market, {min(agree.values()):,} of {mk['books']:,} books end the day in the same "
        f"state as in the Python book in every one of the {len(agree)} C++ runs (both "
        "storages on one thread, and the fast one on 1 to 10 worker threads)."
    )
    tot = mk["totals"]
    out.append(
        f"- Whole market, all books: {tot['problems']:,} problems, {tot['orders_left']:,} orders "
        f"left at the end of the day, {tot['crossed_in_market_hours']:,} adds that left a "
        "crossed book during market hours"
        + (" (the same counts in every run)." if eq else " (Python book).")
    )
    fast_vs_py = s2["Python book"] / s2["C++ fast book"]
    ceiling = s2["Python book"] / s2[READ]
    out.append(
        f"- AAPL and MSFT: the C++ scan is {fast_vs_py:.1f} times faster than Python end to end, "
        f"but reading the file alone takes {s2[READ]:.1f} of its {s2['C++ fast book']:.1f} s; "
        f"no book could do better than {ceiling:.1f} times here. The fast and reference books "
        f"differ by {abs(s2['C++ reference book'] - s2['C++ fast book']):.1f} s."
    )
    b_ref, b_fast = _book_seconds(mk, "C++ reference book"), _book_seconds(mk, "C++ fast book")
    out.append(
        f"- Whole market, where every message reaches a book: the book's own time (scan minus "
        f"reading) falls from {b_ref:.1f} s with the reference storage to {b_fast:.1f} s with "
        f"the fast one ({b_ref / b_fast:.1f} times); the scan from "
        f"{sm['C++ reference book']:.1f} to {sm['C++ fast book']:.1f} s. Python takes "
        f"{sm['Python book']:,.0f} s ({sm['Python book'] / sm['C++ fast book']:.1f} times the "
        "fast C++ scan)."
    )
    out += _parallel_summary(mk, b_fast)
    depths = sorted(tp["std"], key=int)
    ratios = [tp["fast"][d] / tp["std"][d] for d in depths]
    out.append(
        f"- The book alone on one in-memory book: the fast storage handles "
        f"{min(tp['fast'].values()):.0f} to {max(tp['fast'].values()):.0f} million messages a "
        f"second against {min(tp['std'].values()):.0f} to {max(tp['std'].values()):.0f} for the "
        f"reference ({min(ratios):.1f} to {max(ratios):.1f} times)."
        + (
            f" A smaller gain than on the whole market; a likely reason, not measured here, is "
            f"that {mk['books']:,} books spread the reference storage's tree and hash nodes "
            "over far more memory than one book does."
            if max(ratios) < b_ref / b_fast
            else ""
        )
    )
    return out


def _parallel_summary(mk: dict[str, Any], b_fast: float) -> list[str]:
    """H5.4 commentary from the worker sweep."""
    ws = _worker_seconds(mk)
    if not ws:
        return []
    one, read = mk["seconds"]["C++ fast book"], mk["seconds"][READ]
    w, best = _best(mk)
    enough = min(k for k in ws if ws[k] <= best * 1.05)
    top = max(ws)
    gap = best - read
    where = (f"level with reading the file alone ({read:.1f} s)" if abs(gap) <= 0.05 * read
             else f"{gap:.1f} s above reading the file alone ({read:.1f} s)")  # fmt: skip
    waits = {k: mk["workers"][str(k)]["reader_wait_seconds"] for k in (enough, top)}
    out = [
        f"- Books in parallel (H5.4): the whole-market scan falls from {one:.1f} s on one "
        f"thread to {best:.1f} s with {w} workers ({one / best:.1f} times; "
        f"{mk['seconds']['Python book'] / best:.0f} times faster than the Python book), "
        f"{where}. From "
        f"{enough} workers on it stays within 5% of that: more workers cut the routing "
        f"thread's waiting for them ({waits[enough]:.1f} s at {enough}, {waits[top]:.2f} s at "
        f"{top}) but the scan ends no sooner, because decompression on one thread sets the "
        "pace."
    ]
    if 1 in ws and ws[1] > b_fast:
        out.append(
            f"- One worker is not free: the scan then takes {ws[1]:.1f} s, so that worker "
            f"spends longer on the books than the {b_fast:.1f} s they take inline; handing every "
            "message to another thread (copied into a batch, read back on another core) is "
            "the likely cost, not measured separately."
        )
    out.append(
        f"- Load: books are dealt to workers in turn as the Stock Directory lists them; at "
        f"{top} workers the busiest carries {mk['workers'][str(top)]['busiest_worker_vs_even']:.2f}"
        " times an even share of the messages."
    )
    return out


def readme_block(res: dict[str, Any]) -> str:
    fig = plotting.picture_md("reports/figures/cpp.png", "C++ ITCH book against Python")
    mk = res["market"]
    return f"""
Generated by `uv run python -m quant_micro.studies.cpp_study` from `make cpp-check` and
`make cpp-bench` on the Nasdaq ITCH day of 30 Jul 2019 ({mk["machine"]}, Python
{mk["python"]}, one run each; the benchmark takes the median of
{res["bench"]["repetitions"]} repetitions).

{fig}

{_table(res)}

{chr(10).join(_summary(res))}
- Reading caps any speed-up: if a scan takes $T$ and reading alone $T_{{\\text{{read}}}}$, no
  book can make it faster than $T / T_{{\\text{{read}}}}$ times.
- One machine, one day; the timings are wall-clock seconds of single runs and move by a few
  percent between runs.
"""


def run(repo: Path) -> dict[str, Any]:
    res = load(repo)
    plotting.save_light_dark(lambda t: _figure(res, t), repo / "reports/figures/cpp.png")
    inject_file(repo / "README.md", "CPP", readme_block(res))
    return res


if __name__ == "__main__":
    run(Path.cwd())
