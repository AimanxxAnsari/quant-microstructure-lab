"""The two data sources the H2 studies run on, and the Kraken tape build:

    uv run python -m quant_micro.studies.sources [--symbol BTC/USD]   (or make kraken-tape)

* ``itch``: one Nasdaq ITCH day (AAPL, MSFT), market hours, a free Nasdaq download.
* ``kraken``: the Kraken recording (BTC/USD, ETH/USD), over a fixed window so a published
  result does not move while the recorder keeps running: the window of the data-quality
  study. The tape replays every raw message (about an hour in Python per symbol), once.
"""

from __future__ import annotations

import argparse
import datetime as dt
from dataclasses import dataclass
from pathlib import Path

from quant_micro import kraken_tape, tape
from quant_micro.tape import TapeData

REPO = Path(__file__).resolve().parents[3]
ITCH_DAY = "07302019"
KRAKEN_START = "2026-12-01T22:04"
KRAKEN_END = "2026-12-04T18:00"
KRAKEN_SYMBOLS = ("BTC/USD", "ETH/USD")


def utc_ns(text: str) -> int:
    """'2026-12-04T18:00' (UTC) as ns since the epoch."""
    t = dt.datetime.fromisoformat(text).replace(tzinfo=dt.UTC)
    return int(t.timestamp()) * 1_000_000_000


@dataclass(frozen=True)
class Source:
    key: str  # "itch" or "kraken"
    symbols: tuple[str, ...]
    window: str  # for the README
    size_unit: str  # what trade and depth sizes count

    def tape_dir(self, repo: Path) -> Path:
        if self.key == "itch":
            return repo / "data" / "itch" / "tape" / ITCH_DAY
        tag = f"{KRAKEN_START}-{KRAKEN_END}".replace(":", "").replace("-", "")
        return repo / "data" / "kraken" / "tape" / tag

    def load(self, repo: Path, symbol: str) -> TapeData:
        if self.key == "itch":
            tape.extract(repo / "data" / "itch" / f"{ITCH_DAY}.NASDAQ_ITCH50.gz", self.symbols,
                         self.tape_dir(repo))  # fmt: skip
            return tape.load(self.tape_dir(repo), symbol)
        missing = [s for s in self.symbols if not self._built(repo, s)]
        if missing:
            raise FileNotFoundError(f"no Kraken tape for {', '.join(missing)}: run "
                                    "make kraken-tape first")  # fmt: skip
        return kraken_tape.load(self.tape_dir(repo), symbol)

    def _built(self, repo: Path, symbol: str) -> bool:
        stem = kraken_tape.file_stem(symbol)
        return (self.tape_dir(repo) / f"{stem}_meta.json").exists()


ITCH = Source("itch", ("AAPL", "MSFT"), "2019-07-30", "shares")
KRAKEN = Source("kraken", KRAKEN_SYMBOLS, f"{KRAKEN_START} to {KRAKEN_END} UTC", "coins")
SOURCES = {"itch": ITCH, "kraken": KRAKEN}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Build the cached Kraken tape.")
    ap.add_argument("--data", type=Path, default=REPO / "data" / "raw")
    ap.add_argument("--symbol", choices=KRAKEN_SYMBOLS, help="one symbol (default: both)")
    args = ap.parse_args(argv)
    out = KRAKEN.tape_dir(REPO)
    for sym in [args.symbol] if args.symbol else KRAKEN_SYMBOLS:
        st = kraken_tape.build(args.data, sym, utc_ns(KRAKEN_START), utc_ns(KRAKEN_END), out)
        print(f"{sym}: {st.book_messages:,} book messages ({st.mismatched} mismatched), "
              f"{st.trades:,} trades ({st.dropped_trades} dropped), "
              f"{len(st.spans)} sessions -> {out}")  # fmt: skip


if __name__ == "__main__":
    main()
