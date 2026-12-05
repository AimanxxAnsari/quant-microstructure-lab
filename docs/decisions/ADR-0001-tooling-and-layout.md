# ADR-0001: tooling, layout and data sources

- **Date:** 2026-12-01
- **Status:** accepted; amended by [ADR-0013](ADR-0013-kraken-only.md): Binance removed

## Context
Track H starts a new repository for market microstructure research on free data. It follows
the conventions of quant-pricing-engine so the two read the same way.

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| Tooling | uv, src layout, ruff, strict mypy on the library, pre-commit, CI on 3.12 and 3.13 (chosen) | Same as the pricing engine; reproducible from a lockfile | None significant |
| Live data | Kraken and Binance, BTC and ETH (chosen) | Kraken sends a CRC32 checksum of the top 10 levels with every update (exact verification); Binance is the busiest venue and teaches snapshot-plus-diff syncing | Two protocols to maintain |
| Live data | Add Coinbase Advanced Trade | A third sync style (sequence numbers) | More to keep running; deferred |
| Equities | LOBSTER free sample days (chosen) | Message and book files for 5 Nasdaq stocks; the book file checks a replay | Sample days only |
| Equities | Nasdaq TotalView-ITCH 5.0 parser | The raw feed, full depth | Several GB per day; deferred to a later step |
| Storage | Git-ignored `data/`, compressed Parquet (chosen) | Vendor data never committed; columnar and compact | Readers record their own data |
| Recording | A long-running recorder started by hand (`make record`), reconnecting and logging gaps (chosen) | Days of data with every gap visible | Needs the machine left on |
| Recording | A scheduled launchd job | More data | A background process the user did not start |

## Decision
Package `quant_micro`; exceptions in `errors.py` (`SequenceGapError`,
`ChecksumMismatchError`); the engine's `plotting.py` style; the engine's hygiene check.

## Consequences
- Every later study states its data window; results from live data reproduce from a reader's
  own recordings, not from committed files.
