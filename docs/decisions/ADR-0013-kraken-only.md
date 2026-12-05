# ADR-0013: record Kraken only

- **Date:** 2026-12-05
- **Status:** accepted

## Context
A check of every source against its terms. Binance's terms license its materials for
non-commercial personal or internal business use and restrict publishing them; this repo
published statistics from the Binance recording. Kraken asks for permission only for
non-personal commercial use of its public market data, and this project is non-commercial.
The Nasdaq ITCH sample day is published by Nasdaq for anyone to download, and only aggregate
statistics are shown here.

## Options considered
| Option | For | Against |
|---|---|---|
| Remove Binance: code, tests, published statistics and recordings; keep Kraken (chosen) | No use of a source whose terms restrict publication | The Binance sync work leaves the repo (it stays in the private archive of the history) |
| Keep the Binance code, publish nothing from it | Shows the technique | Still records a restricted source |
| Keep as is | Two venues | Publishes statistics from a source that restricts it |

## Decision
`binance.py`, `scripts/binance_live_check.py`, `tests/test_binance.py` removed; the recorder,
the quality module and the quality study cover Kraken only; Binance lines removed from the
local event logs and the Binance recordings deleted; README and design docs updated.

## Consequences
- H1 is the Kraken checksum work, the recorder and its quality study, and the ITCH parser.
- The planned rerun of H2 on crypto data uses Kraken only.
