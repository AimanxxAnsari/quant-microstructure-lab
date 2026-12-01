# quant-microstructure-lab

[![CI](https://github.com/AimanxxAnsari/quant-microstructure-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/AimanxxAnsari/quant-microstructure-lab/actions/workflows/ci.yml)

**Order books recorded, rebuilt and checked against the exchanges, on free data.**

An independent research project on market microstructure. Live order books for BTC and ETH
are recorded from Kraken and Binance's public feeds and rebuilt update by update: every
Kraken update is checked against the exchange's own CRC32 checksum, and Binance's book against
its sequence numbers and fresh snapshots. Gaps are logged, never filled. Equity order books
are rebuilt order by order from Nasdaq's raw TotalView-ITCH 5.0 feed. Later parts measure microstructure statistics
(spreads, order-flow imbalance, price impact), test short-horizon prediction honestly after
fees and latency, simulate order flow, and port the book to C++.

## Quickstart

```bash
make install   # uv sync --all-groups
make test
```

Market data are never committed: the recorder and loaders write to `data/` (git-ignored).

## Recording

```bash
make record   # Kraken and Binance books and trades, BTC and ETH; Ctrl-C to stop
```

Every message is stored raw (about 1 GB a day), so books can be rebuilt and checked again
later. While recording, every Kraken book update is checked against the exchange's checksum
and each Binance book against a fresh snapshot every 10 minutes; every disconnect, gap and
resync goes to an event log, and nothing is filled in ([design](docs/design/recording.md)).

## Data quality

<!-- QUALITY:START -->
Results appear here after the first multi-day recording (`make record`, then `make quality`).
<!-- QUALITY:END -->

## Roadmap

| Part | Topic | Progress |
|---|---|---|
| H1 | Order-book data engineering: Kraken and Binance recorders, book reconstruction checked against checksums and snapshots, a Nasdaq ITCH 5.0 parser | In progress: Kraken book verified against the exchange checksum on every live message; Binance book synced with gap detection and matching fresh snapshots level for level; a recorder that verifies while it records; Nasdaq ITCH books for AAPL and MSFT with no integrity failures over a full day and closing crosses equal to the official closes ([design](docs/design/books.md)) |
| H2 | Microstructure statistics: spreads, trade signs, order-flow imbalance, microprice, impact, realised vol and the signature plot | Planned |
| H3 | Short-horizon prediction after fees and latency | Planned |
| H4 | Order-flow simulation and optimal execution | Planned |
| H5 | A limit order book in C++, matching the Python book | Planned |
