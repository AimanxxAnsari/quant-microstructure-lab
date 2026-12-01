# quant-microstructure-lab

[![CI](https://github.com/AimanxxAnsari/quant-microstructure-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/AimanxxAnsari/quant-microstructure-lab/actions/workflows/ci.yml)

**Order books recorded, rebuilt and checked against the exchanges, on free data.**

An independent research project on market microstructure. Live order books for BTC and ETH
are recorded from Kraken and Binance's public feeds and rebuilt update by update: every
Kraken update is checked against the exchange's own CRC32 checksum, and Binance's book against
its sequence numbers and fresh snapshots. Gaps are logged, never filled. Equity order books
come from LOBSTER's free Nasdaq sample days. Later parts measure microstructure statistics
(spreads, order-flow imbalance, price impact), test short-horizon prediction honestly after
fees and latency, simulate order flow, and port the book to C++.

## Quickstart

```bash
make install   # uv sync --all-groups
make test
```

Market data are never committed: the recorder and loaders write to `data/` (git-ignored).

## Roadmap

| Part | Topic | Progress |
|---|---|---|
| H1 | Order-book data engineering: Kraken and Binance recorders, book reconstruction checked against checksums and snapshots, LOBSTER loader | In progress: Kraken book verified against the exchange checksum on every live message; Binance book synced with gap detection and matching fresh snapshots level for level ([design](docs/design/books.md)) |
| H2 | Microstructure statistics: spreads, trade signs, order-flow imbalance, microprice, impact, realised vol and the signature plot | Planned |
| H3 | Short-horizon prediction after fees and latency | Planned |
| H4 | Order-flow simulation and optimal execution | Planned |
| H5 | A limit order book in C++, matching the Python book | Planned |
