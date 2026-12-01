# Design index

Design docs describe how each component works. Decision records (in
[`../decisions/`](../decisions/)) record why, including the options that were rejected.

## Design docs

| Component | Doc | Part |
|---|---|---|
| Units, timestamps, prices and data rules | [conventions.md](conventions.md) | all |
| Order books: the L2 book and Kraken's checksum | [books.md](books.md) | H1 |

## Key decisions and trade-offs

| ADR | Decision | Main trade-off or rejected alternative |
|---|---|---|
| [0001](../decisions/ADR-0001-tooling-and-layout.md) | uv, src layout, strict mypy on the library, ruff, pre-commit, CI on 3.12 and 3.13; market data in a git-ignored `data/`; Kraken and Binance live, LOBSTER for equities | Coinbase as a third live venue rejected for now (more to keep running); the Nasdaq ITCH parser deferred (several GB a day) |
| [0002](../decisions/ADR-0002-kraken-book-checksum.md) | Exact `Decimal` book from Kraken's JSON text, CRC32 checksum of the top 10 levels verified on every message, truncation to the subscribed depth | Floats rejected (trailing zeros are in the checksum); `str()` formatting rejected (exponent notation) |
