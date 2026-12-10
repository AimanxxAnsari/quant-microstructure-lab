# ADR-0021: a C++ ITCH book, held to the Python book

- **Date:** 2026-12-09
- **Status:** accepted

## Context
H5: a limit order book in C++ that matches the Python book. The repo has two books: Kraken's
L2 book (`Decimal` prices, checked by the exchange checksum, a few messages a second) and the
Nasdaq ITCH order-by-order book (integer prices, 282 million messages a day, 138 s in Python
for AAPL and MSFT). Public C++ ITCH books reach 10 to 38 million messages a second with
preallocated pools, open addressing and flat price arrays. g-charan/orderbook-cpp checks a fast
book against a `std::map` reference after every message. David Gross's CppCon 2024 keynote
argues for sorted vectors searched from the best price.

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| Which book | ITCH order-by-order book (chosen) | Speed matters; a real Python baseline | Larger port |
| Which book | Kraken L2 book | Small; exchange checksum | Decimal arithmetic in C++; speed irrelevant at Kraken's rates |
| Matching | Random message streams (hypothesis) in CI, after every message, plus the full day locally (chosen) | Finds orderings nobody wrote a test for; runs without market data | Slower tests; needs Python to drive C++ |
| Matching | Ported fixed tests and the full day | Simple | Only the cases we thought of |
| Integration | Python module via scikit-build-core and pybind11, `scan(backend=...)` (chosen) | Same pattern as quant-pricing-engine; studies and tests use either book | `uv sync` needs a compiler; CI gains a C++ job |
| Integration | Standalone C++ tool writing files | Pure-Python install | Random-stream tests awkward; studies cannot call it |
| Speed | A reference book on standard containers, profile, then one fast storage where the profile points (chosen) | Measured gains; a built-in oracle | Two storages to maintain |
| Speed | Only the fast book | Less code | No oracle, no before-and-after |
| Where to optimise | The whole-market book (chosen after profiling) | Every message reaches a book; book time dominates | Python can check it only in a long run |
| Where to optimise | Faster gzip (libdeflate, zlib-ng) | Reading is most of the two-symbol scan | A new C dependency; not the book |
| Level search | Linear from the best price (chosen) | 40 to 41 s for the whole-market scan | Slow for updates deep in a book |
| Level search | Binary search | Bounded for deep books | 45 s: slower on this data |

## Decision
- The book's rules live once, in `BasicBook<Storage>` (`cpp/include/qml/book.hpp`). It is a
  line-for-line port of `itch.OrderBook`, including how problems are counted and what goes
  on the tape.
- There are two storages:
  - `StdStorage`, the reference: `std::unordered_map` for orders and one `std::map` per side.
  - `FastStorage`: an open-addressing order table with backward-shift deletion, and one
    sorted vector per side with the best price at the back.
- `scan<Storage>` reads the gzipped day with zlib. With no symbols, it builds a book for every
  symbol in the Stock Directory, in both languages.
- `itch.scan(..., backend="python" | "cpp" | "cpp-reference")`. The C++ result comes back as
  the same `OrderBook` objects.
- No LICENSE was added for now (the owner's decision); the code is public but not licensed
  for reuse.

## Consequences
- AAPL and MSFT on the full day: profiling showed reading the file takes 11.4 s of the C++
  scan's 12.0 s, so a faster book could not move that number. The optimisation target became
  the whole market. Results are in the README's H5 section.
- The C++ book raises `DataInputError` on some input the Python book would misread: a side
  other than B or S, a short message passed to `on_message`, or an empty message.
- A C++ toolchain and zlib headers are now needed to install. cmake comes from the dev
  dependencies.
