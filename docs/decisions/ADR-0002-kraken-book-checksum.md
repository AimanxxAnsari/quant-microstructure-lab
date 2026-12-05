# ADR-0002: the L2 book and Kraken's checksum

- **Date:** 2026-12-01
- **Status:** accepted

## Context
Step H1.2: an order book that can be proved equal to the exchange's, starting with Kraken,
whose WebSocket v2 `book` channel sends a CRC32 checksum of the top 10 levels with every
message.

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| Numbers | `Decimal` from the JSON text, `parse_float=Decimal` (chosen) | Kraken writes numbers at full fixed precision; trailing zeros are part of the checksum string | Slower than floats; converted to floats only for statistics |
| Numbers | Floats | Fast | `0.10000000` becomes `0.1` and the checksum fails |
| Formatting | `format(x, "f")`, point and leading zeros stripped (chosen) | Never exponent notation (`str` prints 0.00000001 as `1E-8`) | None |
| Book | Dict per side, sorted on read (chosen) | Simple and obviously correct; fast enough for depths up to 1,000 | Sorting on every read; a C++ book comes in H5 |
| Depth | Truncate to the subscribed depth after every message (chosen) | Kraken sends no delete for levels that fall out of scope | None |
| Failure | Raise `ChecksumMismatchError` and mark the book unsynced (chosen) | Never trades on or records a wrong book; the caller resubscribes | None |

## Decision
`book.py` (`L2Book`, `Side`), `kraken.py` (`parse`, `checksum`, `KrakenBook`, `iso_ns`);
`scripts/kraken_live_check.py` for a manual check against the live feed.

## Consequences
- Kraken's worked example gives 3310070434, as in their guide.
- Live check (2026-12-01): BTC/USD and ETH/USD, depth 10 for 60 seconds (10,952 messages) and
  depth 100 for 45 seconds (14,349 messages): every checksum matched, no crossed book.
