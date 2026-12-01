# Order books

## L2 book (`book.py`)
- `L2Book`: per side, price to total size, both `Decimal`. `apply(side, price, size)` sets a
  level (size 0 deletes); `top(side, n)` returns bids high to low and asks low to high;
  `truncate(depth)` keeps the best levels; `crossed()` flags a best bid at or above the best
  ask. Non-Decimal or non-positive prices raise `DataInputError`.

## Kraken (`kraken.py`)
- `parse(raw)`: a v2 `book` snapshot or update as `BookMessage` (kind, symbol, bids, asks,
  checksum, exchange time in ns), or None for other messages. Numbers must come in as
  `Decimal`.
- `checksum(book)`: CRC32 over the top 10 asks (low to high) then bids (high to low), each
  price and size as fixed-point digits without the point or leading zeros.
- `KrakenBook`: applies a snapshot (clearing first) or an update, truncates to the subscribed
  depth, and compares checksums; a mismatch raises `ChecksumMismatchError` and unsyncs the
  book, and an update before a snapshot raises `DataInputError`.
- Checks: Kraken's worked example (3310070434); trailing zeros and exponent formatting;
  deletes and truncation; loud failures. Live: `scripts/kraken_live_check.py`. ADR-0002.
