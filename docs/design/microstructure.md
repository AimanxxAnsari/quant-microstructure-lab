# Microstructure statistics (H2)

## The tape (`itch.Tape`, `tape.py`)
- With `scan(..., tape=True)` each order book records, in message order: quotes (sequence,
  time, best bid and size, best ask and size) whenever the top of the book changes, and trades
  (sequence, time, price, shares, true sign, hidden flag).
- True sign: an execution of a resting buy order is seller-initiated (-1), of a resting sell
  buyer-initiated (+1). Printable `C` executions use their execution price. Hidden-order
  trades (`P`) are recorded with sign 0. Crosses and non-printable executions are left out.
- `extract` writes `<SYMBOL>_quotes.parquet`, `<SYMBOL>_trades.parquet` and `hours.json`
  (market hours from System Events) under `data/itch/tape/<day>/`; `load` reads them back.

## Trade signs and spreads (`signs.py`)
- `prevailing(tape, lag_ns)`: the quote before each trade by message order, or the last quote
  at least `lag_ns` older.
- Rules: `tick_rule`, `quote_rule`, `lee_ready`; `accuracy` against the true sign (share
  decided, share right).
- `quoted_spread_bps` (time-weighted over market hours, two-sided books only); `spreads_bps`
  (effective, share-weighted effective, and realised spread and impact with naive standard
  errors at each horizon).
- Checks: a synthetic ITCH day (true signs, the quote before each trade), the rules on known
  cases, spreads with known answers. ADR-0007.
