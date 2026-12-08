# Microstructure statistics (H2)

Every study runs on either source: `--source itch` (the default, one Nasdaq ITCH day) or
`--source kraken` (the Kraken recording). Both give a `tape.TapeData`; see "Sessions" and
"The Kraken tape" at the end. ADR-0014.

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

## Order-flow imbalance (`ofi.py`)
- `contributions(quotes)`: e_n for each top-of-book change (Cont, Kukanov and Stoikov), zero
  where a side is or was empty.
- `intervals(tape, dt)`: per interval of market hours, OFI, trade imbalance (true signs, hidden
  trades left out), mid change in ticks between the quotes prevailing at the edges, and mean
  depth.
- `ols`, `window_fits`: least squares with classical standard errors, one fit per window with
  its mean depth. `hac_se`, `newey_west_lags`: Newey-West errors for the slope across windows
  (used for the Kraken depth regression, where neighbouring windows move together).
- Checks: e_n for each kind of change worked by hand; interval sums and mid changes on a
  handmade tape; least squares on known data. ADR-0008.

## Microprice (`microprice.py`)
- `states(tape)`: each two-sided top-of-book change in market hours, with mid and spread in
  ticks and imbalance I = Qb / (Qb + Qa).
- `fit_transitions` / `fit`: counts of (state, mid move, next state), symmetrised, give Q, T
  and R; G1 = (1 - Q)^-1 R K, B = (1 - Q)^-1 T, g* = sum of B^k G1 until the terms fall below
  1e-12. Spreads above `n_spread` ticks and moves above one tick are dropped (share kept is
  reported). Raises if a state is never visited or the sum does not converge.
- `future_mid`, `next_change`, `r2`: the targets and the score (share of the realised mid
  change's mean square explained; the mid itself scores 0).
- Checks: two hand-built chains with answers worked by hand; moves that ignore the state give
  g* near 0 and g*(S, 1 - I) = -g*(S, I); a chain that never mixes is refused. ADR-0009.

## Price impact (`impact.py`)
- `merge`, `orders(tape)`: executions with one timestamp and side become one market order with
  the total volume and the mid just before it (ticks); hidden executions are left out.
- `response(orders, lags)`: R(l) as the covariance of the sign with the mid change l orders
  later, with a standard error that treats about N / l windows as independent; refuses lags
  that leave fewer than two pairs.
- `sign_acf`, `by_size`, `power_fit`: the sign autocorrelation, the one-order response in
  volume quantile buckets, and log-log fits for gamma and psi.
- Checks: a sweep merges into one order; alternating signs give R(1) = 1, R(2) = 0,
  C(1) = -1 by hand; a drift with unbalanced signs gives R = 0; a known exponent 0.4 is
  recovered from size buckets. ADR-0010.

## Realised volatility (`volatility.py`)
- `on_grid`, `realised_variance`, `returns_on_grid`: previous-tick sampling on grids shifted
  by step / k, RV averaged over the k grids; refuses a grid that starts before the first
  observation.
- `tsrv(logp, k)`: two-scale RV and the noise bound RV_all / (2 n).
- `hayashi_yoshida`: the sum of r^A_i r^B_j over overlapping intervals, vectorised with sorted
  interval ends and a cumulative sum of B's returns; `hy_correlation` divides by noise-robust
  variances; `lead_lag` shifts B's clock.
- Checks: a noise-free walk has a flat signature; noise inflates RV as worked out by hand and
  two-scale RV removes it; HY equals the realised covariance on a common clock and recovers
  rho = 0.6 from asynchronous data where a fine grid gives under 0.1; the lead-lag profile
  finds a known delay. ADR-0011.

## Intraday patterns (`seasonality.py`)
- `profile(tape, bucket_ns)`: per bucket of market hours (rounded to the grid), the
  time-weighted quoted spread and depth at the best quotes from the quote prevailing at each
  grid point, shares traded and executions, and volatility from mid returns over `ret_ns`
  assigned to the bucket where each return ends.
- `shape(x)`: first and last bucket as multiples of the median of the rest.
- Checks: a quote change inside a bucket splits its time-weight as worked by hand; one return
  lands in the right bucket; trade sums; buckets that do not divide the day are refused.
  ADR-0012.

## Sessions (`tape.TapeData`)
- A tape is split into sessions, stretches over which the book is continuous. Each session
  has a span, the [start, end) part the studies analyse, and `known_until`, after which its
  book is unknown. ITCH: one session, span = market hours, book known all day. Kraken: one
  session per snapshot, span = from the snapshot to the last message before the break,
  clipped to the window, book known to the end of the span.
- `tick` (price units per tick) and `price_scale` (currency per unit) replace the old
  hard-coded ITCH tick.
- Rules every study follows: a trade sees quotes from its own session only, and a later mid
  only while that session's book is known (`signs.prevailing`, `signs.quote_at`); the tick
  rule starts again after a break; OFI intervals are laid out inside each span from its start
  and `e_n` is zero for a session's first quote; microprice transitions, next moves and clock
  horizons stay inside one session; impact pairs orders only within a session and never merges
  fills across one; volatility samples each span on its own grids (`volatility.pieces`,
  `rv_pieces`) and pairs two assets over the intersection of their spans; the hourly profile
  counts only time inside spans.
- Checks: each rule on a handmade two-session tape, worked by hand.

## The Kraken tape (`kraken_tape.py`)
- `replay` reads the raw rows of one pair in written (arrival) order, never sorted by receive
  time, and passes every book message through `KrakenBook`, so each checksum is verified again.
  It keeps a quote row whenever the best bid or ask (price or size) changes, and every trade
  with the taker's side as the true sign. Prices are whole ticks (BTC/USD 0.1, ETH/USD 0.01),
  checked on every level of every message.
- Times are Kraken's exchange timestamps, raised where needed so they never decrease in
  arrival order (count and largest repair kept). A snapshot has no timestamp: its quote takes
  the next timestamped message's.
- A book subscribe acknowledgement (a new connection) or a checksum mismatch makes the book
  untrusted until the next snapshot: updates are skipped and trades dropped, both counted.
- `build` writes `<PAIR>_quotes.parquet`, `_trades.parquet` and `_meta.json` (counts and
  spans) under `data/kraken/tape/<window>/`; `load` returns a `TapeData`. About 25 minutes of
  CPU per pair for the 68-hour window (`make kraken-tape`).
- Checks: a handmade recording with a deep-level update (no quote), a timestamp that steps
  back, a checksum mismatch, a dropped trade, a second snapshot and a new connection; the
  window; off-grid prices refused.

## Multi-level OFI (`kraken_tape` level bins, `ofi.level_intervals`, `ofi.integrated`)
- While replaying, each book event's Cont-Kukanov-Stoikov contribution is computed at each of
  the best 10 levels (the formula applied to the m-th best bid and ask; a missing level
  contributes nothing), and added with the depth at that level into 1-second bins. Bins start
  at each session's span start, the origin of the OFI interval grid, and use the same
  (start, end] rule, so every interval is an exact sum of bins.
- `level_intervals` sums the bins into the grid; `integrated(li, n)` sums the best n levels
  with equal weights and averages their depth, as an `Intervals`, so `window_fits` applies.
- Checks: per-level bins worked by hand; bins summed into a grid by hand; level 1 equals the
  quote-based OFI on every interval (also on the real recording, to 1e-13).

## Microprice on bps states (`microprice.states_bps`, `fit_bps`)
- States: spread in bps cut at quantiles into up to 4 buckets (edges within 5% merged, since a
  one-tick spread is a slightly different number of bps at every price; an edge at the largest
  spread dropped), and 10 imbalance buckets. Mid as 1e4 log(mid).
- R K, the expected move given a move, becomes m(x) = E[move 1{moved} | x] straight from the
  data, so moves of any size are kept. Symmetrising, Q, T and the series are unchanged.
- Checks: equals the tick fit exactly when no move is dropped; a hand chain with moves of 5
  gives g* = (-5, 5) where the tick fit refuses it; edges on known spreads.

## On Kraken, study by study
- Signs: also the share of fills at the best price (`at_touch`), since many fills walk the
  book; spreads shown to three decimals.
- Impact: the response also in bps (`impact.orders(unit="bps")`), because a BTC tick is a
  tiny share of the price.
- Microprice: `microprice.kept_by_move` reports the share of transitions kept with and
  without a mid move; on Kraken almost every move leaves the paper's state space, so the bps
  fit is reported next to it. ADR-0015.
- OFI: multi-level OFI over the best 1, 2, 5 and 10 levels next to the best-level fit.
  ADR-0015.
- Volatility: per 24-hour day from the time covered; two-scale RV per session (sessions with
  at least 100 observations).
- Seasonality: `seasonality.hourly`, by hour of the UTC day, pooled over the days.
