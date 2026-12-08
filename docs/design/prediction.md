# Short-horizon prediction (H3)

The question: can the H2 statistics predict the mid's next move, and does that pay after the
spread, fees and latency? Both sources (the ITCH day and the Kraken window) go through the
same code. ADR-0016.

## Features and targets (`features.py`)
- Rows are times on a 100 ms grid inside each session's span, starting 10 s after the span
  starts so every look-back window fits inside it.
- Features at t, from data at or before t only: `spread_bps`; `imbalance` = Qb / (Qb + Qa) -
  1/2; `ofi_<w>` (best-quote OFI, `ofi.contributions`), `flow_<w>` (signed traded size, true
  signs; hidden ITCH trades count zero) and `ret_<w>` (the mid's move in bps) over (t - w, t]
  for w = 1 s and 10 s; on Kraken `deep_ofi_<w>`, OFI of levels 2 to 10 from the 1-second
  bins that closed within (t - w, t], so the newest second may be missing but nothing after t
  enters.
- Targets: the mid's change from t to t + h in bps (mid as 1e4 log(mid)) for h = 0.1, 1, 10
  and 60 s; NaN past the point where the session's book is known.
- Checks: features and targets worked by hand on a two-session tape; deeper-level OFI from
  closed bins only; changing every quote and trade after t leaves every feature at t alone.

## Models (`predict.py`)
- Walk-forward: rows cut into equal blocks of time (6 on the ITCH day, 8 on Kraken); each block
  after the first is predicted by models fitted on all blocks before it. Training rows whose
  target t + h reaches the test block are purged.
- Features standardised with the training rows' means and deviations.
- `ols` (least squares, the move in bps), `logit` (logistic regression for up against down
  on rows where the mid moved, Newton's method with a tiny ridge; prediction P(up) - 1/2),
  `gbm` (LightGBM, 200 rounds, 15 leaves, at least 200 rows a leaf, seeded, single thread,
  deterministic, so it reproduces exactly).
- Scores: R-squared against predicting no move, 1 - sum (y - yhat)^2 / sum y^2; hit rate on
  rows where the mid moved and the model called a direction; correlation.
- Out-of-sample predictions are cached in `data/h3/<source>/` for the trading test.
- Checks: purged folds by hand; least squares and logistic regression recovering known
  coefficients; scores by hand; LightGBM identical on two runs.

## Trading test (`backtest.py`, `studies/trading_study.py`)
- `taker_trades`: at a signal time t with |prediction| above a threshold, cross the spread at
  the quote prevailing t + latency (buy at the ask or sell at the bid) and cross back at the
  quote prevailing h later. Trades never overlap; a trade whose entry or exit lies past the
  session's known book is skipped.
- Per round trip, in bps of the mid at entry: the mid's move in the trade's favour (the edge
  before the spread) and the gross result after paying the spread both ways. Fees are a share
  of the price per side, so the break-even fee per side is half the mean gross.
- Grid: least squares and LightGBM, holding 1 s and 10 s (the horizon each was trained for),
  latency 0, 10, 50, 100, 250 and 1000 ms, thresholds 0 to 5 bps fixed in advance. A threshold
  counts as the best only with at least 100 trades, and the best is picked after the fact.
- Fees compared: Nasdaq's taker fee in 2019 ($0.003 a share, the access-fee cap then) and
  Kraken Pro's spot taker fees (80, 25 and 9 bps a side at three tiers, read from
  kraken.com/pro/fees in December 2026).
- Checks: round trips worked by hand (entry and exit prices, the spread, non-overlap, a trade
  skipped past the known book, latency moving the entry); a fee per share in bps.
