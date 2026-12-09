# Order-flow simulation and execution (H4)

H4 asks whether a trader can earn the spread instead of paying it (H4.1, passive market
making), then builds an order-flow simulator (H4.2) and studies the execution of a large
order (H4.3). Both sources run through the same code. ADR-0018.

## Order events on ITCH (`itch.Tape.orders`, `tape.load_orders`)
- Every change to a displayed order, in message order: adds, executions (printable or not),
  cancels, deletes, and a replace as the cancel of the old order and the add of the new one
  (so the new order goes to the back of the queue, as on Nasdaq).
- Check on the real day: level sizes rebuilt from these events alone match the best bid and
  ask sizes of every quote row (523,677 for AAPL, 554,840 for MSFT, no mismatch).

## Passive orders (`passive.py`)
- The strategy rests one order of negligible size at the best bid and one at the best ask.
  When a better price appears on its side, or a rule says not to quote that side, the order
  is cancelled, and a new one joins the back of the queue at the best price after the
  latency. When the recorded best moves to a worse price, everyone else at ours has gone and
  ours (which the recording does not contain) is alone at the best: it stays, and fills at the
  next trade or resting order on the other side that reaches its price. A fill ends the order
  and the side rejoins the same way.
- The first version cancelled on any change of the best, including when ours was left alone;
  it missed exactly the fills that come when a level is wiped out, the worst ones, and made
  the strategy look better than it is (fills about a third of the corrected count, 1 s
  markouts 0.1 to 0.2 bps less negative). Corrected on 2026-12-09; ADR-0018 records it.
- Rules: an inventory limit (no bid when long the limit, no ask when short it) and,
  optionally, a signal (the H3 out-of-sample prediction): no ask when the predicted move is
  above a threshold, no bid when below minus it.
- Events are replayed in message order (trades first, then order events, then the quote they
  leave, within one message); nothing rests across a session break. Our orders are too small
  to move the book, which is replayed as recorded: our own impact is not modelled.

### Queue models
- `Exact` (ITCH): the orders resting at our price when we join are ahead; their executions and
  cancels shrink the queue. We fill when an order that joined after us executes (we were
  first), or a resting order on our side executes at a worse price (traded through us).
- `Conservative` (totals per price): only trades at our price shrink the queue ahead; every
  other decrease of the level is a cancel behind us; the queue ahead never exceeds the level.
  We fill when a trade at our price is larger than the queue ahead, or trades through us.
- `Probabilistic`: as above, but a decrease the trades do not explain is split between ahead
  and behind in proportion to ahead^2 and behind^2 (hftbacktest's power model).
- Trades are matched to level decreases in message order: a trade's size waits for the level's
  next update, which removes it first.

### Measures (`passive.markouts`)
- Per fill, in bps of the price: half the spread our order quoted, side (M - P) / P with M
  the mid between our price and the other side's best just before the fill (our order may be
  better than the recorded best), and the markout at h, side (M_h - P) / P against the
  recorded mid. The gap between them is adverse
  selection. A maker breaks even at a fee per fill equal to the 60 s markout.
- Checks: the three models worked by hand on one hand-built book (exact fills, conservative
  does not, probabilistic does), trading through our price, the inventory limit, the signal
  and the latency.

## Queue-reactive simulator (`qr.py`, `studies/qr_study.py`)
- Huang, Lehalle and Rosenbaum (2015), Model I: best-queue sizes in units of the average event
  size (AES), q = ceil(size / AES); limit orders, cancels and market orders on each side at
  rates that depend on that queue's size only (sizes from 30 units up share one rate). When a
  queue empties the mid moves a tick with probability theta and both queues restart from sizes
  seen after moves in the data; otherwise the level refills with a size seen after refills.
- Estimation from the one-tick stretches of a tape of totals per price: between consecutive
  quote rows a rise of a best queue at the same price is a limit order, a fall is a market
  order as far as trades at that price explain it and a cancel for the rest; a queue that
  empties as its price retreats is a depletion (market if trades covered it). Rates are
  counts over time spent at each size, pooled over bid and ask. Theta and restart sizes come
  from the next one-tick row after each depletion.
- Simulation (Gillespie, seeded) for as long as the data spent at one tick. Fill probability
  for an order joining the back of the bid queue: market orders take the front, cancels hit
  ahead of us with probability ahead / (ahead + behind), our order keeps the level alive, and
  the order fails if the ask empties and the mid moves up.
- Checks: events classified and rates computed by hand on a small tape; the fill probability
  against an exact answer ((1/2)^(a+1) when each side only has market orders at equal rates);
  reversals near one half and reproducible runs for a symmetric memoryless chain.

## Executing a large order (`execution.py`, `studies/execution_study.py`)
- Parent orders buy or sell over 10 minutes in 10 slices, starting every 15 minutes inside each
  session. Cost is the shortfall against the starting mid in bps.
- `schedule(n, kappa_t)`: Almgren and Chriss's holdings X sinh(kappa (T - t)) / sinh(kappa T)
  cut into n slices; kappa T = 0 is TWAP.
- Replay: `taker_cost` buys at the ask (sells at the bid) prevailing at each slice's start,
  weighted by the schedule; children are assumed no larger than the best queue, and our
  orders cannot move the recorded book, so the replay prices spread and timing, not impact.
  `passive_slices` (via `SliceEngine`, an extension of the passive replay engine) rests one
  child through each slice with a queue model, rejoining when a better price appears, and
  crosses at the slice's end if unfilled.
- Simulator: `simulate_parent` runs the queue-reactive chain with our orders in it. A market
  order takes units from the ask, walking up as levels empty under the model's theta rule; a
  passive child joins the back of the bid queue, counts towards its size for the event rates,
  fills unit by unit as sells reach it, and rejoins the new best if the mid moves up; each
  parent starts after a minute of market time.
- Comparison: every strategy runs on the same parents (replay) or the same random stream
  (simulator), and is reported against TWAP as a paired difference with its standard error;
  the simulated mid wanders by about 17 ticks over 10 minutes, so unpaired means would hide
  differences of a basis point.
- Checks: the schedule against its closed form; taker cost and passive slices by hand; buying
  through a simulated book with an exact answer; seeded runs reproduce; a larger order costs
  more.
