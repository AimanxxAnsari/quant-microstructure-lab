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
  When the best price on a side changes, or a rule says not to quote that side, the order is
  cancelled, and a new one joins the back of the queue at the best price after the latency.
  A fill ends the order and the side rejoins the same way.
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
- Per fill, in bps of the price: the half-spread earned, side (M - P) / P with M the mid just
  before the fill, and the markout at h, side (M_h - P) / P. The gap between them is adverse
  selection. A maker breaks even at a fee per fill equal to the 60 s markout.
- Checks: the three models worked by hand on one hand-built book (exact fills, conservative
  does not, probabilistic does), trading through our price, the inventory limit, the signal
  and the latency.
