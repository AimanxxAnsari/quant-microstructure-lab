# Whole-market statistics (H6)

Per-stock, per-day statistics, collected while a book applies a day of ITCH messages.
They're used to test published laws across every Nasdaq stock and the 7 free ITCH days.
ADR-0023.

The collector exists twice: in the Python book (`itch.OrderBook`, the reference) and in the
C++ book (`BasicBook`). The two must agree exactly, as H5's books do.

## What counts
- **Market hours.** A message counts when the book is in market hours as it applies the
  message (`in_market_hours`, set by System Events Q and M).
- **The top.** The best bid and ask with their sizes after each message, the same state the
  tape's quotes record. Prices are Price(4) integers.
- **Two-sided.** Both sides are present and the ask is above the bid. Locked and crossed
  books don't count towards spreads or mids.
- **The tick.** 100 in Price(4) ($0.01). The universe keeps stocks priced at $1 or more, where
  Nasdaq's tick is a cent.

## Quoted spread and tick (H6.1, H6.2)
Each time the top changes during market hours, the state it leaves behind is weighted by how
long it stood: the time since the previous top change, if that change was also in market
hours. The time from the last change to the close is dropped. Over two-sided states, the
collector keeps:

- the time two-sided, $T$;
- the integrals $\int s\,dt$, $\int m\,dt$ and $\int s/m\,dt$, where $s$ is the spread and $m$
  the mid (Price(4) times ns, and ns for the relative spread);
- the time at exactly one tick.

The time-weighted spread is then $\bar s = \frac{1}{T}\int s\,dt$, and the share of time at one
tick is how often the tick binds.

## Market orders and volatility per trade (H6.1, H6.3)
- **A market order** is a run of displayed executions (E, and printable C) in market hours,
  with the same timestamp and the same aggressor sign, as in H2 (ADR-0010). Hidden trades (P)
  are not market orders.
- **Its mid and spread** are those of the top before its first execution. Only orders that
  arrive at a two-sided book count.
- **Volatility per trade** (Wyart et al. 2008) uses the change in mid between consecutive
  counted orders, $\Delta_k = m_k - m_{k-1}$:
  $$\sigma_1 = \sqrt{\overline{\Delta^2}}.$$
  The collector keeps the number of pairs, $\sum \Delta$ and $\sum \Delta^2$.
- **The spread at trades** is $\overline{s_k}$, averaged over the same orders.
- **One-step impact** (H6.3) is $R(1) = \overline{\varepsilon_k\,\Delta_{k+1}}$, where
  $\varepsilon_k$ is the order's sign. It is also kept per order size, in power-of-two buckets
  of shares (bucket $b$ holds $2^b \le Q < 2^{b+1}$), for the square-root law.

## Last traded price (H6.2)
Every print in market hours counts: displayed executions (E and printable C) and hidden
trades (P).

- A **price jump** is a change of the last traded price.
- A one-tick jump is an **alternation** if its direction is opposite to the previous jump (of
  any size), and a **continuation** if it is the same.
- Dayri and Rosenbaum (2015): $\hat\eta = N_c / (2 N_a)$. Values well below one half mark a
  large-tick stock.
- **Three versions are kept** (decided 2026-12-11):
  - every print;
  - displayed executions only;
  - one move per market order, at its last print, so a sweep through several levels counts
    as one move.
- **Why three.** On a first look at 30 Jul 2019, eta from every print came out around 0.8,
  even for stocks at one tick most of the day. Two explanations were tested rather than
  assumed:
  - hidden orders printing at the midpoint, half a tick from both sides, which breaks the
    count of alternations between bid and ask prints;
  - sweeps, which print a run of same-direction moves.
- **Result.** Neither explains much: see the README's H6 section.

## Volume
Market orders in market hours: their count, shares, and dollar value (price times shares).
Hidden shares are counted separately.

## Intraday (H6.4)
The same sums are also kept per 15-minute bucket from 9:30, by ITCH timestamp (ns since
midnight, US Eastern):

- spread time integrals: a state's time goes to the bucket where the state ends;
- market orders, shares and squared mid changes: in the bucket of the later order.

There are 26 buckets, and anything at or after 16:00 goes to the last one.

## Universe (per stock, per day)
- **Price:** time-weighted mid of at least $1.
- **Activity:** at least 500 market orders in market hours.
- **ETFs:** the Stock Directory's ETP flag is kept as a column, so results can be shown with
  and without ETFs.
