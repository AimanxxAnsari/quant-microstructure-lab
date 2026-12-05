# ADR-0005: Nasdaq ITCH 5.0 instead of LOBSTER for equity books

- **Date:** 2026-12-01
- **Status:** accepted (supersedes the LOBSTER plan in ADR-0001)

## Context
Step H1.5 planned to load LOBSTER's free Nasdaq sample days and replay them against
LOBSTER's own book files. On 2026-12-01 LOBSTER no longer offered public samples: only trial
accounts (academic conference attendees, academic staff, owners of the book *Trades, Quotes
and Prices*). Nasdaq still publishes full TotalView-ITCH 5.0 days for free.

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| Data | Nasdaq ITCH 5.0, one full day, parsed for chosen stocks (chosen) | The raw feed LOBSTER is built from; free; full depth, order by order | About 3.7 GB per day; no book file to replay against |
| Data | LOBSTER through a trial account | A book file for an exact replay check | Not available without qualifying for a trial |
| Data | Crypto only in H1 | No large download | No equity book |
| Parser | Pure Python, large chunks, skip other stocks by their locate code (chosen) | Simple, testable; 2 million messages a second here | A full day takes over 2 minutes |
| Prices | Integers in Price(4) units (chosen) | Exact, fast | Divide by 10,000 to display |
| Checks | Referential integrity, no negative sizes, no crossed book in market hours, spec lengths, and the closing cross against the official close (chosen) | Without a book file, these are what can be checked; the close is an outside known answer | None |

## Decision
`itch.py` (`messages`, `OrderBook`, `scan`); `scripts/itch_check.py` writes
`reports/itch_check.json` (statistics only; the ITCH file stays in `data/`).

## Consequences
- 30 July 2019 (3,662,140,094 bytes, gzip CRC verified; Nasdaq's md5 file is listed but the
  server does not serve it): 282,229,684 messages in 139 s. AAPL (1,316,316 messages) and MSFT
  (1,211,895): no order referenced but missing, no size below zero, no crossed book in market
  hours, no order left at the end of the day.
- Closing crosses 208.78 (AAPL) and 140.35 (MSFT) equal the official closes for that day (for
  a Nasdaq-listed stock the official close is the closing cross price).
