# ADR-0023: whole-market laws on the free ITCH days

- **Date:** 2026-12-11
- **Status:** accepted

## Context
H1 to H5 studied two stocks on one Nasdaq day. After H5, a whole market day takes about 13 s in
C++. Nasdaq publishes 7 free full ITCH days: Jan, Mar, Jul, Aug, Oct and Dec 2019, and Jan
2020. H6 uses them to test published cross-sectional laws:

- the spread against volatility per trade (Wyart, Bouchaud, Kockelkoren, Potters and
  Vettorazzo 2008);
- tick size (Eisler, Bouchaud and Kockelkoren; Dayri and Rosenbaum 2015);
- the impact of one market order against its size (Lillo, Farmer and Mantegna 2003);
- intraday patterns.

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| Next part | Whole-market laws (chosen) | New ground (two stocks so far); uses H5 directly; out-of-sample across days | Seven days, one exchange |
| Next part | Hawkes order flow; Avellaneda-Stoikov market making; parallel gzip | Fill H4's gaps; or a speed-up | Rejected for now |
| Where statistics are computed | In the C++ scan, with the same collector in the Python book (chosen) | 13 s a day; held equal after every message | Two implementations to keep equal |
| Where statistics are computed | Per-stock tapes and the H2 Python code | Reuse | Tens of GB, hours a day |
| Universe | \$1 or more, at least 500 market orders, ETPs flagged (chosen) | Stable per-stock estimates; ETPs shown in and out | Excludes thin and penny stocks |
| Fit | OLS in logs as the headline, plus Theil-Sen (chosen) | Comparable with the papers; a check on outliers | Theil-Sen samples 400,000 pairs at random (seeded) |
| Intervals | Resample whole stocks, all their days together (chosen) | Honest about repeated stocks: a test shows day-level resampling is about sqrt(7) too narrow | Slower |
| Days | Pooled headline plus a per-day table and a stability rule (chosen) | Shows whether a law holds across a year | The rule was agreed after a first look at the per-day point slopes |
| Eta | Every print, displayed trades only, and one move per market order (chosen) | Tests two explanations of a high eta instead of assuming one | Three numbers to explain |
| Impact | Single-order master curve, in sigma_1 against size over the average order (chosen) | Possible with anonymous data | The metaorder square-root law needs trader identities (as in ADR-0010) |
| Downloads | Length the server reports, gzip's CRC, a .ok marker, a committed SHA-256 list (chosen) | Nasdaq's md5 files now return 404; a file still downloading is never read | The SHA-256 list is ours, not Nasdaq's |

## Decision
- `book_stats.py` holds the Python reference statistics, and `cpp/include/qml/stats.hpp` the
  C++ port. Both are built with `-ffp-contract=off`, so their doubles match bit for bit.
- `scan(..., stats=True)` turns the collector on in both languages.
- `cross_section.py` builds a table per day (`make itch-days h6-tables`).
- `laws.py` holds the fitting maths.
- `studies/laws_study.py` produces the report (`make laws`).

## Consequences
- The results, including the days that fail the stability rule and the eta level that stays
  unexplained, are in the README's H6 section.
- The per-stock tables come from Nasdaq's data and stay in `data/`. Only statistics across
  stocks are published.
