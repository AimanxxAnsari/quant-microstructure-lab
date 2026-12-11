# Design index

Design docs describe how each component works. Decision records (in
[`../decisions/`](../decisions/)) record why, including the options that were rejected.

## Design docs

| Component | Doc | Part |
|---|---|---|
| Units, timestamps, prices and data rules | [conventions.md](conventions.md) | all |
| Order books: the L2 book, Kraken's checksum, Nasdaq ITCH 5.0 | [books.md](books.md) | H1 |
| Recording: raw storage, the event log, verification while recording, data quality | [recording.md](recording.md) | H1 |
| Order-flow simulation and execution: ITCH order events, passive orders and queue models, markouts, the queue-reactive simulator, executing a large order | [execution.md](execution.md) | H4 |
| Short-horizon prediction: features on a clock grid, walk-forward models, scores, the taker trading test | [prediction.md](prediction.md) | H3 |
| The C++ ITCH book: shared rules over two storages, the whole-market scan, books in parallel, how it is held to the Python book, benchmarks | [cpp_book.md](cpp_book.md) | H5 |
| Microstructure statistics: the tape, trade signs, spreads, order-flow imbalance, microprice, price impact, realised volatility, intraday patterns; sessions and the Kraken tape | [microstructure.md](microstructure.md) | H2 |

## Key decisions and trade-offs

| ADR | Decision | Main trade-off or rejected alternative |
|---|---|---|
| [0001](../decisions/ADR-0001-tooling-and-layout.md) | uv, src layout, strict mypy on the library, ruff, pre-commit, CI on 3.12 and 3.13; market data in a git-ignored `data/`; Kraken and Binance live, LOBSTER for equities | Coinbase as a third live venue rejected for now (more to keep running); the Nasdaq ITCH parser deferred (several GB a day) |
| [0002](../decisions/ADR-0002-kraken-book-checksum.md) | Exact `Decimal` book from Kraken's JSON text, CRC32 checksum of the top 10 levels verified on every message, truncation to the subscribed depth | Floats rejected (trailing zeros are in the checksum); `str()` formatting rejected (exponent notation) |
| [0003](../decisions/ADR-0003-binance-sync.md) | Binance's documented snapshot plus diff sync with loud gaps; checked against fresh snapshots, pausing events so untouched levels must match exactly, inside the depth the sync snapshot reached | Comparing with any snapshot rejected (its id falls inside an event); deeper levels left unverified |
| [0004](../decisions/ADR-0004-recorder.md) | Record every raw message (and Binance snapshots) to 10-minute zstd Parquet files, verify while recording, log every interruption, never fill | Storing book states only rejected (cannot be rechecked); hourly files rejected (a crash loses an hour) |
| [0005](../decisions/ADR-0005-itch-instead-of-lobster.md) | Nasdaq ITCH 5.0 (free full days) instead of LOBSTER, whose free samples are gone; pure-Python streaming parser and an order-by-order book with integrity checks and the closing cross against the official close | LOBSTER trial rejected (not available without qualifying); crypto-only rejected |
| [0006](../decisions/ADR-0006-recording-quality.md) | Re-check recordings offline from the raw messages; correct delays by NTP clock offsets logged every 10 minutes; log recorder start and stop | Trusting the recorder's own log rejected; raw delays rejected (the test Mac was 93 ms behind) |
| [0007](../decisions/ADR-0007-true-signs-and-tape.md) | True trade signs from the resting order; a cached ITCH tape ordered by message sequence; spreads per execution | Timestamp-only ordering rejected (nanosecond ties); hidden trades left out (no usable side) |
| [0008](../decisions/ADR-0008-order-flow-imbalance.md) | Order-flow imbalance from every top-of-book change, fitted per 30-minute window at 1, 10 and 60 s, against trade imbalance and depth | Pooled whole-day fit only rejected (slopes move with depth); classical errors on 13 windows (stated) |
| [0009](../decisions/ADR-0009-microprice.md) | Stoikov's microprice on event-time states (10 imbalance buckets, 1 and 2 tick spreads), fitted on half a day and scored on the other half against the weighted mid | Clock-time sampling rejected (the paper's chain is in event time); standard errors omitted (overlapping samples) |
| [0010](../decisions/ADR-0010-price-impact.md) | Market orders rebuilt from same-time executions; response as a covariance with overlap-aware errors; gamma over lags 1 to 50; one-order impact by size | Executions as the unit rejected (a sweep counts many times); metaorder square-root law not tested (anonymous data) |
| [0011](../decisions/ADR-0011-realised-volatility.md) | Signature plot on mids and trades with shifted-grid averaging, two-scale RV, grid correlations against Hayashi-Yoshida, and a lead-lag profile | Realised kernels not needed (little noise); summing the uneven lead-lag profile rejected (half-widths instead) |
| [0012](../decisions/ADR-0012-intraday-patterns.md) | 15-minute buckets, time-weighted quotes on a 1 s grid, continuous-trading volume, edges against the median | Raw per-quote averages rejected (a quote's weight must follow how long it stood) |
| [0013](../decisions/ADR-0013-kraken-only.md) | Record Kraken only: Binance removed (its terms limit use to personal or internal use) | Keeping the Binance code unpublished rejected |
| [0014](../decisions/ADR-0014-h2-on-kraken.md) | H2 on the Kraken recording: a cached tape in arrival order with exchange times, one session per snapshot, every study on either source | Sorting by receive time and breaking at logged connect events rejected (the wall clock steps back); the microprice's state space kept as in the paper, with its failure on crypto measured |
| [0015](../decisions/ADR-0015-crypto-microprice-and-multilevel-ofi.md) | For crypto books: a microprice on spread buckets in bps with moves of any size, and multi-level OFI from per-level 1-second bins in the tape | A wider tick state space rejected (thin states); storing every level of every event rejected (gigabytes) |
| [0016](../decisions/ADR-0016-short-horizon-prediction.md) | H3 prediction: a 100 ms clock grid of H2 features without look-ahead, least squares, logistic regression and LightGBM, expanding walk-forward with purged targets | Event-time sampling rejected (latency is in ms); shuffled cross-validation rejected (leaks the future); no deep model on this little data |
| [0017](../decisions/ADR-0017-taker-trading-test.md) | H3 trading test: a taker rule after a latency, one trade at a time, fixed thresholds, the break-even fee per side against Nasdaq and Kraken fees | A passive (maker) strategy left for H4 (queue position, adverse selection) |
| [0018](../decisions/ADR-0018-passive-orders-and-queues.md) | H4.1 passive orders: the exact FIFO queue from ITCH order events, conservative and probabilistic queue models as a bracket, a market maker with an inventory limit and the H3 signal, markouts | Our own impact not modelled (orders of negligible size); a single fill model on L2 data rejected |
| [0019](../decisions/ADR-0019-queue-reactive-simulator.md) | H4.2: queue-reactive Model I estimated from one-tick stretches, checked against mid moves, reversals, sign memory, queue sizes and replayed fill probabilities | Hawkes models rejected for now (fragile on this little data); the model's lack of order-flow memory stated as its known gap |
| [0020](../decisions/ADR-0020-executing-a-large-order.md) | H4.3: parent orders at once, on Almgren-Chriss schedules and passively, in the replay (no own impact) and the simulator (own impact), compared with TWAP in pairs | Unpaired means rejected (the market's noise hides differences of a bp); larger sizes left out (need deeper levels) |
| [0021](../decisions/ADR-0021-cpp-itch-book.md) | H5: the ITCH book in C++ behind `scan(backend=...)`, one set of rules over a reference storage (std containers) and a fast one (open addressing, sorted level vectors), held to Python by random streams after every message and by the full day | Porting the Kraken L2 book rejected (speed irrelevant); faster gzip rejected as the target once the whole market showed the book's own cost; binary level search rejected (slower on this data) |
| [0022](../decisions/ADR-0022-books-in-parallel.md) | H5.4: books on worker threads (each book owned by one), routing and decompression on threads of their own, errors checked before routing so they keep file order | Faster single-thread gzip libraries rejected (slower than Apple's zlib on this machine); rapidgzip deferred; a zstd or raw copy of the day rejected (Nasdaq's file stays the input) |
