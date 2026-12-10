# The C++ ITCH book (H5)

A C++20 port of the Nasdaq ITCH 5.0 order-by-order book in `itch.py`, built into the Python
package as `quant_micro._cpp` and held to the Python book message by message. ADR-0021.

## Layout
- `cpp/include/qml/itch.hpp`: message lengths from the specification, big-endian reads,
  the length check (same wording as Python's).
- `cpp/include/qml/storage.hpp`: where a book keeps orders and levels. `StdStorage` is the
  reference: `std::unordered_map` of orders, one `std::map` per side, best price first.
- `cpp/include/qml/fast_storage.hpp`: `FastStorage`, the same interface, chosen after
  profiling the whole-market scan (tree walks and node allocations in the reference storage
  took most of the book's time). Orders sit in one open-addressing table (linear probing,
  Fibonacci hashing because references arrive in sequence, load at most one half,
  backward-shift deletion so there are no tombstones). Each side's levels are a sorted vector
  with the best price at the back, searched from the back: most updates are a few levels from
  the top. A binary search instead made the whole-market scan slower (45 s against 40 to
  41 s).
- `cpp/include/qml/book.hpp`: `BasicBook<Storage>`, the book's rules, written once. A line
  for line port of `itch.OrderBook`: the same problems counted the same way (unknown orders,
  shares clamped to what the order has, duplicate adds), crossed books counted only after an
  add during market hours, and the same tape (quotes, trades with the true sign, order
  events). `ReferenceBook = BasicBook<StdStorage>`, `FastBook = BasicBook<FastStorage>`.
- `cpp/src/scan.cpp`: `scan<Storage>(path, symbols, tape)` reads the gzipped day with zlib in
  16 MB chunks, maps stock locates from the Stock Directory, sets market hours from System
  Events and feeds the chosen symbols' messages to their books. With no symbols it builds a
  book for every symbol in the Stock Directory (named without padding, in directory order; a
  book listed after the open starts in market hours), as `itch.scan(path, ())` now does too.
  `count_messages(path)` only decompresses and frames, the floor under any scan.
- `cpp/include/qml/workers.hpp` and the parallel half of `scan.cpp` (H5.4, ADR-0022). The
  scan takes `workers`: with 0 it runs on the calling thread; with n it uses n + 2 threads.
  - A decompression thread hands over 16 MB pieces cut on message boundaries, four in flight.
  - A routing thread keeps the Stock Directory and market hours. It runs every check that can
    raise (`BasicBook::validate`), so errors come in file order. It then copies each message,
    tagged with its book, into that book's worker batch.
  - n workers each own the books dealt to them in turn as they are listed, and apply their
    batches in order. Q and M go to every worker in order, and a worker sets a book's
    market-hours flag before each message. This is exact because every book's flag always
    equals the market's state.
  - Eight 256 KB batches per worker circulate. A slow worker makes the router wait, so memory
    stays bounded.
  - Decompression errors reach the router only after every earlier piece has been routed.
  - Every thread is joined, also when the router raises.
- `cpp/bindings/module.cpp`: pybind11. `ReferenceBook`, `FastBook`, `scan_reference` and
  `scan_fast` for Python; `DataInputError` becomes `quant_micro.errors.DataInputError`; tapes
  come back as int64 numpy arrays.
- `itch.scan(..., backend="cpp")` (fast storage) or `backend="cpp-reference"` converts the
  C++ result to the same `OrderBook` and `Tape` objects (`itch.from_cpp`), so the studies
  never see which book ran.

## How the two books are held together
- `tests/test_cpp_book.py`: hypothesis draws random streams of up to 120 messages over 12
  order references and 6 prices (including 0), with every order message type, hidden trades,
  crosses, an ignored message type, and market hours switching on and off. After every
  message all three books (Python, C++ reference, C++ fast) must hold the same orders,
  levels, best prices, counters and crosses; at the end, the same tape. Whole-file scans
  (two symbols with the tape, and the whole market) are compared the same way, and bad
  files must raise the same error with the same message. Seeds are fixed
  (`derandomize=True`). A planted bug (counting a crossed book with `>` instead of `>=`)
  fails both tests.
- `cpp/tests/`: GoogleTest known answers for the book and the scan, typed over both
  storages, and a seeded stress test of the fast storage against the reference over 400,000
  random operations on 20,001 references (so the order table grows and probe chains get long;
  a planted bug in the backward shift fails it at step 11,529). Run in CI under gcc and clang
  with `-Werror`, and under AddressSanitizer and UndefinedBehaviorSanitizer.
- `cpp/tests/test_parallel.cpp`: a seeded file with 41 symbols, market hours opening and
  closing mid-file and a symbol listed after the open. It is scanned at 0, 1, 2, 3, 7 and 64
  workers, and every book and tape must equal the one-thread scan. A bad side deep in the file
  must give the one-thread error at any worker count, and a truncated file must fail without
  hanging. CI also runs all C++ tests under ThreadSanitizer, and a race planted on purpose
  was reported at once.
- `scripts/cpp_check.py`: the full 30 Jul 2019 day through all three books, for AAPL and
  MSFT (every tape row compared; `reports/cpp_check.json`) and for the whole market (every
  book's end-of-day state compared, also for the fast book on 1 to 10 workers;
  `reports/cpp_check_market.json`), every stage timed.

## Benchmarks
- `benchmarks/scan_day.cpp` (`qml_scan_day FILE reference|fast|read [WORKERS]`): a
  whole-market scan in C++ alone, for profiling with `sample` or `perf` (build it with
  `RelWithDebInfo`). With workers, it also prints the router's time, its time waiting on
  workers, and the busiest worker's share.
- `benchmarks/cpp_bench.cpp` (Google Benchmark, `make cpp-bench`): the book alone on one
  million in-memory messages, a seeded stream with the day's message mix, kept at 100, 1,000
  and 10,000 live orders. The raw output names the host, so `cpp_study` keeps only the
  medians (`reports/cpp_bench.json`).
- `make h5` runs the checks, the benchmark and the report (`studies/cpp_study.py`).

## Where the C++ book is stricter
On input the Python book cannot parse, the C++ book raises `DataInputError` instead of
crashing or misreading: a side other than `B` or `S`, a message shorter than the header, a
known message type of the wrong length passed straight to `on_message` (Python checks
lengths only in `scan`), and an empty message.

## Build
`uv sync` builds the extension with scikit-build-core (Release, `-Werror`); cmake comes from
the dev dependencies; zlib headers come with the system (Xcode command line tools on macOS,
`zlib1g-dev` on Ubuntu). The C++ tests on their own, under AddressSanitizer and
UndefinedBehaviorSanitizer: `make cpp-test`. The large buffers are `make_unique` arrays,
not vectors: in a debug build a vector of this size is built and freed byte by byte, which
made the sanitizer tests about eight times slower.
