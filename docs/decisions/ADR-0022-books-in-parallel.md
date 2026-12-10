# ADR-0022: books in parallel, with decompression on its own thread

- **Date:** 2026-12-10
- **Status:** accepted

## Context
Step H5.4. After H5.3 the fast whole-market scan took about 40 s on one thread: about 11.5 s
decompressing gzip with zlib, and about 29 s in the 8,849 books.

The first idea was a faster gzip library, so I measured each one on this Mac (M2 Pro,
streaming, whole day). Apple's system zlib beat zlib-ng (16.6 s) and ISA-L (22.5 s); zlib-ng
issue #1998 reports the same on Apple Silicon. libdeflate cannot stream an 8.66 GB output.
Only rapidgzip (Knespel and Brunst, HPDC 2023), using all 10 cores, was faster (7.8 s).

Recompressing the day to zstd, or keeping it uncompressed, was rejected in the brainstorm.
Nasdaq's original `.gz` stays the only input.

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| Target | Books on worker threads, each book owned by one worker (chosen) | Books are independent; each still sees its own messages in file order, so the result cannot change; no new dependency | Every message is copied to another thread |
| Target | Only overlap reading with the books (one worker) | One queue | Bounded by the book on one thread |
| Target | rapidgzip instead of zlib | Measured 1.7 times faster reading on all cores | The books' share would stay; a large new dependency. Left as a possible later step |
| Input | Nasdaq's `.gz` only (chosen) | Results come straight from the published file | Reading stays the floor |
| Input | A zstd or raw copy of the day in `data/` | Faster input | Another artefact to build and keep; zstd's gain unclear on this machine |
| Books to workers | Dealt in turn as the Stock Directory lists them (chosen) | Simple and deterministic; the measured split is close to even | Not balanced by activity |
| Market hours | Broadcast Q and M to every worker, in order; a worker sets a book's flag before each message (chosen) | Every book's flag always equals the market's state, so this is exact | A record per worker per event (two a day) |
| Errors | Every check that can raise runs on the reading thread, before routing (chosen) | Errors still come in file order, as on one thread | The side of an add is checked twice |
| Decompression | Its own thread, 16 MB pieces cut on message boundaries (chosen after measuring) | With the reading thread doing everything, the scan plateaued at 17 s; reading alone takes 11.5 s | The one-thread mode gains a second pass over each piece's lengths |

## Decision
- `scan(path, symbols, tape, workers)`.
  - With `workers = 0`, everything runs on the calling thread, as before.
  - With `workers >= 1`, the scan uses `workers + 2` threads: one decompresses, one checks
    and routes, and the rest run books.
- `detail::Workers` holds one batch channel per worker, with eight 256 KB batches per worker
  circulating. A slow worker makes the reader wait instead of using more memory.
- `ScanResult` reports, for diagnostics:
  - how many messages each worker applied;
  - the routing thread's wall time;
  - how long that thread waited on workers.
- In Python, `itch.scan(..., workers=n)` works for the C++ books only.
- CI runs the C++ tests once more under ThreadSanitizer.

## Consequences
- The same tests hold the parallel scan to the one-thread scan and to Python:
  - Random streams in Python at 0, 1, 2 and 3 workers.
  - In C++, a seeded 41-symbol file at 0, 1, 2, 3, 7 and 64 workers, with every book and
    tape compared.
  - The same errors on bad files, without hanging.
  - The full day at 1 to 10 workers.
- ThreadSanitizer reports no races, and a race planted on purpose was reported at once.
- The one-thread scan got about 1 s slower in a back-to-back comparison (44.4 against
  43.4 s), because each piece's message lengths are now walked twice.
- Timings are in the README's H5 section. On this machine they move by about 5% between
  sessions, so every configuration is measured in one run of `make cpp-check`.
