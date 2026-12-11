// Reads a whole gzipped ITCH 5.0 file and builds a book for each chosen symbol, as
// quant_micro.itch.scan does: the Stock Directory maps locates to symbols, System Events mark
// market hours, and every parsed message has its length checked against the specification.
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "qml/book.hpp"

namespace qml {

template <class Storage>
struct ScanResult {
  std::vector<std::unique_ptr<BasicBook<Storage>>> books;  // in the order the symbols were given
  std::int64_t messages = 0;                               // every message in the file
  std::array<std::int64_t, 256> by_type{};
  std::vector<std::pair<std::int64_t, char>> system_events;  // (timestamp ns, event code)
  std::vector<std::int64_t> worker_messages;  // messages each worker applied (parallel only)
  // Per book, from its Stock Directory entry: issue classification (offset 26) and ETP flag
  // (offset 33), or spaces if the symbol was never listed.
  std::vector<std::array<char, 2>> directory;
  // Parallel only: the reading thread's wall time, and the part of it spent waiting for a
  // worker to hand back a batch. Little waiting means the reading thread sets the pace.
  double reader_seconds = 0.0;
  double reader_wait_seconds = 0.0;
};

// With no symbols, builds a book for every symbol in the Stock Directory, named without the
// padding, in directory order.
//
// With workers = 0 the books run on the calling thread. With workers >= 1 the calling thread
// only reads, checks and routes; each book belongs to one of `workers` threads, which applies
// that book's messages in file order, so the result is the same as with workers = 0.
//
// With stats, every book collects the H6 statistics (stats.hpp), finished at the end of the
// file.
//
// Raises DataInputError on a bad length, a bad order side, a truncated file, a gzip error or a
// symbol missing from the Stock Directory, with the same wording as the Python scan.
template <class Storage>
ScanResult<Storage> scan(const std::string& path, const std::vector<std::string>& symbols,
                         bool with_tape, int workers = 0, bool with_stats = false);

// Only decompresses and frames the file, counting messages: the floor under any scan, so a
// benchmark can tell reading time from book time.
std::int64_t count_messages(const std::string& path);

}  // namespace qml
