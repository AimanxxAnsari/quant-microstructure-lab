// Reads a whole gzipped ITCH 5.0 file and builds a book for each chosen symbol,
// as quant_micro.itch.scan does: the Stock Directory maps locates to symbols,
// System Events mark market hours, and every parsed message has its length
// checked against the specification.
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
};

// With no symbols, builds a book for every symbol in the Stock Directory, named without the
// padding, in directory order.
//
// Raises DataInputError on a bad length, a truncated file, a gzip error or a
// symbol missing from the Stock Directory, with the same wording as the Python
// scan.
template <class Storage>
ScanResult<Storage> scan(const std::string& path, const std::vector<std::string>& symbols,
                         bool with_tape);

// Only decompresses and frames the file, counting messages: the floor under any
// scan, so a benchmark can tell reading time from book time.
std::int64_t count_messages(const std::string& path);

}  // namespace qml
