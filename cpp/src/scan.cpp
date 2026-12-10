#include "qml/scan.hpp"

#include <zlib.h>

#include <cstddef>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include "qml/fast_storage.hpp"

namespace qml {
namespace {

constexpr std::size_t kChunk = std::size_t{1} << 24;  // 16 MB, as in itch.py

struct GzCloser {
  void operator()(gzFile_s* f) const noexcept { gzclose(f); }
};

// Calls on_message(span) for every length-prefixed message in a gzipped file.
template <class F>
void for_each_message(const std::string& path, F&& on_message) {
  std::unique_ptr<gzFile_s, GzCloser> file(gzopen(path.c_str(), "rb"));
  if (!file) throw DataInputError("cannot open " + path);
  gzbuffer(file.get(), 1U << 20);
  std::vector<std::uint8_t> buf(kChunk * 2);
  std::size_t have = 0;  // bytes carried over from the last chunk
  for (;;) {
    if (buf.size() - have < kChunk) buf.resize(have + kChunk);
    const int got = gzread(file.get(), buf.data() + have, static_cast<unsigned>(kChunk));
    if (got < 0) {
      int code = 0;
      throw DataInputError(std::string("gzip error: ") + gzerror(file.get(), &code));
    }
    if (got == 0) break;
    const std::size_t n = have + static_cast<std::size_t>(got);
    std::size_t pos = 0;
    while (pos + 2 <= n) {
      const std::size_t len = (std::size_t{buf[pos]} << 8) | buf[pos + 1];
      if (pos + 2 + len > n) break;
      on_message(std::span<const std::uint8_t>(buf.data() + pos + 2, len));
      pos += 2 + len;
    }
    have = n - pos;
    if (have > 0) std::memmove(buf.data(), buf.data() + pos, have);
  }
  if (have > 0) {
    throw DataInputError("file ends inside a message (" + std::to_string(have) + " bytes left)");
  }
}

std::string list_repr(const std::vector<std::string>& items) {
  std::string out = "[";
  for (std::size_t i = 0; i < items.size(); ++i) {
    out += (i ? ", '" : "'") + items[i] + "'";
  }
  return out + "]";
}

}  // namespace

template <class Storage>
ScanResult<Storage> scan(const std::string& path, const std::vector<std::string>& symbols,
                         bool with_tape) {
  using Book = BasicBook<Storage>;
  ScanResult<Storage> res;
  const bool whole_market = symbols.empty();
  // Each symbol as the 8-byte field, space padded; a longer one can never match.
  std::vector<std::optional<std::array<char, 8>>> padded;
  for (const auto& s : symbols) {
    res.books.push_back(std::make_unique<Book>(s, with_tape));
    if (s.size() > 8) {
      padded.emplace_back();
      continue;
    }
    std::array<char, 8> p{};
    p.fill(' ');
    std::memcpy(p.data(), s.data(), s.size());
    padded.emplace_back(p);
  }
  std::vector<Book*> by_locate(1U << 16, nullptr);
  std::vector<bool> found(symbols.size(), false);
  std::unordered_map<std::string, Book*> by_name;  // whole market: a symbol listed twice
  bool market_open = false;

  for_each_message(path, [&](itch::Bytes msg) {
    ++res.messages;
    if (msg.empty()) throw DataInputError("empty message");
    ++res.by_type[msg[0]];
    if (msg[0] == 'S') {
      itch::check_length(msg);
      const char code = static_cast<char>(msg[11]);
      res.system_events.emplace_back(itch::timestamp(msg), code);
      if (code == 'Q' || code == 'M') {
        market_open = code == 'Q';
        for (auto& b : res.books) b->in_market_hours = market_open;
      }
    } else if (msg[0] == 'R') {
      itch::check_length(msg);
      if (whole_market) {
        std::string name(reinterpret_cast<const char*>(msg.data() + 11), 8);
        name.erase(name.find_last_not_of(' ') + 1);
        Book*& book = by_name[name];
        if (book == nullptr) {
          res.books.push_back(std::make_unique<Book>(name, with_tape));
          book = res.books.back().get();
          book->in_market_hours = market_open;
        }
        by_locate[itch::locate(msg)] = book;
        return;
      }
      for (std::size_t i = 0; i < padded.size(); ++i) {
        if (padded[i] && std::memcmp(msg.data() + 11, padded[i]->data(), 8) == 0) {
          by_locate[itch::locate(msg)] = res.books[i].get();
          found[i] = true;
        }
      }
    } else if (msg.size() >= 3) {
      if (Book* book = by_locate[itch::locate(msg)]) book->on_message(msg);
    }
  });

  std::vector<std::string> missing;
  for (std::size_t i = 0; i < symbols.size(); ++i) {
    if (!found[i]) missing.push_back(symbols[i]);
  }
  if (!missing.empty()) {
    throw DataInputError("symbols not in the Stock Directory: " + list_repr(missing));
  }
  return res;
}

std::int64_t count_messages(const std::string& path) {
  std::int64_t n = 0;
  for_each_message(path, [&n](itch::Bytes) { ++n; });
  return n;
}

template ScanResult<StdStorage> scan<StdStorage>(const std::string&,
                                                 const std::vector<std::string>&, bool);
template ScanResult<FastStorage> scan<FastStorage>(const std::string&,
                                                   const std::vector<std::string>&, bool);

}  // namespace qml
