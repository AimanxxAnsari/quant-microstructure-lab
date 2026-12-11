#include "qml/scan.hpp"

#include <zlib.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstring>
#include <exception>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "qml/fast_storage.hpp"
#include "qml/workers.hpp"

namespace qml {
namespace {

constexpr std::size_t kChunk = std::size_t{1} << 24;  // 16 MB, as in itch.py

struct GzCloser {
  void operator()(gzFile_s* f) const noexcept { gzclose(f); }
};

// A piece of the decompressed file that holds whole messages only.
struct Chunk {
  // A plain array: in a debug build a vector this size is built and freed byte by byte.
  std::unique_ptr<std::uint8_t[]> bytes = std::make_unique<std::uint8_t[]>(2 * kChunk);
  std::size_t used = 0;
  bool last = false;  // the end of the file: no bytes
};

// Reads a gzipped file piece by piece. Each piece ends on a message boundary; the bytes of a
// message cut by the piece's end are carried to the next one.
class GzReader {
 public:
  explicit GzReader(const std::string& path) : file_(gzopen(path.c_str(), "rb")) {
    if (!file_) throw DataInputError("cannot open " + path);
    gzbuffer(file_.get(), 1U << 20);
  }

  // Fills `out` with the next whole messages; false at the end of the file. Raises on a gzip
  // error or a file that ends inside a message.
  bool next(Chunk& out) {
    for (;;) {
      // memcpy from an empty vector's data() (null) is undefined even for 0 bytes.
      if (!carry_.empty()) std::memcpy(out.bytes.get(), carry_.data(), carry_.size());
      const std::size_t have = carry_.size();
      const int got = gzread(file_.get(), out.bytes.get() + have, static_cast<unsigned>(kChunk));
      if (got < 0) {
        int code = 0;
        throw DataInputError(std::string("gzip error: ") + gzerror(file_.get(), &code));
      }
      const std::size_t n = have + static_cast<std::size_t>(got);
      if (got == 0) {
        if (n > 0) {
          throw DataInputError("file ends inside a message (" + std::to_string(n) + " bytes left)");
        }
        return false;
      }
      std::size_t pos = 0;
      while (pos + 2 <= n) {
        const std::size_t len = (std::size_t{out.bytes[pos]} << 8) | out.bytes[pos + 1];
        if (pos + 2 + len > n) break;
        pos += 2 + len;
      }
      carry_.assign(out.bytes.get() + pos, out.bytes.get() + n);
      out.used = pos;
      if (pos > 0) return true;
    }
  }

 private:
  std::unique_ptr<gzFile_s, GzCloser> file_;
  std::vector<std::uint8_t> carry_;
};

template <class F>
void for_each_in(const Chunk& c, F& on_message) {
  for (std::size_t pos = 0; pos < c.used;) {
    const std::size_t len = (std::size_t{c.bytes[pos]} << 8) | c.bytes[pos + 1];
    on_message(std::span<const std::uint8_t>(c.bytes.get() + pos + 2, len));
    pos += 2 + len;
  }
}

// Calls on_message(span) for every length-prefixed message in a gzipped file, on this thread.
template <class F>
void for_each_message(const std::string& path, F&& on_message) {
  GzReader reader(path);
  Chunk chunk;
  while (reader.next(chunk)) for_each_in(chunk, on_message);
}

// The same, with decompression on a thread of its own, a few pieces ahead. Errors from
// decompression arrive after every earlier piece has been handled, so they keep file order.
template <class F>
void for_each_message_threaded(const std::string& path, F&& on_message) {
  constexpr int kPieces = 4;
  GzReader reader(path);
  detail::BlockingQueue<std::unique_ptr<Chunk>> full, empty;
  for (int i = 0; i < kPieces; ++i) empty.push(std::make_unique<Chunk>());
  std::atomic<bool> stop{false};
  std::exception_ptr error;  // written by the thread, read after join
  std::thread decompress([&] {
    for (;;) {
      auto c = empty.pop();
      if (stop.load()) return;
      try {
        c->last = !reader.next(*c);
      } catch (...) {
        error = std::current_exception();
        c->last = true;
      }
      const bool done = c->last;
      full.push(std::move(c));
      if (done) return;
    }
  });
  struct Join {  // also when on_message raises: wake the thread, then wait for it
    std::atomic<bool>& stop;
    decltype(empty)& queue;
    std::thread& t;
    ~Join() {
      stop.store(true);
      queue.push(std::make_unique<Chunk>());
      t.join();
    }
  } join{stop, empty, decompress};
  for (;;) {
    auto c = full.pop();
    if (c->last) break;
    for_each_in(*c, on_message);
    empty.push(std::move(c));
  }
  if (error) std::rethrow_exception(error);
}

std::string list_repr(const std::vector<std::string>& items) {
  std::string out = "[";
  for (std::size_t i = 0; i < items.size(); ++i) {
    out += (i ? ", '" : "'") + items[i] + "'";
  }
  return out + "]";
}

}  // namespace

namespace {

struct BookFlags {
  bool tape = false;
  bool stats = false;
};

template <class Storage>
struct Route {
  BasicBook<Storage>* book = nullptr;
  std::size_t worker = 0;
};

// Books run on the calling thread, as they always did.
template <class Storage>
class SerialSink {
 public:
  explicit SerialSink(ScanResult<Storage>& res) : res_(res) {}
  void deliver(const Route<Storage>& r, itch::Bytes msg) { r.book->on_message(msg); }
  void market(bool open) {
    for (auto& b : res_.books) b->in_market_hours = open;
  }
  std::size_t assign() { return 0; }

 private:
  ScanResult<Storage>& res_;
};

// Books run on worker threads; this thread checks each message first, so errors come from
// here in file order, and books are dealt to workers in turn as they are created.
template <class Storage>
class ParallelSink {
 public:
  explicit ParallelSink(int workers) : workers_(workers) {}
  void deliver(const Route<Storage>& r, itch::Bytes msg) {
    BasicBook<Storage>::validate(msg);
    workers_.deliver(r.worker, r.book, msg);
  }
  void market(bool open) { workers_.market(open); }
  std::size_t assign() { return next_++ % workers_.size(); }
  detail::Workers<Storage>& workers() { return workers_; }

 private:
  detail::Workers<Storage> workers_;
  std::size_t next_ = 0;
};

// Reads the file, keeps the Stock Directory and market hours, and hands each chosen symbol's
// messages to the sink. Returns whether the market is open at the end of the file.
template <class Storage, class Sink>
bool route(const std::string& path, const std::vector<std::string>& symbols, BookFlags flags,
           ScanResult<Storage>& res, Sink& sink, bool threaded_read) {
  using Book = BasicBook<Storage>;
  const bool whole_market = symbols.empty();
  // Each symbol as the 8-byte field, space padded; a longer one can never match.
  std::vector<std::optional<std::array<char, 8>>> padded;
  std::vector<std::size_t> worker_of;  // per book, in res.books order
  for (const auto& s : symbols) {
    res.books.push_back(std::make_unique<Book>(s, flags.tape, flags.stats));
    res.directory.push_back({' ', ' '});
    worker_of.push_back(sink.assign());
    if (s.size() > 8) {
      padded.emplace_back();
      continue;
    }
    std::array<char, 8> p{};
    p.fill(' ');
    std::memcpy(p.data(), s.data(), s.size());
    padded.emplace_back(p);
  }
  std::vector<Route<Storage>> by_locate(1U << 16);
  std::vector<bool> found(symbols.size(), false);
  std::unordered_map<std::string, std::size_t> by_name;  // whole market: a symbol listed twice
  bool market_open = false;

  auto on_message = [&](itch::Bytes msg) {
    ++res.messages;
    if (msg.empty()) throw DataInputError("empty message");
    ++res.by_type[msg[0]];
    if (msg[0] == 'S') {
      itch::check_length(msg);
      const char code = static_cast<char>(msg[11]);
      res.system_events.emplace_back(itch::timestamp(msg), code);
      if (code == 'Q' || code == 'M') {
        market_open = code == 'Q';
        sink.market(market_open);
      }
    } else if (msg[0] == 'R') {
      itch::check_length(msg);
      if (whole_market) {
        std::string name(reinterpret_cast<const char*>(msg.data() + 11), 8);
        name.erase(name.find_last_not_of(' ') + 1);
        const auto [it, created] = by_name.try_emplace(name, res.books.size());
        if (created) {
          res.books.push_back(std::make_unique<Book>(name, flags.tape, flags.stats));
          res.directory.push_back({' ', ' '});
          res.books.back()->in_market_hours = market_open;
          worker_of.push_back(sink.assign());
        }
        by_locate[itch::locate(msg)] = {res.books[it->second].get(), worker_of[it->second]};
        res.directory[it->second] = {static_cast<char>(msg[26]), static_cast<char>(msg[33])};
        return;
      }
      for (std::size_t i = 0; i < padded.size(); ++i) {
        if (padded[i] && std::memcmp(msg.data() + 11, padded[i]->data(), 8) == 0) {
          by_locate[itch::locate(msg)] = {res.books[i].get(), worker_of[i]};
          res.directory[i] = {static_cast<char>(msg[26]), static_cast<char>(msg[33])};
          found[i] = true;
        }
      }
    } else if (msg.size() >= 3) {
      const Route<Storage>& r = by_locate[itch::locate(msg)];
      if (r.book != nullptr) sink.deliver(r, msg);
    }
  };
  if (threaded_read) {
    for_each_message_threaded(path, on_message);
  } else {
    for_each_message(path, on_message);
  }

  std::vector<std::string> missing;
  for (std::size_t i = 0; i < symbols.size(); ++i) {
    if (!found[i]) missing.push_back(symbols[i]);
  }
  if (!missing.empty()) {
    throw DataInputError("symbols not in the Stock Directory: " + list_repr(missing));
  }
  return market_open;
}

}  // namespace

template <class Storage>
ScanResult<Storage> scan(const std::string& path, const std::vector<std::string>& symbols,
                         bool with_tape, int workers, bool with_stats) {
  const BookFlags flags{with_tape, with_stats};
  ScanResult<Storage> res;
  if (workers <= 0) {
    SerialSink<Storage> sink(res);
    route(path, symbols, flags, res, sink, /*threaded_read=*/false);
    for (auto& b : res.books) b->finish_stats();
    return res;
  }
  ParallelSink<Storage> sink(workers);  // joined before `res` goes, even on an error
  const auto t0 = std::chrono::steady_clock::now();
  const bool open = route(path, symbols, flags, res, sink, /*threaded_read=*/true);
  res.reader_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  res.reader_wait_seconds = sink.workers().wait_seconds();
  sink.workers().finish();
  sink.workers().rethrow();
  // A book that got no message after the last open or close still holds an older flag.
  for (auto& b : res.books) {
    b->in_market_hours = open;
    b->finish_stats();
  }
  res.worker_messages = sink.workers().messages();
  return res;
}

std::int64_t count_messages(const std::string& path) {
  std::int64_t n = 0;
  for_each_message(path, [&n](itch::Bytes) { ++n; });
  return n;
}

template ScanResult<StdStorage> scan<StdStorage>(const std::string&,
                                                 const std::vector<std::string>&, bool, int, bool);
template ScanResult<FastStorage> scan<FastStorage>(const std::string&,
                                                   const std::vector<std::string>&, bool, int,
                                                   bool);

}  // namespace qml
