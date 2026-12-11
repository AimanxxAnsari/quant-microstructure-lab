// Book worker threads for the parallel scan.
//
// The reading thread appends records to one batch per worker and hands full batches over a
// channel; each worker applies them in order and hands the empty batch back. A fixed number
// of batches circulates per worker, so memory stays bounded and a slow worker makes the
// reader wait instead of piling up data.
//
// A record is the book (a pointer, 8 bytes), the message length (2 bytes) and the message.
// A null book is a market-hours record: one byte, 'Q' (open) or 'M' (closed). Every book's
// market-hours flag always equals the market's state (a book listed after the open starts
// open, and every Q or M changes them all), so a worker sets the flag from that state before
// each message and each book sees what it would see on one thread.
#pragma once

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "qml/book.hpp"
#include "qml/itch.hpp"

namespace qml::detail {

struct Batch {
  // Room for a full batch plus one more record (a message is at most 65,535 bytes), set
  // aside once; `used` says how much holds records.
  static constexpr std::size_t kFull = std::size_t{1} << 18;  // 256 KB
  // A plain array: in a debug build a vector this size is built and freed byte by byte.
  std::unique_ptr<std::uint8_t[]> bytes =
      std::make_unique<std::uint8_t[]>(kFull + (std::size_t{1} << 17));
  std::size_t used = 0;
  bool last = false;  // tells the worker to stop
};

// A blocking queue between two threads.
template <class T>
class BlockingQueue {
 public:
  void push(T item) {
    {
      const std::lock_guard lock(m_);
      q_.push_back(std::move(item));
    }
    cv_.notify_one();
  }

  T pop() {
    std::unique_lock lock(m_);
    cv_.wait(lock, [this] { return !q_.empty(); });
    T item = std::move(q_.front());
    q_.pop_front();
    return item;
  }

 private:
  std::mutex m_;
  std::condition_variable cv_;
  std::deque<T> q_;
};

using Channel = BlockingQueue<std::unique_ptr<Batch>>;

template <class Storage>
class Workers {
 public:
  using Book = BasicBook<Storage>;
  static constexpr int kBatchesEach = 8;

  explicit Workers(int n) : lanes_(static_cast<std::size_t>(n)) {
    for (auto& lane : lanes_) {
      for (int i = 0; i < kBatchesEach; ++i) {
        auto b = std::make_unique<Batch>();
        lane.empty.push(std::move(b));
      }
      lane.open = lane.empty.pop();
    }
    for (auto& lane : lanes_) lane.thread = std::thread([&lane] { run(lane); });
  }

  Workers(const Workers&) = delete;
  Workers& operator=(const Workers&) = delete;

  // Stops and joins every worker, also when the reader is unwinding from an error.
  ~Workers() { finish(); }

  [[nodiscard]] std::size_t size() const noexcept { return lanes_.size(); }

  void deliver(std::size_t worker, Book* book, itch::Bytes msg) {
    Lane& lane = lanes_[worker];
    append(lane, book, msg.data(), msg.size());
    ++lane.messages;
  }

  void market(bool open) {
    const std::uint8_t code = open ? 'Q' : 'M';
    for (auto& lane : lanes_) append(lane, nullptr, &code, 1);
  }

  // Sends what is left, then stops and joins the workers. Errors they hit: rethrow().
  void finish() {
    if (finished_) return;
    finished_ = true;
    for (auto& lane : lanes_) {
      if (lane.open->used > 0) lane.full.push(std::move(lane.open));
      auto stop = std::make_unique<Batch>();
      stop->last = true;
      lane.full.push(std::move(stop));
    }
    for (auto& lane : lanes_) lane.thread.join();
  }

  void rethrow() const {
    for (const auto& lane : lanes_) {
      if (lane.error) std::rethrow_exception(lane.error);
    }
  }

  [[nodiscard]] double wait_seconds() const {
    double s = 0.0;
    for (const auto& lane : lanes_) s += lane.wait.count();
    return s;
  }

  [[nodiscard]] std::vector<std::int64_t> messages() const {
    std::vector<std::int64_t> out;
    for (const auto& lane : lanes_) out.push_back(lane.messages);
    return out;
  }

 private:
  struct Lane {
    Channel full, empty;
    std::unique_ptr<Batch> open;  // the batch the reader is filling
    std::thread thread;
    std::exception_ptr error;  // written by the worker, read after join
    std::int64_t messages = 0;
    std::chrono::duration<double> wait{0.0};  // the reader, blocked on this worker
  };

  static void append(Lane& lane, Book* book, const std::uint8_t* data, std::size_t len) {
    Batch& out = *lane.open;
    std::uint8_t* at = out.bytes.get() + out.used;
    std::memcpy(at, &book, sizeof(Book*));
    at[sizeof(Book*)] = static_cast<std::uint8_t>(len >> 8);
    at[sizeof(Book*) + 1] = static_cast<std::uint8_t>(len & 0xFF);
    std::memcpy(at + sizeof(Book*) + 2, data, len);
    out.used += sizeof(Book*) + 2 + len;
    if (out.used >= Batch::kFull) {
      lane.full.push(std::move(lane.open));
      const auto t0 = std::chrono::steady_clock::now();
      lane.open = lane.empty.pop();
      lane.wait += std::chrono::steady_clock::now() - t0;
    }
  }

  static void run(Lane& lane) {
    bool open = false;
    for (;;) {
      auto batch = lane.full.pop();
      if (batch->last) return;
      if (!lane.error) {
        try {
          apply(*batch, open);
        } catch (...) {
          lane.error = std::current_exception();  // keep draining so the reader never blocks
        }
      }
      batch->used = 0;
      lane.empty.push(std::move(batch));
    }
  }

  static void apply(const Batch& batch, bool& open) {
    const std::uint8_t* in = batch.bytes.get();
    std::size_t pos = 0;
    while (pos < batch.used) {
      Book* book = nullptr;
      std::memcpy(&book, in + pos, sizeof(Book*));
      const std::size_t len =
          (std::size_t{in[pos + sizeof(Book*)]} << 8) | in[pos + sizeof(Book*) + 1];
      const std::uint8_t* msg = in + pos + sizeof(Book*) + 2;
      if (book == nullptr) {
        open = msg[0] == 'Q';
      } else {
        book->in_market_hours = open;
        book->on_message({msg, len});
      }
      pos += sizeof(Book*) + 2 + len;
    }
  }

  std::vector<Lane> lanes_;
  bool finished_ = false;
};

}  // namespace qml::detail
