// One symbol's order-by-order ITCH book, checked as it goes.
//
// A line-for-line port of quant_micro.itch.OrderBook. The two must agree after
// every message, including on bad input (problems are counted the same way),
// and must record the same tape; tests/test_cpp_book.py feeds random message
// streams to both to hold them to that. The storage is a template parameter so
// the reference and fast books share these rules exactly.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "qml/errors.hpp"
#include "qml/itch.hpp"
#include "qml/stats.hpp"
#include "qml/storage.hpp"

namespace qml {

// Kinds of order event in Tape::orders, as in itch.py.
inline constexpr std::int64_t kAdd = 1;
inline constexpr std::int64_t kExec = 2;
inline constexpr std::int64_t kCancel = 3;

// What H2 and H4 need from a day, in message order (see itch.Tape for the
// columns).
struct Tape {
  std::vector<std::array<std::int64_t, 6>> quotes;  // seq, ts, bid, bid size, ask, ask size
  std::vector<std::array<std::int64_t, 6>> trades;  // seq, ts, price, shares, sign, hidden
  std::vector<std::array<std::int64_t, 7>> orders;  // seq, ts, kind, ref, side, price, shares
  std::int64_t seq = 0;
  std::array<std::int64_t, 4> top{};
};

struct Cross {
  char type;
  std::uint32_t price;
  std::uint64_t shares;
};

// The ways a message can disagree with the book. Names match the Python Counter
// keys.
enum class Problem : std::uint8_t {
  UnknownExecution,
  ExcessExecution,
  UnknownCancel,
  ExcessCancel,
  UnknownDelete,
  ExcessDelete,
  UnknownReplace,
  ExcessReplace,
  LevelBelowZero,
  DuplicateAdd,
  Count,
};

inline constexpr std::array<std::string_view, static_cast<std::size_t>(Problem::Count)>
    kProblemNames = {
        "execution of an unknown order",
        "execution of more shares than the order has",
        "cancel of an unknown order",
        "cancel of more shares than the order has",
        "delete of an unknown order",
        "delete of more shares than the order has",
        "replace of an unknown order",
        "replace of more shares than the order has",
        "level below zero",
        "add of an order already on the book",
};

// Which message removed shares from an order; picks the problem names and the
// tape kind.
enum class Reduce : std::uint8_t { Execution = 0, Cancel = 1, Delete = 2, Replace = 3 };

template <class Storage>
class BasicBook {
 public:
  explicit BasicBook(std::string symbol, bool with_tape = false, bool with_stats = false)
      : symbol_(std::move(symbol)) {
    if (with_tape) tape_.emplace();
    if (with_stats) stats_.emplace();
  }

  bool in_market_hours = false;

  // Applies one message of this symbol (without its 2-byte length prefix).
  void on_message(itch::Bytes msg) {
    validate(msg);
    ++counts_[msg[0]];
    now_ = itch::timestamp(msg);
    if (tape_) ++tape_->seq;
    apply(msg);
    record_top();
    if (stats_) stats_->on_top(now_, top(), in_market_hours);
  }

  // Every check on a message that can raise, without touching any book. The parallel scan runs
  // it on the reading thread, so errors are raised there, in file order.
  static void validate(itch::Bytes msg) {
    if (msg.size() < itch::kHeader) {
      throw DataInputError("message shorter than the ITCH header: " + std::to_string(msg.size()) +
                           " bytes");
    }
    itch::check_length(msg);
    if (msg[0] == 'A' || msg[0] == 'F') side_of(msg[19]);
  }

  // Adds a displayed order; a reference already on the book is counted, not
  // applied.
  void add(std::uint64_t ref, Side side, std::uint32_t shares, std::uint32_t price) {
    if (!store_.insert(ref, Order{side, price, shares})) {
      flag(Problem::DuplicateAdd);
      return;
    }
    if (tape_)
      tape_->orders.push_back({tape_->seq, now_, kAdd, as_i64(ref), sign(side), price,
                               static_cast<std::int64_t>(shares)});
    store_.add_level(side, price, shares);
    check_cross();
  }

  [[nodiscard]] std::optional<std::uint32_t> best(Side side) const { return store_.best(side); }
  [[nodiscard]] const Storage& storage() const noexcept { return store_; }
  [[nodiscard]] const std::string& symbol() const noexcept { return symbol_; }
  [[nodiscard]] const std::array<std::int64_t, 256>& counts() const noexcept { return counts_; }
  [[nodiscard]] const auto& problems() const noexcept { return problems_; }
  [[nodiscard]] std::int64_t crossed_events() const noexcept { return crossed_events_; }
  [[nodiscard]] std::int64_t executed_shares() const noexcept { return executed_shares_; }
  [[nodiscard]] std::int64_t hidden_shares() const noexcept { return hidden_shares_; }
  [[nodiscard]] const std::vector<Cross>& crosses() const noexcept { return crosses_; }
  [[nodiscard]] const std::optional<Tape>& tape() const noexcept { return tape_; }
  [[nodiscard]] const std::optional<BookStats>& stats() const noexcept { return stats_; }
  // Counts the market order still being built (end of the day).
  void finish_stats() {
    if (stats_) stats_->finish();
  }

  // (bid, bid size, ask, ask size); 0 for an empty side, and a price of 0 counts as empty,
  // as `bid or 0` does in Python.
  [[nodiscard]] BookStats::Top top() const {
    const std::int64_t bid = store_.best(Side::Buy).value_or(0);
    const std::int64_t ask = store_.best(Side::Sell).value_or(0);
    return {bid, bid ? store_.level(Side::Buy, static_cast<std::uint32_t>(bid)) : 0, ask,
            ask ? store_.level(Side::Sell, static_cast<std::uint32_t>(ask)) : 0};
  }

 private:
  static std::int64_t sign(Side side) noexcept { return side == Side::Buy ? 1 : -1; }
  static std::int64_t as_i64(std::uint64_t v) noexcept { return static_cast<std::int64_t>(v); }

  static Side side_of(std::uint8_t byte) {
    if (byte == 'B') return Side::Buy;
    if (byte == 'S') return Side::Sell;
    throw DataInputError("order side must be B or S, got byte " + std::to_string(byte));
  }

  void flag(Problem p) noexcept { ++problems_[static_cast<std::size_t>(p)]; }

  void apply(itch::Bytes m) {
    using itch::be;
    using itch::be32;
    switch (m[0]) {
      case 'A':
      case 'F':
        add(be<8>(m, 11), side_of(m[19]), be32(m, 20), be32(m, 32));
        break;
      case 'E': {
        const std::uint64_t ref = be<8>(m, 11);
        const std::uint32_t shares = be32(m, 19);
        record_trade(ref, shares, std::nullopt);
        if (reduce(ref, shares, Reduce::Execution)) executed_shares_ += shares;
        break;
      }
      case 'C': {
        const std::uint64_t ref = be<8>(m, 11);
        const std::uint32_t shares = be32(m, 19);
        const bool printable = m[31] == 'Y';
        if (printable) record_trade(ref, shares, be32(m, 32));
        if (reduce(ref, shares, Reduce::Execution) && printable) executed_shares_ += shares;
        break;
      }
      case 'X':
        reduce(be<8>(m, 11), be32(m, 19), Reduce::Cancel);
        break;
      case 'D': {
        const std::uint64_t ref = be<8>(m, 11);
        const Order* o = store_.find(ref);
        reduce(ref, o ? o->shares : 0, Reduce::Delete);
        break;
      }
      case 'U': {
        const std::uint64_t old = be<8>(m, 11);
        const Order* o = store_.find(old);
        if (const auto gone = reduce(old, o ? o->shares : 0, Reduce::Replace)) {
          add(be<8>(m, 19), gone->side, be32(m, 27), be32(m, 31));
        }
        break;
      }
      case 'P': {
        const std::uint32_t shares = be32(m, 20);
        hidden_shares_ += shares;
        if (tape_) tape_->trades.push_back({tape_->seq, now_, be32(m, 32), shares, 0, 1});
        if (stats_) stats_->on_print(be32(m, 32), shares, in_market_hours, true);
        break;
      }
      case 'Q':
        crosses_.push_back(Cross{static_cast<char>(m[39]), be32(m, 27), be<8>(m, 11)});
        break;
      default:
        break;  // trading actions, imbalances and the rest do not change the book
    }
  }

  // Takes shares off an order (clamped to what it has) and returns it as it is
  // afterwards, or nothing if the reference is not on the book.
  std::optional<Order> reduce(std::uint64_t ref, std::uint32_t shares, Reduce why) {
    const auto base = static_cast<std::size_t>(why) * 2;
    Order* order = store_.find(ref);
    if (order == nullptr) {
      ++problems_[base];
      return std::nullopt;
    }
    if (shares > order->shares) {
      ++problems_[base + 1];
      shares = order->shares;
    }
    if (tape_ && shares > 0) {
      tape_->orders.push_back({tape_->seq, now_, why == Reduce::Execution ? kExec : kCancel,
                               as_i64(ref), sign(order->side), order->price, shares});
    }
    order->shares -= shares;
    const Order after = *order;
    if (store_.remove_level(after.side, after.price, shares) < 0) flag(Problem::LevelBelowZero);
    if (after.shares == 0) store_.erase(ref);
    return after;
  }

  // Before an execution changes the book: the trade at the order's price
  // (unless given) with the true sign from the resting order's side.
  void record_trade(std::uint64_t ref, std::uint32_t shares, std::optional<std::uint32_t> price) {
    if (!tape_ && !stats_) return;
    const Order* order = store_.find(ref);
    if (order == nullptr) return;
    const std::int64_t s = order->side == Side::Buy ? -1 : 1;
    const std::uint32_t at = price.value_or(order->price);
    if (tape_) tape_->trades.push_back({tape_->seq, now_, at, shares, s, 0});
    if (stats_) stats_->on_execution(now_, at, shares, s, in_market_hours);
  }

  void check_cross() {
    if (!in_market_hours) return;
    const auto bid = store_.best(Side::Buy);
    const auto ask = store_.best(Side::Sell);
    if (bid && ask && *bid >= *ask) ++crossed_events_;
  }

  void record_top() {
    if (!tape_) return;
    const auto now = top();
    if (now != tape_->top) {
      tape_->top = now;
      tape_->quotes.push_back({tape_->seq, now_, now[0], now[1], now[2], now[3]});
    }
  }

  std::string symbol_;
  Storage store_;
  std::array<std::int64_t, 256> counts_{};
  std::array<std::int64_t, static_cast<std::size_t>(Problem::Count)> problems_{};
  std::int64_t crossed_events_ = 0;
  std::int64_t executed_shares_ = 0;
  std::int64_t hidden_shares_ = 0;
  std::vector<Cross> crosses_;
  std::optional<Tape> tape_;
  std::optional<BookStats> stats_;
  std::int64_t now_ = 0;  // timestamp of the message being applied
};

using ReferenceBook = BasicBook<StdStorage>;

}  // namespace qml
