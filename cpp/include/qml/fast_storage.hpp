// The fast storage: same interface and behaviour as StdStorage (storage.hpp), chosen after
// profiling the whole-market scan, where std::map level updates and per-order heap
// allocations in std::unordered_map took most of the time.
//
// - Orders live in one open-addressing hash table with linear probing: a flat array of slots,
//   no allocation per order, deletion by shifting later entries back (no tombstones).
// - Each side's levels are a sorted vector with the best price at the back. Most updates are
//   near the top, so a search from the back usually stops after a few steps, and inserting or
//   erasing there moves only the few levels behind it (the idea in David Gross's CppCon 2024
//   talk, "When Nanoseconds Matter").
#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "qml/book.hpp"
#include "qml/storage.hpp"

namespace qml {

// Order reference -> order, open addressing with linear probing and backward-shift deletion.
class OrderTable {
 public:
  [[nodiscard]] Order* find(std::uint64_t ref) {
    if (slots_.empty()) return nullptr;
    for (std::size_t i = home(ref);; i = next(i)) {
      Slot& s = slots_[i];
      if (!s.used) return nullptr;
      if (s.ref == ref) return &s.order;
    }
  }

  bool insert(std::uint64_t ref, Order order) {
    if ((size_ + 1) * 2 > slots_.size()) grow();  // keep the load at or below one half
    std::size_t i = home(ref);
    for (; slots_[i].used; i = next(i)) {
      if (slots_[i].ref == ref) return false;
    }
    slots_[i] = Slot{ref, order, true};
    ++size_;
    return true;
  }

  void erase(std::uint64_t ref) {
    if (slots_.empty()) return;
    std::size_t i = home(ref);
    for (;; i = next(i)) {
      if (!slots_[i].used) return;
      if (slots_[i].ref == ref) break;
    }
    // Shift back any later entry whose probe path passes through the hole.
    for (std::size_t j = next(i);; j = next(j)) {
      if (!slots_[j].used) break;
      const std::size_t h = home(slots_[j].ref);
      if (((j - h) & mask_) >= ((j - i) & mask_)) {
        slots_[i] = slots_[j];
        i = j;
      }
    }
    slots_[i].used = false;
    --size_;
  }

  [[nodiscard]] std::size_t size() const noexcept { return size_; }

  template <class F>
  void for_each(F&& f) const {
    for (const auto& s : slots_) {
      if (s.used) f(s.ref, s.order);
    }
  }

 private:
  struct Slot {
    std::uint64_t ref = 0;
    Order order{};
    bool used = false;
  };

  // Fibonacci hashing: references arrive in sequence, so spread them over the table.
  [[nodiscard]] std::size_t home(std::uint64_t ref) const noexcept {
    return static_cast<std::size_t>((ref * 0x9E3779B97F4A7C15ULL) >> shift_);
  }
  [[nodiscard]] std::size_t next(std::size_t i) const noexcept { return (i + 1) & mask_; }

  void grow() {
    std::vector<Slot> old = std::move(slots_);
    const std::size_t cap = old.empty() ? 16 : old.size() * 2;
    slots_.assign(cap, Slot{});
    mask_ = cap - 1;
    shift_ = 64 - std::countr_zero(cap);
    size_ = 0;
    for (const auto& s : old) {
      if (s.used) insert(s.ref, s.order);
    }
  }

  std::vector<Slot> slots_;
  std::size_t mask_ = 0;
  int shift_ = 64;
  std::size_t size_ = 0;
};

// One side's price levels, sorted so the best price is at the back.
class LevelVector {
 public:
  explicit LevelVector(bool bids) : bids_(bids) {}

  void add(std::uint32_t price, std::int64_t shares) {
    const std::size_t i = position(price);
    if (i < levels_.size() && levels_[i].first == price) {
      levels_[i].second += shares;
    } else {
      levels_.insert(levels_.begin() + static_cast<std::ptrdiff_t>(i), {price, shares});
    }
  }

  std::int64_t take(std::uint32_t price, std::int64_t shares) {
    const std::size_t i = position(price);
    if (i == levels_.size() || levels_[i].first != price) return -shares;
    const std::int64_t left = levels_[i].second - shares;
    if (left <= 0) {
      levels_.erase(levels_.begin() + static_cast<std::ptrdiff_t>(i));
    } else {
      levels_[i].second = left;
    }
    return left;
  }

  [[nodiscard]] std::optional<std::uint32_t> best() const {
    if (levels_.empty()) return std::nullopt;
    return levels_.back().first;
  }

  [[nodiscard]] std::int64_t size_at(std::uint32_t price) const {
    const std::size_t i = position(price);
    return i < levels_.size() && levels_[i].first == price ? levels_[i].second : 0;
  }

  // Best first, like StdStorage::levels.
  [[nodiscard]] std::vector<std::pair<std::uint32_t, std::int64_t>> best_first() const {
    return {levels_.rbegin(), levels_.rend()};
  }

 private:
  // True if `a` is a worse price than `b` for this side, so it sits nearer the front.
  [[nodiscard]] bool worse(std::uint32_t a, std::uint32_t b) const noexcept {
    return bids_ ? a < b : a > b;
  }

  // Index of the level at `price`, or where it would go, searching from the best end.
  [[nodiscard]] std::size_t position(std::uint32_t price) const noexcept {
    std::size_t i = levels_.size();
    while (i > 0 && worse(price, levels_[i - 1].first)) --i;
    return i > 0 && levels_[i - 1].first == price ? i - 1 : i;
  }

  bool bids_;
  std::vector<std::pair<std::uint32_t, std::int64_t>> levels_;
};

class FastStorage {
 public:
  [[nodiscard]] Order* find(std::uint64_t ref) { return orders_.find(ref); }
  bool insert(std::uint64_t ref, Order order) { return orders_.insert(ref, order); }
  void erase(std::uint64_t ref) { orders_.erase(ref); }

  void add_level(Side side, std::uint32_t price, std::int64_t shares) {
    of(side).add(price, shares);
  }
  std::int64_t remove_level(Side side, std::uint32_t price, std::int64_t shares) {
    return of(side).take(price, shares);
  }
  [[nodiscard]] std::optional<std::uint32_t> best(Side side) const { return of(side).best(); }
  [[nodiscard]] std::int64_t level(Side side, std::uint32_t price) const {
    return of(side).size_at(price);
  }
  [[nodiscard]] std::vector<std::pair<std::uint32_t, std::int64_t>> levels(Side side) const {
    return of(side).best_first();
  }
  [[nodiscard]] std::vector<std::pair<std::uint64_t, Order>> orders() const {
    std::vector<std::pair<std::uint64_t, Order>> out;
    out.reserve(orders_.size());
    orders_.for_each([&out](std::uint64_t ref, const Order& o) { out.emplace_back(ref, o); });
    return out;
  }
  [[nodiscard]] std::size_t order_count() const noexcept { return orders_.size(); }

 private:
  LevelVector& of(Side side) { return side == Side::Buy ? bids_ : asks_; }
  const LevelVector& of(Side side) const { return side == Side::Buy ? bids_ : asks_; }

  OrderTable orders_;
  LevelVector bids_{true};
  LevelVector asks_{false};
};

using FastBook = BasicBook<FastStorage>;

}  // namespace qml
