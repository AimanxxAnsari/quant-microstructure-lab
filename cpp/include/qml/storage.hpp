// Where a book keeps its orders and price levels.
//
// The book's rules (book.hpp) are written once against a small interface, so the reference
// storage below and a faster one differ only in containers. A storage provides:
//
// - find(ref): the live order, or nullptr.
// - insert(ref, order): false if the reference is already on the book.
// - erase(ref).
// - add_level(side, price, shares): creates the level if needed (a size of 0 is kept).
// - remove_level(side, price, shares): returns what is left; at or below zero the level goes.
// - best(side): the highest bid or lowest ask, if any.
// - level(side, price): displayed size, 0 if there is no level.
// - levels(side), orders(), order_count(): copies and counts for checks, levels best first.
#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace qml {

enum class Side : std::uint8_t { Buy, Sell };

struct Order {
  Side side;
  std::uint32_t price;  // Price(4)
  std::uint32_t shares;
};

// The plain version: a hash map of orders and one ordered map per side. Kept as
// the reference the fast storage is checked against.
class StdStorage {
 public:
  [[nodiscard]] Order* find(std::uint64_t ref) {
    const auto it = orders_.find(ref);
    return it == orders_.end() ? nullptr : &it->second;
  }

  bool insert(std::uint64_t ref, Order order) { return orders_.try_emplace(ref, order).second; }

  void erase(std::uint64_t ref) { orders_.erase(ref); }

  void add_level(Side side, std::uint32_t price, std::int64_t shares) {
    if (side == Side::Buy) {
      bids_[price] += shares;
    } else {
      asks_[price] += shares;
    }
  }

  std::int64_t remove_level(Side side, std::uint32_t price, std::int64_t shares) {
    return side == Side::Buy ? take(bids_, price, shares) : take(asks_, price, shares);
  }

  [[nodiscard]] std::optional<std::uint32_t> best(Side side) const {
    if (side == Side::Buy) {
      if (bids_.empty()) return std::nullopt;
      return bids_.begin()->first;
    }
    if (asks_.empty()) return std::nullopt;
    return asks_.begin()->first;
  }

  [[nodiscard]] std::int64_t level(Side side, std::uint32_t price) const {
    return side == Side::Buy ? size_at(bids_, price) : size_at(asks_, price);
  }

  [[nodiscard]] std::vector<std::pair<std::uint32_t, std::int64_t>> levels(Side side) const {
    if (side == Side::Buy) return {bids_.begin(), bids_.end()};
    return {asks_.begin(), asks_.end()};
  }

  [[nodiscard]] std::vector<std::pair<std::uint64_t, Order>> orders() const {
    return {orders_.begin(), orders_.end()};
  }

  [[nodiscard]] std::size_t order_count() const noexcept { return orders_.size(); }

 private:
  template <class Map>
  static std::int64_t take(Map& side, std::uint32_t price, std::int64_t shares) {
    const auto it = side.find(price);
    const std::int64_t left = (it == side.end() ? 0 : it->second) - shares;
    if (left <= 0) {
      if (it != side.end()) side.erase(it);
    } else {
      it->second = left;
    }
    return left;
  }

  template <class Map>
  static std::int64_t size_at(const Map& side, std::uint32_t price) {
    const auto it = side.find(price);
    return it == side.end() ? 0 : it->second;
  }

  std::unordered_map<std::uint64_t, Order> orders_;
  std::map<std::uint32_t, std::int64_t, std::greater<>> bids_;  // best (highest) first
  std::map<std::uint32_t, std::int64_t> asks_;                  // best (lowest) first
};

}  // namespace qml
