// The fast storage against the reference storage under long random sequences, with a fixed
// seed: enough distinct references to make the order table grow many times and to build long
// probe chains (where backward-shift deletion can go wrong), and enough prices for deep books.
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

#include "qml/fast_storage.hpp"
#include "qml/storage.hpp"

namespace {

using namespace qml;

std::vector<std::pair<std::uint64_t, std::uint32_t>> sorted_orders(const auto& storage) {
  std::vector<std::pair<std::uint64_t, std::uint32_t>> out;
  for (const auto& [ref, o] : storage.orders()) out.emplace_back(ref, o.shares);
  std::sort(out.begin(), out.end());
  return out;
}

TEST(FastStorage, MatchesTheReferenceOnRandomOperations) {
  std::mt19937_64 rng(20261209);
  StdStorage ref;
  FastStorage fast;
  std::uniform_int_distribution<std::uint64_t> refs(0, 20'000);  // includes reference 0
  std::uniform_int_distribution<std::uint32_t> prices(9'000, 11'000);
  std::uniform_int_distribution<std::uint32_t> shares(0, 500);
  std::uniform_int_distribution<int> op(0, 9);
  for (int step = 0; step < 400'000; ++step) {
    const Side side = (step & 1) ? Side::Buy : Side::Sell;
    const std::uint32_t price = prices(rng);
    switch (op(rng)) {
      case 0:
      case 1:
      case 2:
      case 3: {
        const std::uint64_t r = refs(rng);
        const Order o{side, price, shares(rng)};
        ASSERT_EQ(ref.insert(r, o), fast.insert(r, o)) << "insert at step " << step;
        break;
      }
      case 4:
      case 5: {
        const std::uint64_t r = refs(rng);
        ref.erase(r);
        fast.erase(r);
        break;
      }
      case 6: {
        const std::uint64_t r = refs(rng);
        Order* a = ref.find(r);
        Order* b = fast.find(r);
        ASSERT_EQ(a == nullptr, b == nullptr) << "find at step " << step;
        if (a != nullptr) {
          ASSERT_EQ(a->shares, b->shares);
          a->shares /= 2;  // changes through the pointer must stick in both
          b->shares /= 2;
        }
        break;
      }
      case 7:
      case 8: {
        const std::int64_t n = shares(rng);
        ref.add_level(side, price, n);
        fast.add_level(side, price, n);
        break;
      }
      default: {
        const std::int64_t n = shares(rng);
        ASSERT_EQ(ref.remove_level(side, price, n), fast.remove_level(side, price, n));
        break;
      }
    }
    ASSERT_EQ(ref.best(side), fast.best(side)) << "best at step " << step;
    if (step % 20'000 == 0) {
      ASSERT_EQ(ref.order_count(), fast.order_count());
      ASSERT_EQ(sorted_orders(ref), sorted_orders(fast));
      ASSERT_EQ(ref.levels(Side::Buy), fast.levels(Side::Buy));
      ASSERT_EQ(ref.levels(Side::Sell), fast.levels(Side::Sell));
    }
  }
  ASSERT_EQ(sorted_orders(ref), sorted_orders(fast));
  ASSERT_EQ(ref.levels(Side::Buy), fast.levels(Side::Buy));
  ASSERT_EQ(ref.levels(Side::Sell), fast.levels(Side::Sell));
}

TEST(FastStorage, EmptiesCleanly) {
  FastStorage fast;
  for (std::uint64_t r = 0; r < 5'000; ++r) fast.insert(r, Order{Side::Buy, 100, 1});
  for (std::uint64_t r = 0; r < 5'000; ++r) fast.erase(r);
  EXPECT_EQ(fast.order_count(), 0U);
  EXPECT_EQ(fast.find(17), nullptr);
  EXPECT_FALSE(fast.best(Side::Buy).has_value());
  EXPECT_EQ(fast.remove_level(Side::Sell, 5, 3), -3);  // no level: nothing left, flagged
}

}  // namespace
