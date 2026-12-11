// The parallel scan must give exactly what the one-thread scan gives, whatever the number of
// workers: a seeded file with many symbols, market hours opening and closing in the middle, a
// symbol listed after the open, and bad files that must fail the same way without hanging.
#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include "messages.hpp"
#include "qml/errors.hpp"
#include "qml/fast_storage.hpp"
#include "qml/scan.hpp"
#include "qml/storage.hpp"
#include "temp_file.hpp"

namespace {

using namespace qml;
using namespace qml::testing;

// 40 symbols, then 30,000 random order messages over them, with the market opening a third of
// the way in and closing at two thirds; one more symbol is listed after the open.
std::vector<Msg> random_day() {
  std::mt19937_64 rng(20261210);
  std::vector<Msg> msgs{system('O')};
  for (std::uint16_t loc = 1; loc <= 40; ++loc)
    msgs.push_back(directory(loc, "S" + std::to_string(loc)));
  std::uniform_int_distribution<int> kind(0, 9);
  std::uniform_int_distribution<std::uint16_t> loc(1, 41);
  std::uniform_int_distribution<std::uint64_t> ref(1, 3'000);  // shared across symbols
  std::uniform_int_distribution<std::uint32_t> price(9'990, 10'010), shares(0, 300);
  for (int i = 0; i < 30'000; ++i) {
    if (i == 10'000) msgs.push_back(system('Q', 5));
    if (i == 12'000) msgs.push_back(directory(41, "LATE"));
    if (i == 20'000) msgs.push_back(system('M', 9));
    const std::uint16_t l = loc(rng);
    const char side = (i & 1) ? 'B' : 'S';
    switch (kind(rng)) {
      case 0:
      case 1:
      case 2:
      case 3:
        msgs.push_back(
            add(l, ref(rng), side, shares(rng), price(rng), static_cast<std::uint64_t>(i)));
        break;
      case 4:
        msgs.push_back(execute(l, ref(rng), shares(rng)));
        break;
      case 5:
        msgs.push_back(execute_price(l, ref(rng), shares(rng), i % 3 != 0, price(rng)));
        break;
      case 6:
        msgs.push_back(cancel(l, ref(rng), shares(rng)));
        break;
      case 7:
        msgs.push_back(remove(l, ref(rng)));
        break;
      case 8:
        msgs.push_back(replace(l, ref(rng), ref(rng), shares(rng), price(rng)));
        break;
      default:
        msgs.push_back(hidden_trade(l, shares(rng), price(rng)));
        break;
    }
  }
  return msgs;
}

template <class Storage>
void expect_same(const ScanResult<Storage>& a, const ScanResult<Storage>& b) {
  ASSERT_EQ(a.messages, b.messages);
  ASSERT_EQ(a.by_type, b.by_type);
  ASSERT_EQ(a.system_events, b.system_events);
  ASSERT_EQ(a.books.size(), b.books.size());
  for (std::size_t i = 0; i < a.books.size(); ++i) {
    const auto& x = *a.books[i];
    const auto& y = *b.books[i];
    SCOPED_TRACE(x.symbol());
    ASSERT_EQ(x.symbol(), y.symbol());
    EXPECT_EQ(x.in_market_hours, y.in_market_hours);
    EXPECT_EQ(x.counts(), y.counts());
    EXPECT_EQ(x.problems(), y.problems());
    EXPECT_EQ(x.crossed_events(), y.crossed_events());
    EXPECT_EQ(x.executed_shares(), y.executed_shares());
    EXPECT_EQ(x.hidden_shares(), y.hidden_shares());
    EXPECT_EQ(x.crosses().size(), y.crosses().size());
    EXPECT_EQ(x.storage().levels(Side::Buy), y.storage().levels(Side::Buy));
    EXPECT_EQ(x.storage().levels(Side::Sell), y.storage().levels(Side::Sell));
    EXPECT_EQ(x.storage().order_count(), y.storage().order_count());
    ASSERT_TRUE(x.tape() && y.tape());
    EXPECT_EQ(x.tape()->quotes, y.tape()->quotes);
    EXPECT_EQ(x.tape()->trades, y.tape()->trades);
    EXPECT_EQ(x.tape()->orders, y.tape()->orders);
  }
}

template <class Storage>
class ParallelTest : public ::testing::Test {};
using Storages = ::testing::Types<StdStorage, FastStorage>;
TYPED_TEST_SUITE(ParallelTest, Storages);

TYPED_TEST(ParallelTest, AnyNumberOfWorkersGivesTheOneThreadResult) {
  const std::string path = temp_file("day");
  write_gz(path, random_day());
  const auto serial = scan<TypeParam>(path, {}, true, 0);
  ASSERT_EQ(serial.books.size(), 41U);
  EXPECT_TRUE(serial.worker_messages.empty());
  for (const int w : {1, 2, 3, 7, 64}) {  // 64: more workers than books
    SCOPED_TRACE("workers " + std::to_string(w));
    const auto par = scan<TypeParam>(path, {}, true, w);
    expect_same(serial, par);
    ASSERT_EQ(par.worker_messages.size(), static_cast<std::size_t>(w));
    // Every routed message reached a book: the workers' totals match the books' counts
    // (messages for LATE's locate before it was listed belong to no book).
    std::int64_t routed = 0, counted = 0;
    for (const auto n : par.worker_messages) routed += n;
    for (const auto& b : par.books) {
      for (const auto n : b->counts()) counted += n;
    }
    EXPECT_EQ(routed, counted);
    EXPECT_GT(routed, 29'000);
  }
  const auto chosen = scan<TypeParam>(path, {"S7", "LATE", "S40"}, true, 0);
  expect_same(chosen, scan<TypeParam>(path, {"S7", "LATE", "S40"}, true, 2));
  std::filesystem::remove(path);
}

TYPED_TEST(ParallelTest, BadFilesFailTheSameWayWithoutHanging) {
  const std::string path = temp_file("bad");
  std::vector<Msg> msgs = random_day();
  msgs.insert(msgs.begin() + 20'000, add(3, 1, 'Z', 1, 1));  // a bad side, deep in the file
  write_gz(path, msgs);
  std::string serial_error;
  try {
    scan<TypeParam>(path, {}, false, 0);
  } catch (const DataInputError& e) {
    serial_error = e.what();
  }
  ASSERT_FALSE(serial_error.empty());
  for (const int w : {1, 4}) {
    try {
      scan<TypeParam>(path, {}, false, w);
      ADD_FAILURE() << "no error with " << w << " workers";
    } catch (const DataInputError& e) {
      EXPECT_EQ(std::string(e.what()), serial_error);
    }
  }
  msgs.resize(25'000);
  write_gz(path, msgs, Msg{0, 36, 'A'});  // cut off mid-message
  EXPECT_THROW(scan<TypeParam>(path, {}, false, 3), DataInputError);
  std::filesystem::remove(path);
}

}  // namespace
