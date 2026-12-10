// The book's rules, message by message, with known answers. Typed tests, so
// every storage (the reference one and later the fast one) must pass the same
// cases.
#include <gtest/gtest.h>

#include <cstdint>
#include <utility>
#include <vector>

#include "messages.hpp"
#include "qml/book.hpp"
#include "qml/fast_storage.hpp"
#include "qml/storage.hpp"

namespace {

using namespace qml;
using namespace qml::testing;

template <class Storage>
class BookTest : public ::testing::Test {
 protected:
  BasicBook<Storage> book{"AAPL", true};
  void send(const Msg& m) { book.on_message(bytes(m)); }
  std::int64_t problem(Problem p) const { return book.problems()[static_cast<std::size_t>(p)]; }
  using Levels = std::vector<std::pair<std::uint32_t, std::int64_t>>;
  Levels levels(Side s) const { return book.storage().levels(s); }
};

using Storages = ::testing::Types<StdStorage, FastStorage>;
TYPED_TEST_SUITE(BookTest, Storages);

TYPED_TEST(BookTest, FollowsEveryOrderMessage) {
  this->send(add(7, 1, 'B', 300, 2'000'000));
  this->send(add(7, 2, 'B', 200, 2'000'000));
  this->send(add(7, 3, 'S', 500, 2'001'000));
  this->send(execute(7, 1, 100));
  this->send(execute_price(7, 2, 50, false, 1'999'900));
  this->send(cancel(7, 3, 200));
  this->send(replace(7, 3, 4, 100, 2'002'000));
  this->send(remove(7, 2));
  this->send(cross(7, 12'345, 2'000'500, 'C'));
  using L = typename TestFixture::Levels;
  EXPECT_EQ(this->levels(Side::Buy), (L{{2'000'000, 200}}));
  EXPECT_EQ(this->levels(Side::Sell), (L{{2'002'000, 100}}));
  EXPECT_EQ(this->book.storage().order_count(), 2U);
  EXPECT_EQ(this->book.executed_shares(),
            100);  // the non-printable C is not counted
  ASSERT_EQ(this->book.crosses().size(), 1U);
  EXPECT_EQ(this->book.crosses()[0].type, 'C');
  EXPECT_EQ(this->book.crosses()[0].price, 2'000'500U);
  EXPECT_EQ(this->book.crosses()[0].shares, 12'345U);
  for (const auto n : this->book.problems()) EXPECT_EQ(n, 0);
}

TYPED_TEST(BookTest, BestPricesAcrossLevels) {
  this->send(add(1, 1, 'B', 10, 100));
  this->send(add(1, 2, 'B', 10, 105));
  this->send(add(1, 3, 'S', 10, 110));
  this->send(add(1, 4, 'S', 10, 108));
  EXPECT_EQ(this->book.best(Side::Buy), 105U);
  EXPECT_EQ(this->book.best(Side::Sell), 108U);
  this->send(remove(1, 2));
  this->send(execute(1, 4, 10));
  EXPECT_EQ(this->book.best(Side::Buy), 100U);
  EXPECT_EQ(this->book.best(Side::Sell), 110U);
  this->send(remove(1, 1));
  EXPECT_FALSE(this->book.best(Side::Buy).has_value());
}

TYPED_TEST(BookTest, ProblemsAndCrossedBooksAreCounted) {
  this->send(execute(1, 42, 10));  // no such order
  this->book.add(1, Side::Buy, 100, 1'000);
  this->book.add(2, Side::Sell, 100, 990);  // crosses, but outside market hours
  EXPECT_EQ(this->book.crossed_events(), 0);
  this->book.in_market_hours = true;
  this->book.add(3, Side::Sell, 100, 980);
  EXPECT_EQ(this->book.crossed_events(), 1);
  this->send(cancel(1, 1, 500));        // more than the order has: clamped
  this->book.add(2, Side::Sell, 5, 1);  // already on the book
  EXPECT_EQ(this->problem(Problem::UnknownExecution), 1);
  EXPECT_EQ(this->problem(Problem::ExcessCancel), 1);
  EXPECT_EQ(this->problem(Problem::DuplicateAdd), 1);
  EXPECT_FALSE(this->book.best(Side::Buy).has_value());
  EXPECT_EQ(this->book.best(Side::Sell), 980U);
}

TYPED_TEST(BookTest, TapeRecordsQuotesTradesAndOrderEvents) {
  this->send(add(7, 1, 'B', 300, 2'000'000, 10));
  this->send(add(7, 2, 'S', 200, 2'000'100, 11));
  this->send(execute(7, 2, 50));  // a buyer lifts the ask: sign +1
  this->send(execute_price(7, 1, 20, true,
                           1'999'900));  // a seller hits the bid at 199.99
  this->send(hidden_trade(7, 70, 2'000'050));
  this->send(replace(7, 1, 5, 80, 2'000'000));
  const auto& tape = this->book.tape().value();
  using Q = std::array<std::int64_t, 6>;
  EXPECT_EQ(tape.quotes.front(), (Q{1, 10, 2'000'000, 300, 0, 0}));
  EXPECT_EQ(tape.trades, (std::vector<Q>{{3, 0, 2'000'100, 50, 1, 0},
                                         {4, 0, 1'999'900, 20, -1, 0},
                                         {5, 0, 2'000'050, 70, 0, 1}}));
  using O = std::array<std::int64_t, 7>;
  // the replace is one message (seq 6) and two events: the rest of order 1 out,
  // order 5 in
  EXPECT_EQ(tape.orders.back(), (O{6, 0, kAdd, 5, 1, 2'000'000, 80}));
  EXPECT_EQ(tape.orders[tape.orders.size() - 2], (O{6, 0, kCancel, 1, 1, 2'000'000, 280}));
  EXPECT_EQ(tape.seq, 6);
}

TYPED_TEST(BookTest, BadMessagesFailLoudly) {
  Msg short_add = add(7, 1, 'B', 1, 1);
  short_add.pop_back();
  EXPECT_THROW(this->send(short_add), DataInputError);
  EXPECT_THROW(this->send(add(7, 1, 'Z', 1, 1)), DataInputError);
  EXPECT_THROW(this->send(Msg{'A', 0, 1}), DataInputError);
}

}  // namespace
