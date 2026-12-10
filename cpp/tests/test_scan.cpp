// Whole-file scans on synthetic gzipped files: the Stock Directory, market
// hours, other symbols ignored, and loud failures on bad lengths, truncation
// and missing symbols.
#include <gtest/gtest.h>

#include <filesystem>
#include <string>
#include <vector>

#include "messages.hpp"
#include "qml/errors.hpp"
#include "qml/fast_storage.hpp"
#include "qml/scan.hpp"
#include "qml/storage.hpp"

namespace {

using namespace qml;
using namespace qml::testing;

std::string temp_file(const std::string& name) {
  return (std::filesystem::temp_directory_path() / ("qml_" + name + ".gz")).string();
}

template <class Storage>
class ScanTest : public ::testing::Test {};

using Storages = ::testing::Types<StdStorage, FastStorage>;
TYPED_TEST_SUITE(ScanTest, Storages);

TYPED_TEST(ScanTest, BuildsOnlyTheChosenSymbols) {
  const std::string path = temp_file("scan");
  write_gz(path, {system('O'), directory(7, "AAPL"), directory(8, "MSFT"), system('Q', 1),
                  add(7, 1, 'B', 300, 2'000'000), add(8, 9, 'B', 999, 1'000'000),
                  add(7, 2, 'S', 100, 1'999'000),  // crosses during market hours
                  system('M', 2)});
  const auto res = scan<TypeParam>(path, {"AAPL"}, false);
  ASSERT_EQ(res.books.size(), 1U);
  const auto& book = *res.books[0];
  EXPECT_EQ(res.messages, 8);
  EXPECT_EQ(res.by_type['A'], 3);
  EXPECT_EQ(book.counts()['A'], 2);
  EXPECT_EQ(book.crossed_events(), 1);
  EXPECT_FALSE(book.in_market_hours);  // the M event closed the market
  ASSERT_EQ(res.system_events.size(), 3U);
  EXPECT_EQ(res.system_events[2].first, 2);
  EXPECT_EQ(res.system_events[2].second, 'M');
  EXPECT_EQ(count_messages(path), 8);
  std::filesystem::remove(path);
}

TYPED_TEST(ScanTest, BadFilesFailLoudly) {
  const std::string path = temp_file("bad");
  Msg short_add = add(7, 1, 'B', 1, 1);
  short_add.pop_back();
  write_gz(path, {directory(7, "AAPL"), short_add});
  EXPECT_THROW(
      {
        try {
          scan<TypeParam>(path, {"AAPL"}, false);
        } catch (const DataInputError& e) {
          EXPECT_EQ(std::string(e.what()), "message b'A' has 35 bytes, spec says 36");
          throw;
        }
      },
      DataInputError);

  write_gz(path, {directory(7, "AAPL")});
  EXPECT_THROW(scan<TypeParam>(path, {"MSFT"}, false), DataInputError);

  write_gz(path, {}, Msg{0, 36, 'A', 'A', 'A'});  // cut off mid-message
  EXPECT_THROW(scan<TypeParam>(path, {"AAPL"}, false), DataInputError);
  std::filesystem::remove(path);

  EXPECT_THROW(scan<TypeParam>(temp_file("does_not_exist"), {"AAPL"}, false), DataInputError);
}

}  // namespace
