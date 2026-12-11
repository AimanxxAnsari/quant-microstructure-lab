// Temp files for tests.
#pragma once

#include <gtest/gtest.h>

#include <filesystem>
#include <string>

namespace qml::testing {

// A temp file path unique to the running test, its type parameter included, so tests run at
// the same time (ctest -j) never share a file.
inline std::string temp_file(const std::string& name) {
  const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
  std::string tag = std::string(info->test_suite_name()) + "_" + info->name();
  for (char& ch : tag) {
    if (ch == '/' || ch == '<' || ch == '>' || ch == ':') ch = '_';
  }
  return (std::filesystem::temp_directory_path() / ("qml_" + tag + "_" + name + ".gz")).string();
}

}  // namespace qml::testing
