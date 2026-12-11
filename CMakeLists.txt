# C++ core of quant-microstructure-lab: the ITCH 5.0 order book (H5).
#
# Standalone (C++ tests):   cmake -B build && cmake --build build && ctest --test-dir build
# Python extension:         built by scikit-build-core during `uv sync` (SKBUILD is set)
cmake_minimum_required(VERSION 3.26)
project(quant_micro_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# scikit-build-core sets SKBUILD to "2", which option() would read as OFF, so map it to ON/OFF
if(SKBUILD)
  set(qml_in_wheel ON)
  set(qml_standalone OFF)
else()
  set(qml_in_wheel OFF)
  set(qml_standalone ON)
endif()
option(QML_BUILD_TESTS "Build the GoogleTest suite" ${qml_standalone})
option(QML_BUILD_PYTHON "Build the pybind11 module" ${qml_in_wheel})
option(QML_BUILD_BENCHMARKS "Build the Google Benchmark suite (use a Release build)" OFF)
option(QML_SANITIZE "Build with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(QML_WERROR "Treat warnings as errors" OFF)
option(QML_SANITIZE_THREAD "Build with ThreadSanitizer (not with QML_SANITIZE)" OFF)

add_library(qml_warnings INTERFACE)
target_compile_options(qml_warnings INTERFACE -Wall -Wextra -Wpedantic -Wshadow -Wconversion
                                              $<$<BOOL:${QML_WERROR}>:-Werror>)
# The H6 statistics must match the Python reference bit for bit, so a*b+c is never fused into
# one multiply-add, which rounds differently (docs/design/cross_section.md).
target_compile_options(qml_warnings INTERFACE -ffp-contract=off)
if(QML_SANITIZE)
  target_compile_options(qml_warnings INTERFACE -fsanitize=address,undefined
                                                -fno-omit-frame-pointer -fno-sanitize-recover=all)
  target_link_options(qml_warnings INTERFACE -fsanitize=address,undefined)
endif()
if(QML_SANITIZE_THREAD)
  target_compile_options(qml_warnings INTERFACE -fsanitize=thread -fno-omit-frame-pointer)
  target_link_options(qml_warnings INTERFACE -fsanitize=thread)
endif()
find_package(Threads REQUIRED)

find_package(ZLIB REQUIRED)

add_library(qml STATIC cpp/src/scan.cpp)
target_include_directories(qml PUBLIC cpp/include)
target_link_libraries(qml PUBLIC ZLIB::ZLIB Threads::Threads PRIVATE qml_warnings)

if(QML_BUILD_TESTS)
  include(FetchContent)
  FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.18.0.tar.gz
    URL_HASH SHA256=6e3191c1455468b3fc35a417fb565c1c5071aee1b7e7f85e30cf48a98d37d8b5
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)
  enable_testing()
  add_executable(qml_tests cpp/tests/test_book.cpp cpp/tests/test_scan.cpp
                         cpp/tests/test_fast_storage.cpp cpp/tests/test_parallel.cpp)
  target_link_libraries(qml_tests PRIVATE qml qml_warnings GTest::gtest_main)
  include(GoogleTest)
  gtest_discover_tests(qml_tests)
endif()

if(QML_BUILD_BENCHMARKS)
  include(FetchContent)
  FetchContent_Declare(
    benchmark
    URL https://github.com/google/benchmark/archive/refs/tags/v1.10.0.tar.gz
    URL_HASH SHA256=acc5c7c0fbed855c4aaa2d7c3c36fb82b0c15c28f4e151e3f679c2fc0aa404af
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
  set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(benchmark)
  add_executable(qml_bench benchmarks/cpp_bench.cpp)
  target_link_libraries(qml_bench PRIVATE qml benchmark::benchmark)
  target_include_directories(qml_bench PRIVATE cpp/tests)
  add_executable(qml_scan_day benchmarks/scan_day.cpp)
  target_link_libraries(qml_scan_day PRIVATE qml qml_warnings)
endif()

if(QML_BUILD_PYTHON)
  find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(_cpp cpp/bindings/module.cpp)
  target_link_libraries(_cpp PRIVATE qml qml_warnings)
  install(TARGETS _cpp LIBRARY DESTINATION quant_micro)
endif()
