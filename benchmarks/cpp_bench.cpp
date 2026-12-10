// The book alone, without reading a file: messages already in memory, applied one by one, for
// each storage. The stream is synthetic and seeded, with roughly the message mix of the
// 30 Jul 2019 ITCH day (adds 45%, deletes 43%, replaces 8%, executions 3%, cancels 1%) and
// prices a few ticks from a fixed mid, so it reproduces without the Nasdaq file.
//
//   uv run cmake -B build/release -DCMAKE_BUILD_TYPE=Release -DQML_BUILD_TESTS=OFF \
//       -DQML_BUILD_BENCHMARKS=ON && uv run cmake --build build/release -j
//   build/release/qml_bench
#include <benchmark/benchmark.h>

#include <cstdint>
#include <random>
#include <vector>

#include "messages.hpp"
#include "qml/book.hpp"
#include "qml/fast_storage.hpp"
#include "qml/storage.hpp"

namespace {

using qml::testing::Msg;

struct Live {
  std::uint64_t ref;
  std::uint32_t shares;
  bool buy;
};

// A stream that keeps the book near a steady size: removals pick a random live order.
std::vector<Msg> make_stream(std::size_t n, std::size_t depth) {
  std::mt19937_64 rng(20261209);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  std::geometric_distribution<std::uint32_t> ticks(0.3);
  std::vector<Live> live;
  std::vector<Msg> out;
  out.reserve(n);
  std::uint64_t next_ref = 1;
  constexpr std::uint32_t kMid = 1'000'000, kTick = 100;
  auto price = [&](bool buy) {
    const std::uint32_t away = (1 + ticks(rng)) * kTick;
    return buy ? kMid - away : kMid + away;
  };
  while (out.size() < n) {
    const double r = u(rng);
    const bool grow = live.size() < depth;
    if (live.empty() || (grow && r < 0.6) || (!grow && r < 0.45)) {
      const bool buy = u(rng) < 0.5;
      const auto shares = static_cast<std::uint32_t>(100 * (1 + ticks(rng)));
      out.push_back(qml::testing::add(1, next_ref, buy ? 'B' : 'S', shares, price(buy)));
      live.push_back({next_ref++, shares, buy});
      continue;
    }
    const auto i = static_cast<std::size_t>(u(rng) * static_cast<double>(live.size()));
    Live& o = live[i];
    if (r < 0.88) {  // delete
      out.push_back(qml::testing::remove(1, o.ref));
      o = live.back();
      live.pop_back();
    } else if (r < 0.96) {  // replace at a new price; ITCH keeps the side
      out.push_back(qml::testing::replace(1, o.ref, next_ref, o.shares, price(o.buy)));
      o.ref = next_ref++;
    } else if (r < 0.99) {  // execute part of it
      const std::uint32_t n_exec = o.shares > 100 ? 100 : o.shares;
      out.push_back(qml::testing::execute(1, o.ref, n_exec));
      o.shares -= n_exec;
      if (o.shares == 0) {
        o = live.back();
        live.pop_back();
      }
    } else {  // cancel part of it
      const std::uint32_t n_cancel = o.shares / 2;
      out.push_back(qml::testing::cancel(1, o.ref, n_cancel));
      o.shares -= n_cancel;
      if (o.shares == 0) {
        o = live.back();
        live.pop_back();
      }
    }
  }
  return out;
}

template <class Storage>
void BM_Book(benchmark::State& state) {
  const auto stream = make_stream(1'000'000, static_cast<std::size_t>(state.range(0)));
  for (auto _ : state) {
    qml::BasicBook<Storage> book("BENCH");
    book.in_market_hours = true;
    for (const auto& m : stream) book.on_message(qml::testing::bytes(m));
    benchmark::DoNotOptimize(book.best(qml::Side::Buy));
  }
  state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(stream.size()));
}

// Live orders the stream keeps on the book: a quiet symbol, a busy one, a deep one.
BENCHMARK(BM_Book<qml::StdStorage>)
    ->Arg(100)
    ->Arg(1'000)
    ->Arg(10'000)
    ->Unit(benchmark::kMillisecond);
BENCHMARK(BM_Book<qml::FastStorage>)
    ->Arg(100)
    ->Arg(1'000)
    ->Arg(10'000)
    ->Unit(benchmark::kMillisecond);

}  // namespace

BENCHMARK_MAIN();
