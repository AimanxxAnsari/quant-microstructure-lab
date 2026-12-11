// Times a whole-market scan of one ITCH day with a chosen storage, for profiling and for the
// before-and-after timings in the README:
//
//   build/bench/qml_scan_day data/itch/07302019.NASDAQ_ITCH50.gz reference
//
// Prints the time, the number of books and the integrity totals, so two storages can be seen
// to agree as well as compared for speed.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "qml/fast_storage.hpp"
#include "qml/scan.hpp"
#include "qml/storage.hpp"

namespace {

template <class Storage>
int run(const std::string& path, const char* name, int workers) {
  const auto t0 = std::chrono::steady_clock::now();
  const auto res = qml::scan<Storage>(path, {}, false, workers);
  const std::chrono::duration<double> dt = std::chrono::steady_clock::now() - t0;
  std::int64_t left = 0, problems = 0, crossed = 0, executed = 0;
  for (const auto& b : res.books) {
    left += static_cast<std::int64_t>(b->storage().order_count());
    for (const auto n : b->problems()) problems += n;
    crossed += b->crossed_events();
    executed += b->executed_shares();
  }
  std::printf(
      "%s, %d workers: %.2f s, %lld messages, %zu books, orders left %lld, problems %lld, "
      "crossed %lld, executed shares %lld\n",
      name, workers, dt.count(), static_cast<long long>(res.messages), res.books.size(),
      static_cast<long long>(left), static_cast<long long>(problems),
      static_cast<long long>(crossed), static_cast<long long>(executed));
  if (!res.worker_messages.empty()) {
    // The busiest worker against an even share: 1.00 is a perfect split.
    std::int64_t total = 0, most = 0;
    for (const auto n : res.worker_messages) {
      total += n;
      most = std::max(most, n);
    }
    std::printf("  reader %.2f s, of which waiting for workers %.2f s\n", res.reader_seconds,
                res.reader_wait_seconds);
    std::printf("  busiest worker / even share: %.2f\n",
                static_cast<double>(most) * static_cast<double>(res.worker_messages.size()) /
                    static_cast<double>(total));
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3 && argc != 4) {
    std::fprintf(stderr, "usage: qml_scan_day FILE reference|fast|read [WORKERS]\n");
    return 2;
  }
  const std::string path = argv[1], which = argv[2];
  const int workers = argc == 4 ? std::atoi(argv[3]) : 0;
  if (which == "reference") return run<qml::StdStorage>(path, "reference", workers);
  if (which == "fast") return run<qml::FastStorage>(path, "fast", workers);
  if (which == "read") {
    const auto t0 = std::chrono::steady_clock::now();
    const auto n = qml::count_messages(path);
    const std::chrono::duration<double> dt = std::chrono::steady_clock::now() - t0;
    std::printf("read only: %.2f s, %lld messages\n", dt.count(), static_cast<long long>(n));
    return 0;
  }
  std::fprintf(stderr, "unknown storage %s\n", which.c_str());
  return 2;
}
