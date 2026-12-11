// Per-stock statistics collected while a book applies a day (H6, ADR-0023), a line-for-line
// port of quant_micro/book_stats.py. The rules are in docs/design/cross_section.md.
//
// The two versions must agree exactly. Floating-point sums are written one operation per step
// in the same order as the Python code, and the build turns off contraction of a*b+c into a
// fused multiply-add (-ffp-contract=off), which would round differently.
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>

namespace qml {

namespace stats {
inline constexpr std::int64_t kTick = 100;                   // one cent in Price(4)
inline constexpr std::int64_t kOpenNs = 34'200'000'000'000;  // 9:30
inline constexpr std::int64_t kBucketNs = 900'000'000'000;   // 15 minutes
inline constexpr std::size_t kBuckets = 26;                  // 9:30 to 16:00
inline constexpr std::size_t kSizes = 32;                    // power-of-two order sizes

[[nodiscard]] inline std::size_t intraday_bucket(std::int64_t ts) noexcept {
  const std::int64_t b = (ts - kOpenNs) / kBucketNs;
  return static_cast<std::size_t>(std::clamp<std::int64_t>(b, 0, kBuckets - 1));
}

[[nodiscard]] inline std::size_t size_bucket(std::int64_t shares) noexcept {
  if (shares <= 0) return 0;
  const int b = 63 - std::countl_zero(static_cast<std::uint64_t>(shares));
  return static_cast<std::size_t>(std::min<int>(b, static_cast<int>(kSizes) - 1));
}
}  // namespace stats

// Alternations and continuations of one-tick jumps of a last traded price (Dayri and
// Rosenbaum 2015).
struct LastPrice {
  std::int64_t last_price = 0, last_jump = 0, alternations = 0, continuations = 0, jumps = 0;

  void on(std::int64_t price) {
    if (last_price > 0 && price != last_price) {
      const std::int64_t jump = price - last_price;
      if (std::llabs(jump) == stats::kTick && last_jump != 0) {
        if ((jump > 0) == (last_jump > 0)) {
          ++continuations;
        } else {
          ++alternations;
        }
      }
      last_jump = jump;
      ++jumps;
    }
    last_price = price;
  }
};

struct BookStats {
  using Top = std::array<std::int64_t, 4>;  // bid, bid size, ask, ask size

  // The market order being built.
  struct Run {
    std::int64_t ts, sign, shares;
    double dollars;
    bool two_sided;
    std::int64_t mid2, spread;
    std::int64_t last_print;  // price of its last print
  };
  // The last order that arrived at a two-sided book: mid x 2, sign, shares.
  struct Prev {
    std::int64_t mid2, sign, shares;
  };

  Top top{};
  std::int64_t top_ts = -1;
  bool top_in_hours = false;
  std::int64_t time_two_sided = 0, time_one_tick = 0;
  double spread_time = 0.0, mid_time = 0.0, rel_spread_time = 0.0;
  std::optional<Run> run;
  std::int64_t orders = 0, order_shares = 0;
  double order_dollars = 0.0;
  std::int64_t counted = 0, spread_at_orders = 0, pairs = 0, sum_d = 0;
  double sum_d2 = 0.0;
  std::optional<Prev> prev;
  std::int64_t impact_sum = 0, impact_n = 0;
  std::array<std::int64_t, stats::kSizes> impact_by_size_n{}, impact_by_size_sum{};
  LastPrice all;        // every print
  LastPrice lit;        // displayed executions only (hidden prints can sit mid-spread)
  LastPrice per_order;  // one move per market order, at its last print
  std::int64_t hidden_shares = 0;
  std::array<std::int64_t, stats::kBuckets> b_time_two_sided{}, b_orders{}, b_shares{}, b_pairs{};
  std::array<double, stats::kBuckets> b_spread_time{}, b_rel_spread_time{}, b_sum_d2{};

  void on_top(std::int64_t ts, const Top& now, bool in_hours) {
    if (now == top && top_ts >= 0) return;
    if (in_hours && top_in_hours && top_ts >= 0) weigh(ts - top_ts, ts);
    top = now;
    top_ts = ts;
    top_in_hours = in_hours;
  }

  // A displayed execution with a known aggressor sign, before it changes the book.
  void on_execution(std::int64_t ts, std::int64_t price, std::int64_t shares, std::int64_t sign,
                    bool in_hours) {
    on_print(price, shares, in_hours, false);
    if (!in_hours) {
      close_run();
      return;
    }
    const double dollars = static_cast<double>(price) * static_cast<double>(shares) * 0.0001;
    if (run && run->ts == ts && run->sign == sign) {
      run->shares += shares;
      run->dollars = run->dollars + dollars;
      run->last_print = price;
      return;
    }
    close_run();
    const std::int64_t bid = top[0], ask = top[2];
    const bool two = bid > 0 && ask > bid;
    run = Run{ts, sign, shares, dollars, two, two ? ask + bid : 0, two ? ask - bid : 0, price};
  }

  // Any trade print, displayed or hidden: the last traded price.
  void on_print(std::int64_t price, std::int64_t shares, bool in_hours, bool hidden) {
    if (!in_hours) return;
    if (hidden) hidden_shares += shares;
    all.on(price);
    if (!hidden) lit.on(price);
  }

  // Counts the market order still being built at the end of the day.
  void finish() { close_run(); }

 private:
  void weigh(std::int64_t dt, std::int64_t ts) {
    const std::int64_t bid = top[0], ask = top[2];
    if (!(bid > 0 && ask > bid)) return;
    const std::int64_t s = ask - bid;
    const double mid = static_cast<double>(ask + bid) * 0.5;
    const double sdt = static_cast<double>(s) * static_cast<double>(dt);
    const double rdt = (static_cast<double>(s) / mid) * static_cast<double>(dt);
    time_two_sided += dt;
    spread_time = spread_time + sdt;
    mid_time = mid_time + mid * static_cast<double>(dt);
    rel_spread_time = rel_spread_time + rdt;
    if (s == stats::kTick) time_one_tick += dt;
    const std::size_t b = stats::intraday_bucket(ts);
    b_time_two_sided[b] += dt;
    b_spread_time[b] = b_spread_time[b] + sdt;
    b_rel_spread_time[b] = b_rel_spread_time[b] + rdt;
  }

  void close_run() {
    if (!run) return;
    const Run r = *run;
    run.reset();
    per_order.on(r.last_print);
    const std::size_t b = stats::intraday_bucket(r.ts);
    ++orders;
    order_shares += r.shares;
    order_dollars = order_dollars + r.dollars;
    ++b_orders[b];
    b_shares[b] += r.shares;
    if (!r.two_sided) {
      prev.reset();  // no mid: the chain of mid changes breaks here
      return;
    }
    ++counted;
    spread_at_orders += r.spread;
    if (prev) {
      const std::int64_t d = r.mid2 - prev->mid2;
      const double d2 = static_cast<double>(d) * static_cast<double>(d);
      ++pairs;
      sum_d += d;
      sum_d2 = sum_d2 + d2;
      ++b_pairs[b];
      b_sum_d2[b] = b_sum_d2[b] + d2;
      impact_sum += prev->sign * d;
      ++impact_n;
      const std::size_t k = stats::size_bucket(prev->shares);
      ++impact_by_size_n[k];
      impact_by_size_sum[k] += prev->sign * d;
    }
    prev = Prev{r.mid2, r.sign, r.shares};
  }
};

}  // namespace qml
