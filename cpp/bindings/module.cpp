// Python bindings for the C++ ITCH book: quant_micro._cpp.
//
// DataInputError becomes quant_micro.errors.DataInputError, so callers catch
// the same class whichever book raised it. Tapes come back as int64 numpy
// arrays, one row per event.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "qml/book.hpp"
#include "qml/errors.hpp"
#include "qml/fast_storage.hpp"
#include "qml/scan.hpp"
#include "qml/storage.hpp"

namespace py = pybind11;

namespace {

void register_errors() {
  py::register_exception_translator([](std::exception_ptr p) {
    if (!p) return;
    try {
      std::rethrow_exception(p);
    } catch (const qml::DataInputError& e) {
      const auto errors = py::module_::import("quant_micro.errors");
      PyErr_SetString(errors.attr("DataInputError").ptr(), e.what());
    }
  });
}

qml::Side parse_side(std::string_view side) {
  if (side == "B") return qml::Side::Buy;
  if (side == "S") return qml::Side::Sell;
  throw qml::DataInputError("side must be 'B' or 'S', got '" + std::string(side) + "'");
}

const char* side_name(qml::Side side) { return side == qml::Side::Buy ? "B" : "S"; }

template <std::size_t N>
py::array_t<std::int64_t> rows(const std::vector<std::array<std::int64_t, N>>& v) {
  static_assert(sizeof(std::array<std::int64_t, N>) == N * sizeof(std::int64_t));
  py::array_t<std::int64_t> out({static_cast<py::ssize_t>(v.size()), static_cast<py::ssize_t>(N)});
  if (!v.empty()) std::memcpy(out.mutable_data(), v.data(), v.size() * sizeof(v[0]));
  return out;
}

py::dict nonzero(std::span<const std::int64_t> counts, auto&& name) {
  py::dict out;
  for (std::size_t i = 0; i < counts.size(); ++i) {
    if (counts[i] != 0) out[py::str(name(i))] = counts[i];
  }
  return out;
}

// The collector's fields, in the shape of quant_micro.book_stats.BookStats.state().
py::dict stats_state(const qml::BookStats& s) {
  py::dict d;
  d["top"] = py::make_tuple(s.top[0], s.top[1], s.top[2], s.top[3]);
  d["top_ts"] = s.top_ts;
  d["top_in_hours"] = s.top_in_hours;
  d["time_two_sided"] = s.time_two_sided;
  d["time_one_tick"] = s.time_one_tick;
  d["spread_time"] = s.spread_time;
  d["mid_time"] = s.mid_time;
  d["rel_spread_time"] = s.rel_spread_time;
  d["run"] = s.run ? py::object(py::make_tuple(s.run->ts, s.run->sign, s.run->shares,
                                               s.run->dollars, s.run->two_sided, s.run->mid2,
                                               s.run->spread, s.run->last_print))
                   : py::object(py::none());
  d["orders"] = s.orders;
  d["order_shares"] = s.order_shares;
  d["order_dollars"] = s.order_dollars;
  d["counted"] = s.counted;
  d["spread_at_orders"] = s.spread_at_orders;
  d["pairs"] = s.pairs;
  d["sum_d"] = s.sum_d;
  d["sum_d2"] = s.sum_d2;
  d["prev"] = s.prev ? py::object(py::make_tuple(s.prev->mid2, s.prev->sign, s.prev->shares))
                     : py::object(py::none());
  d["impact_sum"] = s.impact_sum;
  d["impact_n"] = s.impact_n;
  d["impact_by_size_n"] =
      py::cast(std::vector<std::int64_t>(s.impact_by_size_n.begin(), s.impact_by_size_n.end()));
  d["impact_by_size_sum"] =
      py::cast(std::vector<std::int64_t>(s.impact_by_size_sum.begin(), s.impact_by_size_sum.end()));
  d["last_price"] = s.all.last_price;
  d["last_jump"] = s.all.last_jump;
  d["alternations"] = s.all.alternations;
  d["continuations"] = s.all.continuations;
  d["jumps"] = s.all.jumps;
  d["lit_last_price"] = s.lit.last_price;
  d["lit_last_jump"] = s.lit.last_jump;
  d["lit_alternations"] = s.lit.alternations;
  d["lit_continuations"] = s.lit.continuations;
  d["lit_jumps"] = s.lit.jumps;
  d["order_last_price"] = s.per_order.last_price;
  d["order_last_jump"] = s.per_order.last_jump;
  d["order_alternations"] = s.per_order.alternations;
  d["order_continuations"] = s.per_order.continuations;
  d["order_jumps"] = s.per_order.jumps;
  d["hidden_shares"] = s.hidden_shares;
  auto ints = [](const auto& a) { return py::cast(std::vector<std::int64_t>(a.begin(), a.end())); };
  auto reals = [](const auto& a) { return py::cast(std::vector<double>(a.begin(), a.end())); };
  d["b_time_two_sided"] = ints(s.b_time_two_sided);
  d["b_spread_time"] = reals(s.b_spread_time);
  d["b_rel_spread_time"] = reals(s.b_rel_spread_time);
  d["b_orders"] = ints(s.b_orders);
  d["b_shares"] = ints(s.b_shares);
  d["b_pairs"] = ints(s.b_pairs);
  d["b_sum_d2"] = reals(s.b_sum_d2);
  return d;
}

template <class Storage>
void bind_book(py::module_& m, const char* name) {
  using Book = qml::BasicBook<Storage>;
  py::class_<Book>(m, name)
      .def(py::init<std::string, bool, bool>(), py::arg("symbol"), py::arg("tape") = false,
           py::arg("stats") = false)
      .def_readwrite("in_market_hours", &Book::in_market_hours)
      .def(
          "on_message",
          [](Book& b, std::string_view msg) {
            b.on_message({reinterpret_cast<const std::uint8_t*>(msg.data()), msg.size()});
          },
          py::arg("msg"))
      .def(
          "add",
          [](Book& b, std::uint64_t ref, std::string_view side, std::uint32_t shares,
             std::uint32_t price) { b.add(ref, parse_side(side), shares, price); },
          py::arg("ref"), py::arg("side"), py::arg("shares"), py::arg("price"))
      .def(
          "best", [](const Book& b, std::string_view side) { return b.best(parse_side(side)); },
          py::arg("side"))
      .def(
          "levels",
          [](const Book& b, std::string_view side) {
            py::dict out;
            for (const auto& [price, size] : b.storage().levels(parse_side(side))) {
              out[py::int_(price)] = size;
            }
            return out;
          },
          py::arg("side"))
      .def_property_readonly("symbol", &Book::symbol)
      .def_property_readonly("orders",
                             [](const Book& b) {
                               py::dict out;
                               for (const auto& [ref, o] : b.storage().orders()) {
                                 out[py::int_(ref)] =
                                     py::make_tuple(side_name(o.side), o.price, o.shares);
                               }
                               return out;
                             })
      .def_property_readonly("counts",
                             [](const Book& b) {
                               return nonzero(b.counts(), [](std::size_t i) {
                                 return std::string(1, static_cast<char>(i));
                               });
                             })
      .def_property_readonly("problems",
                             [](const Book& b) {
                               return nonzero(b.problems(), [](std::size_t i) {
                                 return std::string(qml::kProblemNames[i]);
                               });
                             })
      .def_property_readonly("crossed_events", &Book::crossed_events)
      .def_property_readonly("executed_shares", &Book::executed_shares)
      .def_property_readonly("hidden_shares", &Book::hidden_shares)
      .def_property_readonly(
          "crosses",
          [](const Book& b) {
            py::list out;
            for (const auto& c : b.crosses()) {
              out.append(py::make_tuple(std::string(1, c.type), c.price, c.shares));
            }
            return out;
          })
      .def_property_readonly("has_tape", [](const Book& b) { return b.tape().has_value(); })
      .def_property_readonly("tape_seq", [](const Book& b) { return b.tape() ? b.tape()->seq : 0; })
      .def("tape_quotes", [](const Book& b) { return rows(b.tape().value().quotes); })
      .def("tape_trades", [](const Book& b) { return rows(b.tape().value().trades); })
      .def("tape_orders", [](const Book& b) { return rows(b.tape().value().orders); })
      .def_property_readonly("has_stats", [](const Book& b) { return b.stats().has_value(); })
      .def("finish_stats", &Book::finish_stats)
      .def("stats_state", [](const Book& b) { return stats_state(b.stats().value()); });
}

template <class Storage>
py::dict scan(const std::string& path, const std::vector<std::string>& symbols, bool tape,
              int workers, bool stats) {
  if (workers < 0)
    throw qml::DataInputError("workers must be 0 or more, got " + std::to_string(workers));
  qml::ScanResult<Storage> res;
  {
    py::gil_scoped_release release;
    res = qml::scan<Storage>(path, symbols, tape, workers, stats);
  }
  py::dict books, directory;
  for (std::size_t i = 0; i < res.books.size(); ++i) {
    auto& b = res.books[i];
    const std::string symbol = b->symbol();
    directory[py::str(symbol)] =
        py::make_tuple(std::string(1, res.directory[i][0]), std::string(1, res.directory[i][1]));
    books[py::str(symbol)] = py::cast(std::move(b));
  }
  py::list events;
  for (const auto& [ns, code] : res.system_events) {
    events.append(py::make_tuple(ns, std::string(1, code)));
  }
  py::dict out;
  out["books"] = books;
  out["messages"] = res.messages;
  out["by_type"] =
      nonzero(res.by_type, [](std::size_t i) { return std::string(1, static_cast<char>(i)); });
  out["system_events"] = events;
  out["worker_messages"] = res.worker_messages;
  out["directory"] = directory;
  out["reader_seconds"] = res.reader_seconds;
  out["reader_wait_seconds"] = res.reader_wait_seconds;
  return out;
}

}  // namespace

PYBIND11_MODULE(_cpp, m) {
  m.doc() = "C++ port of the ITCH 5.0 order-by-order book in quant_micro.itch";
  register_errors();
  bind_book<qml::StdStorage>(m, "ReferenceBook");
  bind_book<qml::FastStorage>(m, "FastBook");
  m.def("scan_reference", &scan<qml::StdStorage>, py::arg("path"), py::arg("symbols"),
        py::arg("tape") = false, py::arg("workers") = 0, py::arg("stats") = false);
  m.def("scan_fast", &scan<qml::FastStorage>, py::arg("path"), py::arg("symbols"),
        py::arg("tape") = false, py::arg("workers") = 0, py::arg("stats") = false);
  m.def(
      "count_messages",
      [](const std::string& path) {
        py::gil_scoped_release release;
        return qml::count_messages(path);
      },
      py::arg("path"));
}
