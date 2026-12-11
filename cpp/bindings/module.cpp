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

template <class Storage>
void bind_book(py::module_& m, const char* name) {
  using Book = qml::BasicBook<Storage>;
  py::class_<Book>(m, name)
      .def(py::init<std::string, bool>(), py::arg("symbol"), py::arg("tape") = false)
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
      .def("tape_orders", [](const Book& b) { return rows(b.tape().value().orders); });
}

template <class Storage>
py::dict scan(const std::string& path, const std::vector<std::string>& symbols, bool tape,
              int workers) {
  if (workers < 0)
    throw qml::DataInputError("workers must be 0 or more, got " + std::to_string(workers));
  qml::ScanResult<Storage> res;
  {
    py::gil_scoped_release release;
    res = qml::scan<Storage>(path, symbols, tape, workers);
  }
  py::dict books;
  for (auto& b : res.books) {
    const std::string symbol = b->symbol();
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
        py::arg("tape") = false, py::arg("workers") = 0);
  m.def("scan_fast", &scan<qml::FastStorage>, py::arg("path"), py::arg("symbols"),
        py::arg("tape") = false, py::arg("workers") = 0);
  m.def(
      "count_messages",
      [](const std::string& path) {
        py::gil_scoped_release release;
        return qml::count_messages(path);
      },
      py::arg("path"));
}
