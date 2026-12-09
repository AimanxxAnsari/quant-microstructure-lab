// Exceptions raised by the C++ core. The bindings turn DataInputError into
// quant_micro.errors.DataInputError, so callers catch the same class whichever
// book raised it.
#pragma once

#include <stdexcept>
#include <string>

namespace qml {

// Malformed or inconsistent market data: a bad message length, a truncated
// file, a symbol missing from the Stock Directory.
class DataInputError : public std::runtime_error {
 public:
  explicit DataInputError(const std::string& what) : std::runtime_error(what) {}
};

}  // namespace qml
