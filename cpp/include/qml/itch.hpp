// Nasdaq TotalView-ITCH 5.0 wire format: message lengths and big-endian field
// reads.
//
// Offsets follow the specification and match quant_micro/itch.py. Every message
// starts with type (1 byte), stock locate (2), tracking number (2) and a 6-byte
// timestamp in nanoseconds since midnight, so message bodies start at
// offset 11. Prices are Price(4) integers.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

#include "qml/errors.hpp"

namespace qml::itch {

inline constexpr std::size_t kHeader = 11;

// Total length in bytes of each parsed message type; 0 for types the book
// ignores.
inline constexpr std::array<std::uint8_t, 256> kLengths = [] {
  std::array<std::uint8_t, 256> n{};
  n['S'] = 12;
  n['R'] = 39;
  n['A'] = 36;
  n['F'] = 40;
  n['E'] = 31;
  n['C'] = 36;
  n['X'] = 23;
  n['D'] = 19;
  n['U'] = 35;
  n['P'] = 44;
  n['Q'] = 40;
  n['B'] = 19;
  return n;
}();

using Bytes = std::span<const std::uint8_t>;

// Big-endian unsigned integer of `width` bytes starting at `at`.
template <std::size_t width>
[[nodiscard]] inline std::uint64_t be(Bytes msg, std::size_t at) noexcept {
  std::uint64_t v = 0;
  for (std::size_t i = 0; i < width; ++i) v = (v << 8) | msg[at + i];
  return v;
}

[[nodiscard]] inline std::uint32_t be32(Bytes msg, std::size_t at) noexcept {
  return static_cast<std::uint32_t>(be<4>(msg, at));
}

[[nodiscard]] inline std::uint16_t locate(Bytes msg) noexcept {
  return static_cast<std::uint16_t>(be<2>(msg, 1));
}

[[nodiscard]] inline std::int64_t timestamp(Bytes msg) noexcept {
  return static_cast<std::int64_t>(be<6>(msg, 5));
}

// Raises when a message of a parsed type is not the length the specification
// gives. The wording matches the Python parser, so both fail with the same
// message.
inline void check_length(Bytes msg) {
  if (msg.empty()) throw DataInputError("empty message");
  const std::size_t want = kLengths[msg[0]];
  if (want != 0 && msg.size() != want) {
    throw DataInputError("message b'" + std::string(1, static_cast<char>(msg[0])) + "' has " +
                         std::to_string(msg.size()) + " bytes, spec says " + std::to_string(want));
  }
}

}  // namespace qml::itch
